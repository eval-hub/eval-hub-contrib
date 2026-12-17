#!/usr/bin/env python3
"""Tests for the lock generator's parsing and rendering.

Run with: python3 -m unittest discover -s scripts -p 'test_*.py' -v
No network and no uv: everything here is a pure function of its input, so this
suite is cheap enough to run on every pull request.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deps  # noqa: E402


DEFAULT_MANIFEST = {"channel": "cpu-test", "python": "3.12", "platforms": ["x86_64"]}


def make_adapter(
    tmp: Path,
    declaration: str,
    *,
    manifest: dict | None = None,
    has_manifest: bool = False,
) -> deps.Adapter:
    (tmp / "requirements.txt").write_text(declaration)
    return deps.Adapter(
        name="probe",
        path=tmp,
        manifest=DEFAULT_MANIFEST if manifest is None else manifest,
        direct=deps.parse_direct(tmp / "requirements.txt"),
        has_manifest=has_manifest,
    )


class ParseManifestTest(unittest.TestCase):
    def test_flat_keys_lists_comments_and_quotes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aipcc.yaml"
            path.write_text(
                "# comment\n"
                "channel: cpu-torch9-el9  # trailing comment\n"
                'python: "3.13"\n'
                "platforms: [x86_64, aarch64]\n"
                'quoted_platforms: ["x86_64", \'s390x\']\n'
                "blocked_by: lm-eval==0.4.13\n"
                "\n"
            )
            manifest = deps.parse_manifest(path)
        self.assertEqual(manifest["channel"], "cpu-torch9-el9")
        self.assertEqual(manifest["python"], "3.13")
        self.assertEqual(manifest["platforms"], ["x86_64", "aarch64"])
        # A quoted item is an architecture, not the literal '"x86_64"': the value
        # would otherwise reach uv as '"x86_64"-manylinux_2_34'.
        self.assertEqual(manifest["quoted_platforms"], ["x86_64", "s390x"])
        self.assertEqual(manifest["blocked_by"], "lm-eval==0.4.13")


class ParseDirectTest(unittest.TestCase):
    def test_extras_ranges_and_comments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "requirements.txt"
            path.write_text(
                "# leading comment\n"
                "eval-hub-sdk[adapter]~=1.0.6\n"
                "clear_eval[tool-calls]>=2.0.0  # trailing\n"
                "pandas>=2.0.0\n"
                "-c constraints.txt\n"
                "\n"
            )
            direct = deps.parse_direct(path)
        self.assertEqual(
            direct,
            {
                "eval-hub-sdk": "[adapter]~=1.0.6",
                "clear-eval": "[tool-calls]>=2.0.0",
                "pandas": ">=2.0.0",
            },
        )


class ParseLockTest(unittest.TestCase):
    LOCK = """\
pkg-a==1.0 \\
    --hash=sha256:aaa
pkg_b==2.0 \\
    --hash=sha256:bbb \\
    --hash=sha256:ccc
    # via
    #   pkg-a
other==3.0
    # via pkg-a
"""

    def test_hashes_and_via(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lock.txt"
            path.write_text(self.LOCK)
            parsed = deps.parse_lock(path)
        self.assertEqual(sorted(parsed), ["other", "pkg-a", "pkg-b"])
        self.assertEqual(parsed["pkg-a"].version, "1.0")
        self.assertEqual(parsed["pkg-a"].hashes, {"sha256:aaa"})
        self.assertEqual(parsed["pkg-b"].hashes, {"sha256:bbb", "sha256:ccc"})
        self.assertEqual(parsed["pkg-b"].via, ["pkg-a"])
        self.assertEqual(parsed["other"].version, "3.0")

    def test_marker_is_rejected_rather_than_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lock.txt"
            path.write_text('colorama==0.4.6 ; sys_platform == "win32"\n')
            with self.assertRaises(SystemExit) as raised:
                deps.parse_lock(path)
        self.assertIn("unsupported resolver output", str(raised.exception))

    def test_direct_url_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lock.txt"
            path.write_text("thing @ https://example.invalid/thing.tar.gz\n")
            with self.assertRaises(SystemExit):
                deps.parse_lock(path)


class RenderTest(unittest.TestCase):
    def dists(self) -> dict[str, deps.Resolved]:
        return {
            # render refuses a distribution whose platform coverage is unknown, so
            # every fixture names the platform it was resolved for.
            "pkg-b": deps.Resolved(
                version="2.0",
                hashes={"sha256:" + "b" * 64, "sha256:" + "a" * 64},
                via=["pkg-a"],
                platforms={"x86_64"},
            ),
            "pkg-a": deps.Resolved(
                version="1.0",
                hashes={"sha256:" + "c" * 64},
                via=["-r requirements.txt"],
                platforms={"x86_64"},
            ),
        }

    def test_sorted_and_byte_stable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n")
            first = deps.render(adapter, "channel", self.dists(), deps.PYPI_INDEX, ["x86_64"])
            second = deps.render(adapter, "channel", self.dists(), deps.PYPI_INDEX, ["x86_64"])
        self.assertEqual(first, second)
        self.assertLess(first.index("pkg-a=="), first.index("pkg-b=="))
        self.assertIn("--index-url https://pypi.org/simple", first)
        self.assertIn("--generate-hashes", first)
        self.assertIn("--no-build", first)

    def test_every_rendered_hash_is_a_clean_digest(self) -> None:
        """A continuation backslash belongs to the line, never to the hash value."""
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n")
            text = deps.render(adapter, "channel", self.dists(), deps.PYPI_INDEX, ["x86_64"])
        hash_lines = [line for line in text.splitlines() if "--hash=" in line]
        self.assertEqual(len(hash_lines), 3)
        for line in hash_lines:
            value = line.split("--hash=")[1].strip().removesuffix("\\").strip()
            self.assertRegex(value, r"^sha256:[0-9a-f]{64}$")

    def test_pypi_flavour_has_no_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n")
            text = deps.render(adapter, "pypi", self.dists(), deps.PYPI_INDEX, ["x86_64"])
        self.assertNotIn("--hash=", text)
        self.assertNotIn("--no-build", text)

    def test_hashless_distribution_on_the_channel_is_an_error(self) -> None:
        dists = {"pkg-a": deps.Resolved(version="1.0", via=["-r requirements.txt"], platforms={"x86_64"})}
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n")
            with self.assertRaises(SystemExit) as raised:
                deps.render(adapter, "channel", dists, deps.PYPI_INDEX, ["x86_64"])
        self.assertIn("no published hash", str(raised.exception))


class PlatformCoverageTest(unittest.TestCase):
    """A pin the channel publishes for some architectures only must say so."""

    PLATFORMS = ["x86_64", "aarch64", "ppc64le", "s390x"]

    def render(self, platforms: set[str]) -> str:
        dists = {
            "pkg-a": deps.Resolved(
                version="1.0",
                hashes={"sha256:" + "a" * 64},
                platforms=platforms,
            )
        }
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n")
            return deps.render(adapter, "channel", dists, deps.PYPI_INDEX, self.PLATFORMS)

    def test_partial_coverage_is_written_as_a_platform_marker(self) -> None:
        text = self.render({"x86_64", "aarch64"})
        self.assertIn(
            'pkg-a==1.0 ; platform_machine == "x86_64" or platform_machine == "aarch64"',
            text,
        )

    def test_full_coverage_carries_no_marker(self) -> None:
        text = self.render(set(self.PLATFORMS))
        self.assertIn("pkg-a==1.0 \\", text)
        self.assertNotIn("platform_machine", text)


class DeclarationDigestTest(unittest.TestCase):
    def test_a_comment_edit_does_not_change_the_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\npkg-b==2.0\n")
            before = deps.declaration_digest(adapter)
            adapter.declaration.write_text("# a new comment\npkg-a>=1.0\n\npkg-b==2.0  # and another\n")
            after = deps.declaration_digest(adapter)
        self.assertEqual(before, after)

    def test_a_pin_edit_changes_the_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n")
            before = deps.declaration_digest(adapter)
            adapter.declaration.write_text("pkg-a>=2.0\n")
            after = deps.declaration_digest(adapter)
        self.assertNotEqual(before, after)


def fake_uv_from_preferences(adapter, index, platform, dest, *, hashes, no_build) -> None:
    """Emulate uv: keep the versions already in the output file, else take 2.0."""
    pins = dest.read_text().splitlines() if dest.exists() else ["pkg-a==2.0"]
    lines: list[str] = []
    for pin in pins:
        name, version = pin.split("==")
        lines.append(f"{name}=={version}")
        if hashes:
            lines.append("    --hash=sha256:aaa")
    dest.write_text("\n".join(lines) + "\n")


def committed_locks(adapter: deps.Adapter) -> tuple[str, str]:
    """The pair of locks the generator writes for a one-package declaration."""
    dists = {"pkg-a": deps.Resolved(version="1.0", platforms={"x86_64"})}
    pypi = deps.render(adapter, "pypi", dists, deps.PYPI_INDEX, ["x86_64"])
    hashed = {"pkg-a": deps.Resolved(version="1.0", hashes={"sha256:aaa"}, platforms={"x86_64"})}
    channel_index = deps.CHANNEL_URL.format(channel="cpu-test")
    channel = deps.render(adapter, "channel", hashed, channel_index, ["x86_64"])
    return pypi, channel


class VerificationSeedingTest(unittest.TestCase):
    """Verification asks whether the lock still holds, not what is newest."""

    def test_a_new_upstream_release_does_not_make_a_current_lock_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n", has_manifest=True)
            pypi, channel = committed_locks(adapter)
            (Path(tmp) / deps.PYPI_LOCK).write_text(pypi)
            (Path(tmp) / deps.CHANNEL_LOCK).write_text(channel)
            with mock.patch.object(deps, "uv_compile", fake_uv_from_preferences):
                status = deps.cmd_verify([adapter])
        self.assertEqual(status, 0)

    def test_a_changed_declaration_is_still_reported_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n", has_manifest=True)
            pypi, channel = committed_locks(adapter)
            (Path(tmp) / deps.PYPI_LOCK).write_text(pypi)
            (Path(tmp) / deps.CHANNEL_LOCK).write_text(channel)
            # the committed lock no longer names the package the declaration needs
            adapter.declaration.write_text("pkg-a>=1.0\npkg-b>=1.0\n")
            with mock.patch.object(deps, "uv_compile", fake_uv_from_preferences):
                status = deps.cmd_verify([adapter])
        self.assertEqual(status, 1)


class LockBytesTest(unittest.TestCase):
    """The comparison is on bytes: line endings are part of what is committed."""

    def test_crlf_lock_is_reported_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n", has_manifest=True)
            pypi, channel = committed_locks(adapter)
            (Path(tmp) / deps.PYPI_LOCK).write_text(pypi, encoding="utf-8", newline="\r\n")
            (Path(tmp) / deps.CHANNEL_LOCK).write_text(channel, encoding="utf-8", newline="\n")
            with mock.patch.object(deps, "uv_compile", fake_uv_from_preferences):
                status = deps.cmd_verify([adapter])
        self.assertEqual(status, 1)

    def test_the_writer_and_the_comparison_agree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "requirements.lock"
            deps.write_lock(path, "pkg-a==1.0\n")
            self.assertTrue(deps.lock_matches(path, "pkg-a==1.0\n"))
            self.assertFalse(deps.lock_matches(path, "pkg-a==1.0\r\n"))


class ManifestWithoutChannelTest(unittest.TestCase):
    """aipcc.yaml without a channel is a configuration error, not a skip."""

    def test_verify_fails_when_the_manifest_has_no_channel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n", manifest={}, has_manifest=True)
            (Path(tmp) / deps.PYPI_LOCK).write_text("pkg-a==1.0\n")
            with mock.patch("sys.stderr") as stderr:
                status = deps.cmd_verify([adapter])
            message = "".join(call.args[0] for call in stderr.write.call_args_list)
        self.assertEqual(status, 1)
        self.assertIn("has no channel", message)

    def test_verify_skips_an_adapter_that_never_opted_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n", manifest={}, has_manifest=False)
            status = deps.cmd_verify([adapter])
        self.assertEqual(status, 0)

    def test_lock_refuses_the_same_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n", manifest={}, has_manifest=True)
            with mock.patch("sys.stderr"):
                status = deps.cmd_lock([adapter])
        self.assertEqual(status, 2)
        self.assertFalse((Path(tmp) / deps.PYPI_LOCK).exists())


class ResolutionWorkdirTest(unittest.TestCase):
    """One resolution's output file must never seed another's pins."""

    def resolve_with(self, root: Path, adapter: deps.Adapter) -> dict[str, deps.Resolved]:
        def fake_compile(adapter, index, platform, dest, *, hashes, no_build):
            # uv's own behaviour: an output file that already exists wins.
            dest.write_text(dest.read_text() if dest.exists() else "pkg-a==2.0\n")

        with mock.patch.object(deps, "uv_compile", fake_compile):
            dists, _, _ = deps.resolve(adapter, "channel", root)
        return dists

    def test_a_leftover_output_file_does_not_seed_the_next_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # adapter A pinned pkg-a 0.0.1 and its output file is still there.
            (root / "channel-x86_64-manylinux_2_34.txt").write_text("pkg-a==0.0.1\n")
            adapter = make_adapter(root, "pkg-a>=1.0\n")
            dists = self.resolve_with(root, adapter)
        self.assertEqual(dists["pkg-a"].version, "2.0")

    def test_each_resolution_gets_its_own_directory(self) -> None:
        seen: list[Path] = []

        def fake_compile(adapter, index, platform, dest, *, hashes, no_build):
            seen.append(dest.parent)
            dest.write_text("pkg-a==1.0\n")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = make_adapter(root, "pkg-a>=1.0\n")
            second = make_adapter(root, "pkg-a>=1.0\n")
            second.name = "other"
            with mock.patch.object(deps, "uv_compile", fake_compile):
                deps.resolve(first, "channel", root)
                deps.resolve(second, "channel", root)
        self.assertEqual(len(set(seen)), len(seen))


class UvEnvironmentTest(unittest.TestCase):
    """The named index has to be the only index the resolution can see."""

    def compile_env(self, environment: dict[str, str]) -> dict[str, str]:
        seen: dict[str, str] = {}

        def fake_run(cmd, capture_output, text, env):
            seen.update(env)
            seen["--argv"] = "\n".join(cmd)
            Path(cmd[cmd.index("--output-file") + 1]).write_text("pkg-a==1.0\n")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n")
            with mock.patch.dict(os.environ, environment, clear=False):
                # uv discovery is separate from the resolution: without this a host
                # with no uv exits before the mocked subprocess.run is reached.
                with mock.patch.object(deps, "uv", return_value="uv"):
                    with mock.patch.object(deps.subprocess, "run", fake_run):
                        deps.uv_compile(
                            adapter,
                            deps.PYPI_INDEX,
                            "x86_64",
                            Path(tmp) / "out.txt",
                            hashes=False,
                            no_build=False,
                        )
        return seen

    def test_inherited_index_settings_do_not_reach_uv(self) -> None:
        env = self.compile_env(
            {
                "UV_INDEX": "https://mirror.example/simple",
                "UV_EXTRA_INDEX_URL": "https://mirror.example/extra",
                "UV_DEFAULT_INDEX": "https://mirror.example/simple",
                "PIP_INDEX_URL": "https://mirror.example/simple",
                "SSL_CERT_FILE": "/etc/pki/tls/certs/ca-bundle.crt",
            }
        )
        for key in ("UV_INDEX", "UV_EXTRA_INDEX_URL", "UV_DEFAULT_INDEX", "PIP_INDEX_URL"):
            self.assertNotIn(key, env)
        # Network and TLS settings are what the resolution needs; they stay.
        self.assertEqual(env["SSL_CERT_FILE"], "/etc/pki/tls/certs/ca-bundle.crt")

    def test_uv_configuration_files_are_ignored(self) -> None:
        """A uv.toml on the way up can add an index; --no-config stops it."""
        env = self.compile_env({})
        argv = env["--argv"].splitlines()
        self.assertIn("--no-config", argv)
        self.assertIn("--default-index", argv)


class OverridesTest(unittest.TestCase):
    """An adapter's requirements-overrides.txt takes part in every resolution."""

    def make_adapter_with_overrides(self, tmp: Path, overrides: str) -> deps.Adapter:
        adapter = make_adapter(tmp, "pkg-a>=1.0\n")
        (tmp / deps.OVERRIDES).write_text(overrides)
        return adapter

    def test_the_override_file_reaches_uv(self) -> None:
        seen: dict[str, str] = {}

        def fake_run(cmd, capture_output, text, env):
            seen["--argv"] = "\n".join(cmd)
            Path(cmd[cmd.index("--output-file") + 1]).write_text("pkg-a==1.0\n")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            adapter = self.make_adapter_with_overrides(Path(tmp), "pkg-b==2.0\n")
            expected = str(adapter.overrides)
            with mock.patch.object(deps, "uv", return_value="uv"):
                with mock.patch.object(deps.subprocess, "run", fake_run):
                    deps.uv_compile(
                        adapter,
                        deps.PYPI_INDEX,
                        "x86_64",
                        Path(tmp) / "out.txt",
                        hashes=False,
                        no_build=False,
                    )
        argv = seen["--argv"].splitlines()
        self.assertIn("--override", argv)
        self.assertEqual(argv[argv.index("--override") + 1], expected)

    def test_no_override_flag_without_the_file(self) -> None:
        seen: dict[str, str] = {}

        def fake_run(cmd, capture_output, text, env):
            seen["--argv"] = "\n".join(cmd)
            Path(cmd[cmd.index("--output-file") + 1]).write_text("pkg-a==1.0\n")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n")
            with mock.patch.object(deps, "uv", return_value="uv"):
                with mock.patch.object(deps.subprocess, "run", fake_run):
                    deps.uv_compile(
                        adapter,
                        deps.PYPI_INDEX,
                        "x86_64",
                        Path(tmp) / "out.txt",
                        hashes=False,
                        no_build=False,
                    )
        self.assertNotIn("--override", seen["--argv"].splitlines())

    def test_an_overrides_pin_is_part_of_the_declaration_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            before = self.make_adapter_with_overrides(Path(tmp), "pkg-b==2.0\n")
            digest = deps.declaration_digest(before)
            # a comment edit changes nothing
            (Path(tmp) / deps.OVERRIDES).write_text("# why\npkg-b==2.0\n")
            self.assertEqual(deps.declaration_digest(before), digest)
            # a pin edit is an edit of the declaration
            (Path(tmp) / deps.OVERRIDES).write_text("pkg-b==2.1\n")
            self.assertNotEqual(deps.declaration_digest(before), digest)

    def test_the_banner_records_the_override_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = self.make_adapter_with_overrides(Path(tmp), "pkg-b==2.0\n")
            text = deps.banner(adapter, "channel", deps.CHANNEL_URL.format(channel="cpu-test"), ["x86_64"], True)
        self.assertIn(f"#   overrides    {deps.OVERRIDES}", text.splitlines())
        self.assertIn(f"--override {deps.OVERRIDES}", text)

    def test_an_override_of_a_direct_pin_is_rejected(self) -> None:
        """`make deps` and `make deps-verify` must agree on such an override."""
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n")
            (Path(tmp) / deps.OVERRIDES).write_text("pkg-a==1.1\n")
            problems = deps.override_problems(adapter)
        self.assertEqual(len(problems), 1)
        self.assertIn("pkg-a", problems[0])

    def test_a_transitive_override_is_not_a_problem(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n")
            (Path(tmp) / deps.OVERRIDES).write_text("pkg-b==2.0\n")
            self.assertEqual(deps.override_problems(adapter), [])


class PlatformTest(unittest.TestCase):
    def test_short_name_is_expanded(self) -> None:
        self.assertEqual(deps.uv_platform("aarch64"), "aarch64-manylinux_2_34")

    def test_explicit_triple_is_kept(self) -> None:
        self.assertEqual(deps.uv_platform("x86_64-manylinux_2_28"), "x86_64-manylinux_2_28")


class SpecifierTest(unittest.TestCase):
    """A committed direct pin has to be a version the declaration allows."""

    def test_exact_compatible_and_ordered_specifiers(self) -> None:
        self.assertTrue(deps.satisfies("==0.4.13", "0.4.13"))
        self.assertFalse(deps.satisfies("==0.4.13", "0.4.12"))
        self.assertTrue(deps.satisfies("~=1.0.6", "1.0.7"))
        self.assertFalse(deps.satisfies("~=1.0.6", "1.1.0"))
        self.assertTrue(deps.satisfies(">=2.0.0,<3", "2.3.3"))
        self.assertFalse(deps.satisfies(">=2.0.0,<3", "3.0.0"))
        self.assertTrue(deps.satisfies("==1.2.*", "1.2.9"))
        self.assertFalse(deps.satisfies("==1.2.*", "1.3.0"))

    def test_unknown_specifier_is_an_error_not_a_pass(self) -> None:
        with self.assertRaises(ValueError):
            deps.satisfies("^1.2", "1.2.0")

    def test_a_wildcard_keeps_the_segments_it_names(self) -> None:
        """`==1.0.*` is the 1.0 series: a trimmed prefix would widen it to every 1.x."""
        self.assertTrue(deps.satisfies("==1.0.*", "1.0"))
        self.assertTrue(deps.satisfies("==1.0.*", "1.0.5"))
        self.assertFalse(deps.satisfies("==1.0.*", "1.1.0"))
        self.assertFalse(deps.satisfies("==1.0.*", "1.9.9"))
        # A wildcard on the major alone still covers the whole major.
        self.assertTrue(deps.satisfies("==1.*", "1.9.9"))

    def test_a_compatible_release_ending_in_zero_fixes_its_minor(self) -> None:
        """`~=1.0.0` is `>=1.0.0, ==1.0.*`, so 1.1 is not a candidate."""
        self.assertTrue(deps.satisfies("~=1.0.0", "1.0"))
        self.assertTrue(deps.satisfies("~=1.0.0", "1.0.5"))
        self.assertFalse(deps.satisfies("~=1.0.0", "1.1.0"))
        # One segment fewer leaves the minor free, as PEP 440 says it does.
        self.assertTrue(deps.satisfies("~=1.0", "1.9.0"))

    def test_an_excluding_wildcard_is_compared_not_rejected(self) -> None:
        """`!=1.0.*` is a PEP 440 specifier, not an unsupported clause."""
        self.assertFalse(deps.satisfies("!=1.0.*", "1.0.5"))
        self.assertTrue(deps.satisfies("!=1.0.*", "1.1.0"))
        self.assertTrue(deps.satisfies("!=1.0.*", "2.0.0"))
        self.assertTrue(deps.satisfies(">=1.0,!=1.0.*", "1.1.0"))

    def test_a_post_release_follows_its_final_release(self) -> None:
        """1.0.6.post1 satisfies a range that admits 1.0.6, and sorts after it."""
        self.assertTrue(deps.satisfies("~=1.0.6", "1.0.6.post1"))
        self.assertTrue(deps.satisfies(">=1.0.6,<1.0.7", "1.0.6.post1"))
        self.assertGreater(deps.version_key("1.0.6.post1"), deps.version_key("1.0.6"))

    def test_a_post_release_is_not_the_final_release(self) -> None:
        """An exact pin still means that release, not its post-release."""
        self.assertFalse(deps.satisfies("==1.0.6", "1.0.6.post1"))
        self.assertTrue(deps.satisfies("==1.0.6.post1", "1.0.6.post1"))

    def test_a_pre_release_still_precedes_its_final_release(self) -> None:
        self.assertLess(deps.version_key("1.0rc1"), deps.version_key("1.0"))
        self.assertFalse(deps.satisfies(">=1.0", "1.0rc1"))

    def test_a_local_build_label_does_not_move_the_public_version(self) -> None:
        """`==0.4.12` matches the midstream's `0.4.12+rhaiv.1` build."""
        self.assertTrue(deps.satisfies("==0.4.12", "0.4.12+rhaiv.1"))
        self.assertTrue(deps.satisfies(">=0.4.11,<0.4.13", "0.4.12+rhaiv.1"))
        self.assertFalse(deps.satisfies("!=0.4.12", "0.4.12+rhaiv.1"))
        self.assertEqual(deps.version_key("0.4.12+rhaiv.1"), deps.version_key("0.4.12"))

    def test_drift_names_the_pin_the_declaration_forbids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=2.0.0\nsdk[adapter]~=1.0.6\n")
            pins = {
                "pkg-a": deps.Resolved(version="1.9.0"),
                "sdk": deps.Resolved(version="1.0.7"),
            }
            drift = deps.direct_drift(adapter, pins)
        self.assertEqual(drift, [("pkg-a", ">=2.0.0", "1.9.0")])

    def test_drift_catches_a_pin_outside_a_wildcard_series(self) -> None:
        """The guard still fails a pin a `==X.Y.*` clause forbids."""
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a==1.0.*\n")
            pins = {
                "pkg-a": deps.Resolved(version="1.9.0"),
            }
            drift = deps.direct_drift(adapter, pins)
        self.assertEqual(drift, [("pkg-a", "==1.0.*", "1.9.0")])


class ExplicitSelectionTest(unittest.TestCase):
    """Naming an unconverted adapter must not overwrite its hand-built lock."""

    def test_lock_refuses_an_adapter_without_a_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n", manifest={}, has_manifest=False)
            (Path(tmp) / deps.PYPI_LOCK).write_text("pkg-a==0.1  # hand-built\n")
            with mock.patch("sys.stderr") as stderr:
                status = deps.cmd_lock([adapter])
            message = "".join(call.args[0] for call in stderr.write.call_args_list)
            committed = (Path(tmp) / deps.PYPI_LOCK).read_text()
        self.assertEqual(status, 2)
        self.assertIn("not converted", message)
        self.assertEqual(committed, "pkg-a==0.1  # hand-built\n")


class ManifestImageTest(unittest.TestCase):
    """The manifest's base image is authoritative, so it is checked."""

    MANIFEST = {
        "channel": "cpu-test",
        "platforms": ["x86_64"],
        "base_image": "quay.io/aipcc/base-images/cpu-test",
    }

    def verify(self, containerfile: str, manifest: dict | None = None) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(
                Path(tmp), "pkg-a>=1.0\n", manifest=manifest or self.MANIFEST, has_manifest=True
            )
            (Path(tmp) / "Containerfile").write_text(containerfile)
            (Path(tmp) / deps.PYPI_LOCK).write_text("pkg-a==1.0\n")
            (Path(tmp) / deps.CHANNEL_LOCK).write_text("pkg-a==1.0\n")
            with mock.patch("sys.stderr") as stderr:
                status = deps.cmd_verify([adapter])
            return status, "".join(call.args[0] for call in stderr.write.call_args_list)

    def problems(self, manifest: dict, containerfile: str) -> list[str]:
        """The manifest checks on their own, so no resolver is involved."""
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n", manifest=manifest, has_manifest=True)
            (Path(tmp) / "Containerfile").write_text(containerfile)
            return deps.manifest_problems(adapter)

    def test_a_containerfile_that_does_not_name_the_image_is_a_config_error(self) -> None:
        status, message = self.verify("FROM registry.access.redhat.com/ubi9/python-312:latest\n")
        self.assertEqual(status, 1)
        self.assertIn("is not named in the Containerfile", message)

    def test_a_base_image_on_another_channel_is_a_config_error(self) -> None:
        other = dict(self.MANIFEST, base_image="quay.io/aipcc/base-images/cpu-other")
        status, message = self.verify(
            "# quay.io/aipcc/base-images/cpu-other:<tag>@sha256:<digest>\n", manifest=other
        )
        self.assertEqual(status, 1)
        self.assertIn("does not match channel", message)

    def test_a_tagged_base_image_is_accepted(self) -> None:
        """The manifest is where the tag lives, so a tagged value is the normal one."""
        manifest = dict(self.MANIFEST, base_image="quay.io/aipcc/base-images/cpu-test:1.2.3")
        problems = self.problems(manifest, "# quay.io/aipcc/base-images/cpu-test:<tag>\n")
        self.assertEqual(problems, [])

    def test_a_digest_pinned_base_image_is_accepted(self) -> None:
        """Renovate pins `tag@digest`; neither the tag nor the digest is a mismatch."""
        manifest = dict(
            self.MANIFEST,
            base_image="quay.io/aipcc/base-images/cpu-test:1.2.3@sha256:0123456789abcdef",
        )
        problems = self.problems(manifest, "# quay.io/aipcc/base-images/cpu-test:<tag>@sha256:<digest>\n")
        self.assertEqual(problems, [])

    def test_a_pin_does_not_hide_a_base_image_on_another_channel(self) -> None:
        """The repository is what has to match, so stripping the tag must not weaken it."""
        manifest = dict(
            self.MANIFEST,
            base_image="quay.io/aipcc/base-images/cpu-other:1.2.3@sha256:0123456789abcdef",
        )
        problems = self.problems(manifest, "FROM quay.io/aipcc/base-images/cpu-other@sha256:0123456789abcdef\n")
        self.assertEqual(problems, ["base_image quay.io/aipcc/base-images/cpu-other:1.2.3@sha256:0123456789abcdef does not match channel cpu-test"])


class ChannelCauseTest(unittest.TestCase):
    """The blocker text has to name what the channel does not publish."""

    VERSION = (
        "error: No solution found when resolving dependencies\n"
        "  cause: Because there is no version of thing[api]==0.4.13 and you require "
        "thing[api]==0.4.13, we can conclude that your requirements are unsatisfiable.\n"
    )
    # uv distinguishes a version it cannot serve from a name it has never heard of.
    ABSENT = (
        "error: No solution found when resolving dependencies\n"
        "  cause: Because elsewhere was not found in the package registry and you "
        "require elsewhere==1.0, we can conclude that your requirements are "
        "unsatisfiable.\n"
    )

    def test_a_missing_version_is_named(self) -> None:
        cause = deps.channel_cause(self.VERSION)
        self.assertIn("the channel does not publish: thing[api]", cause)

    def test_a_distribution_absent_from_the_channel_is_named(self) -> None:
        cause = deps.channel_cause(self.ABSENT)
        self.assertIn("the channel does not publish: elsewhere", cause)


class BlockedChannelTest(unittest.TestCase):
    """A pin the channel does not publish yet is recorded, not silently skipped."""

    MANIFEST = {
        "channel": "cpu-test",
        "platforms": ["x86_64"],
        "blocked_by": "lm-eval==0.4.13",
    }
    CAUSE = (
        "cause: Because there is no version of lm-eval[api]==0.4.13 and you require "
        "lm-eval[api]==0.4.13, we can conclude that your requirements are unsatisfiable.\n"
        "  (the channel does not publish: lm-eval[api])"
    )

    def adapter(self, tmp: Path) -> deps.Adapter:
        adapter = make_adapter(tmp, "lm-eval[api]==0.4.13\n", manifest=self.MANIFEST, has_manifest=True)
        dists = {"lm-eval": deps.Resolved(version="0.4.13", platforms={"x86_64"})}
        (tmp / deps.PYPI_LOCK).write_text(deps.render(adapter, "pypi", dists, deps.PYPI_INDEX, ["x86_64"]))
        return adapter

    @staticmethod
    def resolve_blocked(adapter, flavour, workdir, *, seed=None):
        if flavour == "channel":
            raise deps.Blocker(BlockedChannelTest.CAUSE)
        return {"lm-eval": deps.Resolved(version="0.4.13", platforms={"x86_64"})}, deps.PYPI_INDEX, ["x86_64"]

    def test_a_recorded_blocker_does_not_require_a_channel_lock(self) -> None:
        self.assertNotIn(deps.CHANNEL_LOCK, deps.wanted(
            deps.Adapter(name="probe", path=Path("/nonexistent"), manifest=self.MANIFEST)
        ))

    def test_verify_passes_while_the_channel_still_cannot_serve_the_pin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = self.adapter(Path(tmp))
            with mock.patch.object(deps, "resolve", self.resolve_blocked):
                status = deps.cmd_verify([adapter])
        self.assertEqual(status, 0)

    def test_verify_fails_once_the_channel_serves_the_pin(self) -> None:
        """The note cannot outlive its cause: the moment it resolves, the key is stale."""
        def resolve(adapter, flavour, workdir, *, seed=None):
            return {"lm-eval": deps.Resolved(version="0.4.13", platforms={"x86_64"})}, deps.PYPI_INDEX, ["x86_64"]

        with tempfile.TemporaryDirectory() as tmp:
            adapter = self.adapter(Path(tmp))
            with mock.patch.object(deps, "resolve", resolve):
                with mock.patch("sys.stderr") as stderr:
                    status = deps.cmd_verify([adapter])
                message = "".join(call.args[0] for call in stderr.write.call_args_list)
        self.assertEqual(status, 1)
        self.assertIn("remove the key", message)

    def test_a_committed_channel_lock_under_a_recorded_blocker_is_a_config_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = self.adapter(Path(tmp))
            (Path(tmp) / deps.CHANNEL_LOCK).write_text("lm-eval==0.4.13\n")
            with mock.patch("sys.stderr") as stderr:
                status = deps.cmd_verify([adapter])
            message = "".join(call.args[0] for call in stderr.write.call_args_list)
        self.assertEqual(status, 1)
        self.assertIn("remove the key or the lock", message)

    def test_a_blocker_naming_an_absent_distribution_is_accepted(self) -> None:
        """uv says "was not found in the package registry", not "no version of"."""
        manifest = {"channel": "cpu-test", "platforms": ["x86_64"], "blocked_by": "elsewhere==1.0"}
        cause = deps.channel_cause(
            "error: No solution found when resolving dependencies\n"
            "  cause: Because elsewhere was not found in the package registry and you "
            "require elsewhere==1.0, we can conclude that your requirements are "
            "unsatisfiable.\n"
        )

        def resolve(adapter, flavour, workdir, *, seed=None):
            if flavour == "channel":
                raise deps.Blocker(cause)
            return {"elsewhere": deps.Resolved(version="1.0", platforms={"x86_64"})}, deps.PYPI_INDEX, ["x86_64"]

        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "elsewhere==1.0\n", manifest=manifest, has_manifest=True)
            dists = {"elsewhere": deps.Resolved(version="1.0", platforms={"x86_64"})}
            (Path(tmp) / deps.PYPI_LOCK).write_text(
                deps.render(adapter, "pypi", dists, deps.PYPI_INDEX, ["x86_64"])
            )
            with mock.patch.object(deps, "resolve", resolve):
                status = deps.cmd_verify([adapter])
        self.assertEqual(status, 0)

    def test_verify_fails_when_the_gap_is_a_different_distribution(self) -> None:
        def resolve(adapter, flavour, workdir, *, seed=None):
            if flavour == "channel":
                raise deps.Blocker(
                    "cause: no version of something-else\n"
                    "  (the channel does not publish: something-else)"
                )
            return {"lm-eval": deps.Resolved(version="0.4.13", platforms={"x86_64"})}, deps.PYPI_INDEX, ["x86_64"]

        with tempfile.TemporaryDirectory() as tmp:
            adapter = self.adapter(Path(tmp))
            with mock.patch.object(deps, "resolve", resolve):
                with mock.patch("sys.stderr"):
                    status = deps.cmd_verify([adapter])
        self.assertEqual(status, 1)


class ReportTest(unittest.TestCase):
    """The CI artefact has to say why an adapter is missing, not omit it."""

    def test_a_manifest_without_a_channel_is_reported_not_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = make_adapter(Path(tmp), "pkg-a>=1.0\n", manifest={}, has_manifest=True)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = deps.cmd_report([adapter])
        self.assertEqual(status, 2)
        self.assertIn("Configuration error", output.getvalue())
        self.assertIn("has no `channel`", output.getvalue())


if __name__ == "__main__":
    unittest.main()
