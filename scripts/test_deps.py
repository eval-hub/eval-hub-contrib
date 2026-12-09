#!/usr/bin/env python3
"""Tests for the lock generator's parsing and rendering.

Run with: python3 -m unittest discover -s scripts -p 'test_*.py' -v
No network and no uv: everything here is a pure function of its input, so this
suite is cheap enough to run on every pull request.
"""

from __future__ import annotations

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
                "\n"
            )
            manifest = deps.parse_manifest(path)
        self.assertEqual(manifest["channel"], "cpu-torch9-el9")
        self.assertEqual(manifest["python"], "3.13")
        self.assertEqual(manifest["platforms"], ["x86_64", "aarch64"])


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


class PlatformTest(unittest.TestCase):
    def test_short_name_is_expanded(self) -> None:
        self.assertEqual(deps.uv_platform("aarch64"), "aarch64-manylinux_2_34")

    def test_explicit_triple_is_kept(self) -> None:
        self.assertEqual(deps.uv_platform("x86_64-manylinux_2_28"), "x86_64-manylinux_2_28")


if __name__ == "__main__":
    unittest.main()
