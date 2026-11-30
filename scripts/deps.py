#!/usr/bin/env python3
"""Generate and verify per-adapter dependency locks.

An adapter declares its dependencies once, in ``requirements.txt``.  Everything
else is derived from that declaration and a named index:

  requirements.lock          PyPI resolution  (community image, tests)
  requirements.aipcc.lock    AIPCC channel    (RHOAI image, Hermeto prefetch)

The channel lock is generated from the same declaration, so its direct pins are
identical by construction; only resolved transitives may move, and the moves are
printed by ``report``.  See docs/dependencies.md for the conventions and for what
to do when the channel cannot serve a pin.

Usage (usually through make):

  python3 scripts/deps.py lock   [ADAPTER ...]   # write the locks
  python3 scripts/deps.py verify [ADAPTER ...]   # fail if a lock is not current
  python3 scripts/deps.py report [ADAPTER ...]   # print the PyPI/channel diff

Exit codes: 0 ok, 1 stale or malformed lock, 2 the channel cannot resolve the
declaration (a blocker, not a defect in the lock).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ADAPTERS_DIR = ROOT / "adapters"
PYPI_INDEX = "https://pypi.org/simple"
CHANNEL_URL = "https://packages.redhat.com/api/pypi/public-rhai/{channel}/simple/"
DEFAULT_PYTHON = "3.12"
#: Architecture names in aipcc.yaml are short (x86_64); uv wants a platform triple.
MANYLINUX = "manylinux_2_34"

#: Index settings that must not reach the resolver. ``--default-index`` sits
#: below ``UV_INDEX`` in uv's precedence and an extra index is searched first, so
#: a developer's mirror would silently decide what the lock pins while the lock
#: header still names the public index. Network and TLS settings are kept.
INDEX_ENV = (
    "UV_INDEX",
    "UV_INDEX_URL",
    "UV_EXTRA_INDEX_URL",
    "UV_DEFAULT_INDEX",
    "UV_FIND_LINKS",
    "UV_NO_INDEX",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
    "PIP_FIND_LINKS",
    "PIP_NO_INDEX",
)

PYPI_LOCK = "requirements.lock"
CHANNEL_LOCK = "requirements.aipcc.lock"
MANIFEST = "aipcc.yaml"
DECLARATION = "requirements.txt"

# `pkg==1.2.3` at the start of a line, optionally followed by a hash block.
BLOCK_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s\\;]+)")
DIRECT_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*(.*)$")


def uv_platform(arch: str) -> str:
    """Map a manifest architecture name to a uv ``--python-platform`` value."""
    return arch if "-" in arch else f"{arch}-{MANYLINUX}"


class Blocker(Exception):
    """The declaration cannot be resolved against the given index."""


@dataclass
class Resolved:
    """One distribution in a resolution."""

    version: str
    hashes: set[str] = field(default_factory=set)
    via: list[str] = field(default_factory=list)
    platforms: set[str] = field(default_factory=set)


@dataclass
class Adapter:
    name: str
    path: Path
    manifest: dict
    #: direct pins, name -> specifier, in declaration order
    direct: dict[str, str] = field(default_factory=dict)
    #: whether aipcc.yaml exists, which is the opt-in marker, channel or not
    has_manifest: bool = False

    @property
    def declaration(self) -> Path:
        return self.path / DECLARATION

    @property
    def channel(self) -> str | None:
        return self.manifest.get("channel")

    @property
    def platforms(self) -> list[str]:
        return self.manifest.get("platforms") or ["x86_64-manylinux_2_34"]

    @property
    def python(self) -> str:
        return self.manifest.get("python") or DEFAULT_PYTHON

    def has_lock(self, filename: str) -> bool:
        return (self.path / filename).is_file()


# --------------------------------------------------------------------------- #
# manifest and declaration parsing
# --------------------------------------------------------------------------- #
def parse_manifest(path: Path) -> dict:
    """Parse the deliberately flat aipcc.yaml.

    Only ``key: value`` and inline ``[a, b]`` lists are supported, which is the
    whole vocabulary the manifest needs; that keeps this script importable with
    no third-party packages.
    """
    manifest: dict = {}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key, value = key.strip(), value.strip()
        if value.startswith("[") and value.endswith("]"):
            manifest[key] = [item.strip() for item in value[1:-1].split(",") if item.strip()]
        else:
            manifest[key] = value.strip("'\"")
    return manifest


def parse_direct(path: Path) -> dict[str, str]:
    """Return the direct pins of a declaration, in file order."""
    direct: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = DIRECT_RE.match(line)
        if not match:
            continue
        name = match.group(1).lower().replace("_", "-")
        direct[name] = (match.group(2) or "") + match.group(3)
    return direct


def parse_lock(path: Path) -> dict[str, Resolved]:
    """Parse a uv-compiled lockfile into distributions."""
    resolved: dict[str, Resolved] = {}
    current: tuple[str, Resolved] | None = None
    in_via = False
    for raw in path.read_text().splitlines():
        # uv terminates every line of a multi-line block except the last with a
        # backslash; it is continuation syntax, not part of the hash.
        line = raw.strip().removesuffix("\\").strip()
        if not line:
            current, in_via = None, False
            continue
        if line.startswith("--hash="):
            if current:
                current[1].hashes.add(line[len("--hash=") :])
            in_via = False
            continue
        if line.startswith("# via"):
            in_via = True
            rest = line[len("# via") :].strip()
            if rest and current:
                current[1].via.append(rest)
            continue
        if line.startswith("#"):
            if in_via and current:
                current[1].via.append(line.lstrip("#").strip())
            continue
        match = BLOCK_RE.match(line)
        if match:
            if ";" in line:
                # Markers and direct URLs are not modelled: fail loudly rather than
                # silently drop a constraint from the lock.
                raise SystemExit(f"deps: {path.name}: unsupported resolver output: {line}")
            name = match.group(1).lower().replace("_", "-")
            current = (name, Resolved(version=match.group(2)))
            resolved[name] = current[1]
            in_via = False
            continue
        if " @ " in line:
            # A direct reference (git archive, URL) is not modelled: fail loudly
            # rather than silently drop a distribution from the lock.
            raise SystemExit(f"deps: {path.name}: unsupported direct reference: {line}")
    return resolved


def parse_pins(path: Path) -> dict[str, Resolved]:
    """Read the pins of a committed lock, ignoring what only the generator writes.

    The banner, the ``--index-url`` line, the hash continuations and any marker
    are not pins; this reads ``name==version`` and stops there, so the result can
    be handed back to uv as the versions a verification resolution must prefer.
    """
    pins: dict[str, Resolved] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split(";", 1)[0].strip().removesuffix("\\").strip()
        match = BLOCK_RE.match(line)
        if match:
            pins[match.group(1).lower().replace("_", "-")] = Resolved(version=match.group(2))
    return pins


# --------------------------------------------------------------------------- #
# resolution
# --------------------------------------------------------------------------- #
def uv() -> str:
    found = os.environ.get("UV") or shutil.which("uv")
    if not found:
        sys.exit("deps: uv is not installed (https://docs.astral.sh/uv/)")
    return found


def resolution_env() -> dict[str, str]:
    """The caller's environment with every inherited index setting removed."""
    return {key: value for key, value in os.environ.items() if key not in INDEX_ENV}


def uv_compile(adapter: Adapter, index: str, platform: str, dest: Path, *, hashes: bool, no_build: bool) -> None:
    """Resolve the declaration for one platform into ``dest``."""
    cmd = [
        uv(), "pip", "compile", str(adapter.declaration),
        "--python-version", adapter.python,
        "--python-platform", uv_platform(platform),
        "--default-index", index,
        # A uv.toml or pyproject.toml on the way up from the working directory can
        # add an index that takes part in the resolution even though --default-index
        # wins over its default: an extra-index-url in a developer's configuration
        # was enough to make uv fetch from it. Ignore configuration files outright,
        # so the named index is the only source.
        "--no-config",
        "--no-header", "--quiet",
        "--output-file", str(dest),
    ]
    if hashes:
        cmd.append("--generate-hashes")
    if no_build:
        cmd.append("--no-build")
    result = subprocess.run(cmd, capture_output=True, text=True, env=resolution_env())
    if result.returncode != 0:
        raise Blocker(channel_cause(result.stderr) or result.stderr.strip())


def channel_cause(stderr: str) -> str:
    """Keep the actionable part of a uv resolution failure."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    keep = [line for line in lines if line.startswith(("error:", "cause:", "hint:"))]
    if not keep:
        return ""
    cause = next((line for line in keep if line.startswith("cause:")), keep[0])
    missing = re.findall(r"no version of ([A-Za-z0-9._-]+(?:\[[a-z,]+\])?)", cause)
    if missing:
        return f"{cause}\n  (the channel does not publish: {', '.join(dict.fromkeys(missing))})"
    return cause


def resolve(
    adapter: Adapter,
    flavour: str,
    workdir: Path,
    *,
    seed: dict[str, Resolved] | None = None,
) -> tuple[dict[str, Resolved], str, list[str]]:
    """Resolve one flavour; return (distributions, index, platforms).

    ``seed`` pins the resolution to the versions it names: uv treats an existing
    output file as its preference list, and only ``--upgrade`` moves those pins.
    Verification uses it to ask whether the declaration still resolves to what the
    lock commits, rather than what happens to be newest on the index today.
    """
    if flavour == "pypi":
        index = PYPI_INDEX
        platforms = [adapter.platforms[0]]
        hashes, no_build = False, False
    else:
        if not adapter.channel:
            raise SystemExit(f"deps: {adapter.name}: {MANIFEST} has no channel")
        index = CHANNEL_URL.format(channel=adapter.channel)
        platforms = adapter.platforms
        hashes, no_build = True, True

    # uv prefers the versions already pinned in the output file it writes, so the
    # file must not outlive this resolution: one left behind by another adapter —
    # or by the other flavour of this one — would seed these pins. Each
    # resolution therefore gets a directory of its own under the caller's.
    workdir = Path(tempfile.mkdtemp(dir=workdir, prefix=f"{adapter.name}-{flavour}-"))

    merged: dict[str, Resolved] = {}
    conflicts: dict[str, set[str]] = {}
    for platform in platforms:
        out = workdir / f"{flavour}-{platform}.txt"
        if seed:
            out.write_text(
                "".join(f"{name}=={dist.version}\n" for name, dist in sorted(seed.items())),
                encoding="utf-8",
                newline="\n",
            )
        try:
            uv_compile(adapter, index, platform, out, hashes=hashes, no_build=no_build)
        except Blocker as blocker:
            if flavour == "pypi":
                # Not a channel gap: the declaration itself is broken.
                raise SystemExit(f"deps: {adapter.name}: PyPI resolution failed — {blocker}") from None
            raise
        for name, dist in parse_lock(out).items():
            if name not in merged:
                merged[name] = dist
                conflicts[name] = {dist.version}
            else:
                conflicts[name].add(dist.version)
                merged[name].hashes |= dist.hashes
                for via in dist.via:
                    if via not in merged[name].via:
                        merged[name].via.append(via)
            merged[name].platforms.add(platform)

    disagree = {name: versions for name, versions in conflicts.items() if len(versions) > 1}
    if disagree:
        detail = "; ".join(f"{name}: {sorted(versions)}" for name, versions in sorted(disagree.items()))
        raise SystemExit(f"deps: {adapter.name}: platforms resolve different versions — {detail}")

    # keep `# via` annotations in a stable order so the lock is byte-stable
    for dist in merged.values():
        dist.via = sorted(dist.via)
    return merged, index, platforms


# --------------------------------------------------------------------------- #
# emission
# --------------------------------------------------------------------------- #
def declaration_digest(adapter: Adapter) -> str:
    """Hash of the pins themselves, so a comment edit does not invalidate a lock."""
    pins = [
        line.split("#", 1)[0].strip()
        for line in adapter.declaration.read_text().splitlines()
        if line.split("#", 1)[0].strip()
    ]
    return hashlib.sha256("\n".join(pins).encode()).hexdigest()[:16]


def banner(adapter: Adapter, flavour: str, index: str, platforms: list[str], hashes: bool) -> str:
    digest = declaration_digest(adapter)
    if flavour == "pypi":
        purpose = "PyPI resolution — community image and tests"
    else:
        purpose = "AIPCC channel resolution — RHOAI image and Hermeto prefetch"
    triples = ", ".join(uv_platform(platform) for platform in platforms)
    flags = [f"--python-platform {triples}"]
    if hashes:
        flags.append("--generate-hashes")
    if flavour != "pypi":
        flags.append("--no-build")
    return "\n".join(
        [
            "# GENERATED FILE — do not edit. Change requirements.txt, then run `make deps`.",
            "#",
            f"#   adapter      {adapter.name}",
            f"#   purpose      {purpose}",
            f"#   index        {index}",
            f"#   python       {adapter.python}",
            f"#   platforms    {', '.join(platforms)}",
            f"#   declaration  {DECLARATION} (pins sha256 {digest})",
            f"#   generator    uv pip compile {DECLARATION} --python-version {adapter.python} "
            + " ".join(flags),
            "#",
            "",
        ]
    )


def coverage_marker(name: str, dist: Resolved, platforms: list[str]) -> str:
    """Say where a distribution that only some declared platforms publish applies.

    The channel lock is one file for a multi-arch prefetch, so a pin the channel
    publishes for x86_64 and aarch64 only has to carry that condition: installed
    unconditionally it fails on ppc64le, where no matching wheel exists and the
    build is resolved with --no-build.
    """
    covered = [platform for platform in platforms if platform in dist.platforms]
    if len(covered) == len(platforms):
        return ""
    if not covered:
        raise SystemExit(f"deps: {name} is resolved for none of the declared platforms")
    machines = [uv_platform(platform).split("-", 1)[0] for platform in covered]
    return " ; " + " or ".join(f'platform_machine == "{machine}"' for machine in machines)


def render(adapter: Adapter, flavour: str, dists: dict[str, Resolved], index: str, platforms: list[str]) -> str:
    hashes = flavour != "pypi"
    out = [banner(adapter, flavour, index, platforms, hashes), f"--index-url {index}", ""]
    for name in sorted(dists):
        dist = dists[name]
        if hashes and not dist.hashes:
            raise SystemExit(f"deps: {adapter.name}: {name}=={dist.version} has no published hash")
        head = f"{name}=={dist.version}{coverage_marker(name, dist, platforms)}"
        if hashes and dist.hashes:
            hashes_sorted = sorted(dist.hashes)
            out.append(head + " \\")
            for i, digest in enumerate(hashes_sorted):
                suffix = " \\" if i < len(hashes_sorted) - 1 else ""
                out.append(f"    --hash={digest}{suffix}")
        else:
            out.append(head)
        if dist.via:
            out.append("    # via")
            out.extend(f"    #   {via}" for via in dist.via)
    return "\n".join(out) + "\n"


def write_lock(path: Path, text: str) -> None:
    """Write a lock the way verification reads it back: UTF-8, LF, no translation."""
    path.write_text(text, encoding="utf-8", newline="\n")


def lock_matches(committed: Path, expected: str) -> bool:
    """Compare the committed bytes, not decoded text.

    ``read_text()`` applies universal newlines, so a lock whose only change is
    CRLF line endings decoded equal to the LF output and verification called it
    current. The bytes are what the prefetch and the build read.
    """
    return committed.read_bytes() == expected.encode("utf-8")


# --------------------------------------------------------------------------- #
# adapters
# --------------------------------------------------------------------------- #
def load(name: str) -> Adapter:
    path = ADAPTERS_DIR / name
    if not (path / DECLARATION).is_file():
        sys.exit(f"deps: no {DECLARATION} in adapters/{name}")
    manifest_path = path / MANIFEST
    manifest = parse_manifest(manifest_path) if manifest_path.is_file() else {}
    return Adapter(
        name=name,
        path=path,
        manifest=manifest,
        direct=parse_direct(path / DECLARATION),
        has_manifest=manifest_path.is_file(),
    )


def selected(explicit: list[str]) -> list[Adapter]:
    """Adapters to act on: explicit names, or every adapter that opted in.

    ``aipcc.yaml`` is the opt-in marker, so adding a lock for one adapter never
    rewrites another adapter's hand-maintained files.
    """
    if explicit:
        return [load(name) for name in explicit]
    names = sorted(entry.name for entry in ADAPTERS_DIR.iterdir() if (entry / MANIFEST).is_file())
    return [load(name) for name in names]


def wanted(adapter: Adapter) -> list[str]:
    files = []
    if adapter.channel:
        files.append(CHANNEL_LOCK)
    files.append(PYPI_LOCK)
    return files


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_lock(adapters: list[Adapter]) -> int:
    status = 0
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        for adapter in adapters:
            if adapter.has_manifest and not adapter.channel:
                # aipcc.yaml claims the adapter is converted, so a missing channel
                # is a misconfiguration; writing only its PyPI lock would hide it.
                print(f"[CONFIG] {adapter.name}: {MANIFEST} has no channel", file=sys.stderr)
                status = 2
                continue
            for flavour, filename in (("pypi", PYPI_LOCK), ("channel", CHANNEL_LOCK)):
                if filename not in wanted(adapter):
                    continue
                try:
                    dists, index, platforms = resolve(adapter, flavour, workdir)
                except Blocker as blocker:
                    print(f"[gap] {adapter.name}: {flavour} cannot resolve\n  {blocker}", file=sys.stderr)
                    status = 2
                    continue
                write_lock(adapter.path / filename, render(adapter, flavour, dists, index, platforms))
                print(f"[ok]  {adapter.name}: wrote {filename} ({len(dists)} packages)")
    return status


def cmd_verify(adapters: list[Adapter]) -> int:
    stale = 0
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        for adapter in adapters:
            if not adapter.has_manifest:
                print(f"[skip] {adapter.name}: no {MANIFEST}, not converted")
                continue
            if not adapter.channel:
                # The manifest is present, so the adapter opted in; skipping it
                # here would report green while neither lock was checked.
                print(f"[CONFIG] {adapter.name}: {MANIFEST} has no channel", file=sys.stderr)
                stale += 1
                continue
            if not any(adapter.has_lock(f) for f in wanted(adapter)):
                print(f"[MISSING] {adapter.name}: no locks committed (run `make deps ADAPTERS={adapter.name}`)")
                stale += 1
                continue
            for flavour, filename in (("pypi", PYPI_LOCK), ("channel", CHANNEL_LOCK)):
                if filename not in wanted(adapter):
                    continue
                committed = adapter.path / filename
                # A lock is stale when the declaration no longer resolves to it, not
                # when the index has published something newer since. Resolve at the
                # committed versions; moving them is `make deps`, which is explicit.
                seed = parse_pins(committed) if committed.is_file() else None
                try:
                    dists, index, platforms = resolve(adapter, flavour, workdir, seed=seed)
                except Blocker as blocker:
                    print(f"[GAP] {adapter.name}: {filename} cannot be resolved\n  {blocker}", file=sys.stderr)
                    stale += 1
                    continue
                expected = render(adapter, flavour, dists, index, platforms)
                if not committed.is_file():
                    print(f"[MISSING] {adapter.name}: {filename} is not committed (run `make deps`)")
                    stale += 1
                elif not lock_matches(committed, expected):
                    print(f"[STALE] {adapter.name}: {filename} differs from the generator output"
                          f" (run `make deps ADAPTERS={adapter.name}`)")
                    stale += 1
                else:
                    print(f"[ok]  {adapter.name}: {filename} is current ({len(dists)} packages)")
    return 1 if stale else 0


def cmd_report(adapters: list[Adapter]) -> int:
    print("# Adapter dependency report\n")
    print("Generated by `make deps-report`. Not committed: it describes the current inputs.\n")
    blocked = 0
    for adapter in adapters:
        if not adapter.channel:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            try:
                pypi, pypi_index, _ = resolve(adapter, "pypi", workdir)
                channel, channel_index, channel_platforms = resolve(adapter, "channel", workdir)
            except Blocker as blocker:
                blocked += 1
                print(f"## {adapter.name}\n")
                print(f"**Blocked.** The channel cannot serve this declaration:\n")
                print(f"```\n{blocker}\n```\n")
                print("Either onboard the missing distribution into AIPCC, or move the declaration")
                print("to a version the channel publishes.\n")
                continue

        print(f"## {adapter.name}\n")
        print(f"| | |")
        print(f"|---|---|")
        print(f"| declaration | `{DECLARATION}`, {len(adapter.direct)} direct pins |")
        print(f"| PyPI | {len(pypi)} packages from `{pypi_index}` |")
        print(f"| channel | {len(channel)} packages from `{channel_index}` |")
        print(f"| channel platforms | {', '.join(channel_platforms)} |")
        print("")

        direct_moves = [
            (name, direct_version(pypi, name), direct_version(channel, name))
            for name in adapter.direct
            if name in pypi and name in channel and pypi[name].version != channel[name].version
        ]
        print("**Direct pins** — identical by construction unless listed here:\n")
        if direct_moves:
            print("| direct pin | PyPI | channel |")
            print("|---|---|---|")
            for name, a, b in direct_moves:
                print(f"| `{name}` | {a} | {b} |")
            print("\nA difference here means the two indexes resolved the range differently: move")
            print("the declaration to a version both publish, or onboard the newer one.\n")
        else:
            print("all direct pins resolve to the same version on both indexes.\n")

        moved = [
            (name, pypi[name].version, channel[name].version)
            for name in sorted(set(pypi) & set(channel))
            if pypi[name].version != channel[name].version
        ]
        only_pypi = sorted(set(pypi) - set(channel))
        only_channel = sorted(set(channel) - set(pypi))
        print("**Resolved transitives** — allowed to move; this is the diff a reviewer reads:\n")
        print(f"| | count |\n|---|---|")
        print(f"| same version | {len(set(pypi) & set(channel)) - len(moved)} |")
        print(f"| different version | {len(moved)} |")
        print(f"| only on PyPI | {len(only_pypi)} |")
        print(f"| only on the channel | {len(only_channel)} |")
        if moved:
            print("\n| package | PyPI | channel |")
            print("|---|---|---|")
            for name, a, b in moved:
                print(f"| `{name}` | {a} | {b} |")
        if only_pypi:
            print(f"\nOnly on PyPI: {', '.join(f'`{n}`' for n in only_pypi)}")
        if only_channel:
            print(f"\nOnly on the channel: {', '.join(f'`{n}`' for n in only_channel)}")

        partial = sorted(name for name, dist in channel.items() if len(dist.platforms) < len(channel_platforms))
        if partial:
            print("\n**Platform coverage** — present on some channel platforms only:\n")
            for name in partial:
                missing = [p for p in channel_platforms if p not in channel[name].platforms]
                print(f"- `{name}`: absent on {', '.join(missing)}")
        print("")
    return 2 if blocked else 0


def direct_version(dists: dict[str, Resolved], name: str) -> str:
    dist = dists.get(name)
    return dist.version if dist else "-"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["lock", "verify", "report"])
    parser.add_argument("adapters", nargs="*", help="adapter names (default: every converted adapter)")
    args = parser.parse_args(argv)
    adapters = selected(args.adapters or [a for a in os.environ.get("ADAPTERS", "").split() if a])
    if not adapters:
        print("deps: nothing to do — no adapter has a lock or aipcc.yaml yet", file=sys.stderr)
        return 0
    return {"lock": cmd_lock, "verify": cmd_verify, "report": cmd_report}[args.command](adapters)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
