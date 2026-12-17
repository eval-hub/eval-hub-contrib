#!/usr/bin/env python3
"""Generate and verify per-adapter dependency locks.

An adapter declares its dependencies once, in ``requirements.txt``.  Everything
else is derived from that declaration and a named index:

  requirements.lock          PyPI resolution  (community image, tests)
  requirements.aipcc.lock    AIPCC channel    (RHOAI image, Hermeto prefetch)

The channel lock is generated from the same declaration, so an exact ``==`` pin is
identical in both by construction; a range is resolved by each index on its own,
so a direct pin may move and only resolved transitives may otherwise differ.  The
moves are printed by ``report``.  See docs/dependencies.md for the conventions and
for what to do when the channel cannot serve a pin.

An adapter whose channel does not publish one of its pins yet records that in
``aipcc.yaml`` as ``blocked_by``: the PyPI lock is generated and verified, the
channel lock is not written, and verification fails as soon as the channel starts
serving the pin so the blocker cannot outlive its cause.

Usage (usually through make):

  python3 scripts/deps.py lock   [ADAPTER ...]   # write the locks
  python3 scripts/deps.py verify [ADAPTER ...]   # fail if a lock is not current
  python3 scripts/deps.py report [ADAPTER ...]   # print the PyPI/channel diff

Exit codes: 0 ok, 1 stale or malformed lock, 2 a configuration error or a channel
that cannot resolve the declaration (a blocker, not a defect in the lock).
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
#: Optional pins a normal resolve cannot express (a pin that conflicts with a
#: dependency's own metadata, such as lighteval's nltk raise). Passed to uv as
#: ``--override`` for both flavours, so the two locks stay one declaration's
#: two resolutions rather than drifting into two hand-maintained files.
OVERRIDES = "requirements-overrides.txt"

# `pkg==1.2.3` at the start of a line, optionally followed by a hash block.
BLOCK_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s\\;]+)")
DIRECT_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*(.*)$")
EXTRAS_RE = re.compile(r"^\[[^\]]*\]")
VERSION_RE = re.compile(r"^v?(\d+(?:\.\d+)*)([a-zA-Z0-9.+!_-]*)$")
SPEC_RE = re.compile(r"^(===|==|!=|~=|>=|<=|>|<)\s*(\S+)$")
#: Prefix of the sentence ``channel_cause`` builds when the channel lacks a name.
BLOCKED_MARKER = "the channel does not publish: "


def uv_platform(arch: str) -> str:
    """Map a manifest architecture name to a uv ``--python-platform`` value."""
    return arch if "-" in arch else f"{arch}-{MANYLINUX}"


def normalise(name: str) -> str:
    """A distribution name in the form the locks and the parser use."""
    return EXTRAS_RE.sub("", name.strip()).lower().replace("_", "-")


def version_key(version: str) -> tuple[tuple[int, ...], int, str]:
    """A comparable key for the versions these declarations and indexes use.

    Full PEP 440 is out of scope for a generator that must stay importable with no
    third-party packages, but the orderings a pin can hit are modelled: a
    pre-release sorts before the release it precedes, a post-release after it, and
    a local build label does not move the public version at all — `==1.0` matches
    `1.0+rhaiv.1`, which is the label the midstream release tags produce. A version
    this cannot read is an error rather than a silent pass, so a lock the check
    does not understand is reported instead of accepted.

    Trailing zeros are dropped because PEP 440 equality ignores them, so this key
    is for ordering and for an exact clause only. A clause that keeps the release
    segment structure needs `release_key` instead.
    """
    match = VERSION_RE.match(version.strip())
    if not match:
        raise ValueError(f"cannot compare version {version!r}")
    release = tuple(int(part) for part in match.group(1).split("."))
    while len(release) > 1 and release[-1] == 0:
        release = release[:-1]
    suffix = match.group(2).lower()
    # A local version label is metadata: PEP 440 ignores it unless the specifier
    # names one, and a declaration pin does not.
    suffix = suffix.partition("+")[0]
    if re.match(r"^(\.post|\.rev|\.r\d|-\d)", suffix):
        rank = 2  # post-release: follows its final release
    elif suffix:
        rank = 0  # dev, a, b, rc, pre: precedes its final release
    else:
        rank = 1
    return release, rank, suffix


def release_key(version: str) -> tuple[int, ...]:
    """The release segments exactly as written, trailing zeros kept.

    ``version_key`` drops trailing zeros because `1.2` and `1.2.0` are the same
    release, but a clause that keeps the segment structure has to compare the
    segments the specifier wrote: ``==1.0.*`` is the 1.0 series, not every 1.x, and
    ``~=1.0.0`` fixes the minor at 0. Trimming first would widen both.
    """
    match = VERSION_RE.match(version.strip())
    if not match:
        raise ValueError(f"cannot compare version {version!r}")
    return tuple(int(part) for part in match.group(1).split("."))


def covers_prefix(wanted: str, version: str) -> bool:
    """Whether ``version`` sits under the ``X.Y.*`` prefix ``wanted`` names."""
    prefix = release_key(wanted[:-2])
    return release_key(version)[: len(prefix)] == prefix


def satisfies(specifier: str, version: str) -> bool:
    """Whether ``version`` meets a declaration specifier such as ``~=1.0.6``."""
    for clause in specifier.split(","):
        clause = clause.strip()
        if not clause:
            continue
        match = SPEC_RE.match(clause)
        if not match:
            raise ValueError(f"unsupported specifier {clause!r}")
        operator, wanted = match.groups()
        if operator == "===":
            ok = version.strip() == wanted
        elif operator == "==":
            if wanted.endswith(".*"):
                ok = covers_prefix(wanted, version)
            else:
                ok = version_key(version) == version_key(wanted)
        elif operator == "!=":
            # PEP 440 allows the wildcard here too: `!=1.0.*` excludes that series
            # rather than being an unsupported clause.
            if wanted.endswith(".*"):
                ok = not covers_prefix(wanted, version)
            else:
                ok = version_key(version) != version_key(wanted)
        elif operator == ">=":
            ok = version_key(version) >= version_key(wanted)
        elif operator == "<=":
            ok = version_key(version) <= version_key(wanted)
        elif operator == ">":
            ok = version_key(version) > version_key(wanted)
        elif operator == "<":
            ok = version_key(version) < version_key(wanted)
        else:  # ~= : the last segment of the wanted release is free to move
            fixed = release_key(wanted)[:-1] or release_key(wanted)
            ok = version_key(version) >= version_key(wanted) and release_key(version)[: len(fixed)] == fixed
        if not ok:
            return False
    return True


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
    def blocked_by(self) -> str | None:
        """A pin the channel does not publish yet, recorded instead of a lock."""
        return self.manifest.get("blocked_by")

    @property
    def base_image(self) -> str | None:
        return self.manifest.get("base_image")

    @property
    def platforms(self) -> list[str]:
        return self.manifest.get("platforms") or ["x86_64-manylinux_2_34"]

    @property
    def python(self) -> str:
        return self.manifest.get("python") or DEFAULT_PYTHON

    def has_lock(self, filename: str) -> bool:
        return (self.path / filename).is_file()

    @property
    def overrides(self) -> Path | None:
        """The adapter's override file, if it has one."""
        path = self.path / OVERRIDES
        return path if path.is_file() else None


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
            manifest[key] = [item.strip().strip("'\"") for item in value[1:-1].split(",") if item.strip()]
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
    if adapter.overrides:
        cmd += ["--override", str(adapter.overrides)]
    result = subprocess.run(cmd, capture_output=True, text=True, env=resolution_env())
    if result.returncode != 0:
        raise Blocker(channel_cause(result.stderr) or result.stderr.strip())


#: How uv names a distribution it cannot serve. A version it does not have and a
#: name it has never heard of are different diagnostics, and both mean the channel
#: does not publish the pin a ``blocked_by`` records.
UNPUBLISHED_RE = (
    re.compile(r"no version of ([A-Za-z0-9._-]+(?:\[[a-z,]+\])?)"),
    re.compile(r"([A-Za-z0-9._-]+(?:\[[a-z,]+\])?) was not found in the package registry"),
)


def channel_cause(stderr: str) -> str:
    """Keep the actionable part of a uv resolution failure."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    keep = [line for line in lines if line.startswith(("error:", "cause:", "hint:"))]
    if not keep:
        return ""
    cause = next((line for line in keep if line.startswith("cause:")), keep[0])
    missing = [name for pattern in UNPUBLISHED_RE for name in pattern.findall(cause)]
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
    """Hash of the pins themselves, so a comment edit does not invalidate a lock.

    The overrides file's pins are folded into the same digest: they take part in
    every resolution, so editing them is editing the declaration.
    """
    files = [adapter.declaration]
    if adapter.overrides:
        files.append(adapter.overrides)
    pins: list[str] = []
    for path in files:
        pins.extend(
            line.split("#", 1)[0].strip()
            for line in path.read_text().splitlines()
            if line.split("#", 1)[0].strip()
        )
    return hashlib.sha256("\n".join(pins).encode()).hexdigest()[:16]


def banner(adapter: Adapter, flavour: str, index: str, platforms: list[str], hashes: bool) -> str:
    digest = declaration_digest(adapter)
    if flavour == "pypi":
        purpose = "PyPI resolution — community image and tests"
    else:
        purpose = "AIPCC channel resolution — RHOAI image and Hermeto prefetch"
    triples = ", ".join(uv_platform(platform) for platform in platforms)
    flags = [f"--python-platform {triples}"]
    if adapter.overrides:
        flags.append(f"--override {OVERRIDES}")
    if hashes:
        flags.append("--generate-hashes")
    if flavour != "pypi":
        flags.append("--no-build")
    lines = [
        "# GENERATED FILE — do not edit. Change requirements.txt, then run `make deps`.",
        "#",
        f"#   adapter      {adapter.name}",
        f"#   purpose      {purpose}",
        f"#   index        {index}",
        f"#   python       {adapter.python}",
    ]
    if adapter.overrides:
        lines.append(f"#   overrides    {OVERRIDES}")
    lines.extend([
        f"#   platforms    {', '.join(platforms)}",
        f"#   declaration  {DECLARATION} (pins sha256 {digest})",
        f"#   generator    uv pip compile {DECLARATION} --python-version {adapter.python} "
        + " ".join(flags),
        "#",
        "",
    ])
    return "\n".join(lines)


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
    rewrites another adapter's hand-maintained files. A name given explicitly is
    returned as-is; the commands refuse it when it never opted in, because its
    committed lock is not something this generator can reproduce.
    """
    if explicit:
        return [load(name) for name in explicit]
    names = sorted(entry.name for entry in ADAPTERS_DIR.iterdir() if (entry / MANIFEST).is_file())
    return [load(name) for name in names]


def wanted(adapter: Adapter) -> list[str]:
    files = []
    if adapter.channel and not adapter.blocked_by:
        files.append(CHANNEL_LOCK)
    files.append(PYPI_LOCK)
    return files


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #
def direct_spec(adapter: Adapter, name: str) -> str:
    """The declaration's specifier for one direct dependency, extras removed."""
    return EXTRAS_RE.sub("", adapter.direct.get(name, "")).strip()


def direct_drift(adapter: Adapter, pins: dict[str, Resolved]) -> list[tuple[str, str, str]]:
    """Direct pins whose committed version the declaration no longer allows.

    Verification resolves at the committed versions on purpose, so a new upstream
    release does not report a current lock as stale — but that also means uv keeps
    a version the declaration does not allow. Checking the committed direct pins
    against the declaration itself is what reports a hand-edited pin.
    """
    drift = []
    for name in adapter.direct:
        dist = pins.get(name)
        specifier = direct_spec(adapter, name)
        if dist is None or not specifier:
            continue
        try:
            allowed = satisfies(specifier, dist.version)
        except ValueError as error:
            raise SystemExit(f"deps: {adapter.name}: {name}: {error}") from None
        if not allowed:
            drift.append((name, specifier, dist.version))
    return drift


def image_repository(image: str) -> str:
    """An image reference without its tag and digest.

    ``quay.io/aipcc/base-images/cpu-torch2.13-el9.8:1.2.3@sha256:ab`` names the
    same image family as the bare path; the tag and the digest are the
    productised build's business. Only the last path segment can carry a tag, so
    a registry port survives the strip.
    """
    reference = image.strip().split("@", 1)[0].rstrip("/")
    head, _, tail = reference.rpartition("/")
    if ":" in tail:
        tail = tail.split(":", 1)[0]
    return f"{head}/{tail}" if head else tail


def manifest_problems(adapter: Adapter) -> list[str]:
    """The manifest's own claims, checked against what the adapter ships.

    ``base_image`` is the operator-facing identity of the AIPCC base; the
    Containerfile names the same image by hand, so the check is that the two
    still agree. The image family is the channel, so a manifest naming a base
    built on another channel is a configuration error too.

    Both checks compare the repository, because the manifest is where the tag and
    the ``tag@sha256:<digest>`` pin live (see ``aipcc.yaml``): a pinned value is
    the expected shape, not a mismatch.
    """
    problems = []
    if adapter.blocked_by and adapter.has_lock(CHANNEL_LOCK):
        problems.append(
            f"{MANIFEST} records blocked_by {adapter.blocked_by} but {CHANNEL_LOCK} is "
            "committed; remove the key or the lock"
        )
    image = adapter.base_image
    if not image:
        return problems
    repository = image_repository(image)
    if adapter.channel and not repository.endswith("/" + adapter.channel):
        problems.append(f"base_image {image} does not match channel {adapter.channel}")
    containerfile = adapter.path / "Containerfile"
    text = containerfile.read_text(encoding="utf-8") if containerfile.is_file() else ""
    if repository not in text:
        problems.append(f"base_image {image} is not named in the Containerfile")
    return problems


def override_problems(adapter: Adapter) -> list[str]:
    """An override that names a direct requirement is a configuration error.

    The declaration is where a direct pin belongs: an override of it hides the
    pin a reader of ``requirements.txt`` would expect to govern the resolution,
    and ``direct_drift`` compares committed pins against the declaration alone,
    so a lock generated from such an override would fail its own verification.
    Overriding a *transitive* pin — the documented use, where a dependency's own
    metadata forbids the raise — is fine.
    """
    if not adapter.overrides:
        return []
    return [
        f"{OVERRIDES} overrides {name}, which {DECLARATION} declares directly; "
        f"move the pin into {DECLARATION}"
        for name in parse_direct(adapter.overrides)
        if name in adapter.direct
    ]


def configuration_problems(adapter: Adapter) -> list[str]:
    """Why the generator must not touch this adapter, if it must not."""
    problems = []
    if not adapter.has_manifest:
        problems.append(
            f"no {MANIFEST}: the adapter is not converted, so its lock files are "
            f"hand-maintained (its {DECLARATION} is not the whole story)"
        )
    elif not adapter.channel:
        problems.append(f"{MANIFEST} has no channel")
    problems.extend(manifest_problems(adapter))
    problems.extend(override_problems(adapter))
    return problems


def missing_distributions(blocker: str) -> set[str]:
    """The distributions a channel blocker reports as unpublished."""
    if BLOCKED_MARKER not in blocker:
        return set()
    listed = blocker.split(BLOCKED_MARKER, 1)[1].splitlines()[0].split(")", 1)[0]
    return {normalise(re.sub(r"\[[^\]]*\]", "", part)) for part in listed.split(",") if part.strip()}


def blocked_distributions(adapter: Adapter) -> set[str]:
    """The distributions a recorded ``blocked_by`` names."""
    names = set()
    for part in re.split(r"[,\s]+", adapter.blocked_by or ""):
        name = re.split(r"[=<>!~]", part.strip(), maxsplit=1)[0]
        if name:
            names.add(normalise(name))
    return names


def channel_state(adapter: Adapter, workdir: Path) -> tuple[bool, str]:
    """Whether the channel still cannot serve the declaration, and the cause."""
    try:
        resolve(adapter, "channel", workdir)
    except Blocker as blocker:
        return True, str(blocker)
    return False, ""


def blocked_check(adapter: Adapter, workdir: Path) -> bool:
    """True when the recorded blocker still holds; prints the reason either way."""
    still_blocked, cause = channel_state(adapter, workdir)
    if not still_blocked:
        print(
            f"[CONFIG] {adapter.name}: {MANIFEST} records blocked_by {adapter.blocked_by}, "
            f"but the channel now resolves it; remove the key and write {CHANNEL_LOCK}",
            file=sys.stderr,
        )
        return False
    if not blocked_distributions(adapter) <= missing_distributions(cause):
        print(
            f"[gap]  {adapter.name}: the channel cannot resolve, and not for the recorded "
            f"{adapter.blocked_by}:\n  {cause}",
            file=sys.stderr,
        )
        return False
    print(f"[blocked] {adapter.name}: the channel does not publish {adapter.blocked_by}; "
          f"no {CHANNEL_LOCK} until it does")
    return True


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_lock(adapters: list[Adapter]) -> int:
    status = 0
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        for adapter in adapters:
            problems = configuration_problems(adapter)
            if problems:
                # An adapter named explicitly but never converted must not have its
                # hand-maintained lock replaced by a plain requirements.txt
                # resolution: that would silently drop its overrides and targets.
                for problem in problems:
                    print(f"[CONFIG] {adapter.name}: {problem}", file=sys.stderr)
                status = 2
                continue
            try:
                dists, index, platforms = resolve(adapter, "pypi", workdir)
            except Blocker as blocker:
                print(f"[gap]  {adapter.name}: pypi cannot resolve\n  {blocker}", file=sys.stderr)
                status = 2
                continue
            write_lock(adapter.path / PYPI_LOCK, render(adapter, "pypi", dists, index, platforms))
            print(f"[ok]  {adapter.name}: wrote {PYPI_LOCK} ({len(dists)} packages)")

            if CHANNEL_LOCK not in wanted(adapter):
                if not blocked_check(adapter, workdir):
                    status = 2
                continue
            try:
                dists, index, platforms = resolve(adapter, "channel", workdir)
            except Blocker as blocker:
                print(f"[gap]  {adapter.name}: channel cannot resolve\n  {blocker}", file=sys.stderr)
                status = 2
                continue
            write_lock(adapter.path / CHANNEL_LOCK, render(adapter, "channel", dists, index, platforms))
            print(f"[ok]  {adapter.name}: wrote {CHANNEL_LOCK} ({len(dists)} packages)")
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
            problems = manifest_problems(adapter) + override_problems(adapter)
            if problems:
                for problem in problems:
                    print(f"[CONFIG] {adapter.name}: {problem}", file=sys.stderr)
                stale += 1
                continue
            for flavour, filename in (("pypi", PYPI_LOCK), ("channel", CHANNEL_LOCK)):
                if filename not in wanted(adapter):
                    continue
                committed = adapter.path / filename
                if not committed.is_file():
                    print(f"[MISSING] {adapter.name}: {filename} is not committed"
                          f" (run `make deps ADAPTERS={adapter.name}`)")
                    stale += 1
                    continue
                drift = direct_drift(adapter, parse_pins(committed))
                if drift:
                    for name, specifier, version in drift:
                        print(f"[DRIFT] {adapter.name}: {filename} pins {name}=={version}, "
                              f"which {DECLARATION} does not allow ({specifier})", file=sys.stderr)
                    stale += 1
                    continue
                # A lock is stale when the declaration no longer resolves to it, not
                # when the index has published something newer since. Resolve at the
                # committed versions; moving them is `make deps`, which is explicit.
                seed = parse_pins(committed)
                try:
                    dists, index, platforms = resolve(adapter, flavour, workdir, seed=seed)
                except Blocker as blocker:
                    print(f"[GAP] {adapter.name}: {filename} cannot be resolved\n  {blocker}", file=sys.stderr)
                    stale += 1
                    continue
                expected = render(adapter, flavour, dists, index, platforms)
                if not lock_matches(committed, expected):
                    print(f"[STALE] {adapter.name}: {filename} differs from the generator output"
                          f" (run `make deps ADAPTERS={adapter.name}`)")
                    stale += 1
                else:
                    print(f"[ok]  {adapter.name}: {filename} is current ({len(dists)} packages)")
            if CHANNEL_LOCK not in wanted(adapter) and not blocked_check(adapter, workdir):
                stale += 1
    return 1 if stale else 0


def cmd_report(adapters: list[Adapter]) -> int:
    print("# Adapter dependency report\n")
    print("Generated by `make deps-report`. Not committed: it describes the current inputs.\n")
    blocked = 0
    for adapter in adapters:
        if not adapter.has_manifest:
            blocked += 1
            print(f"## {adapter.name}\n")
            print(f"**Not converted.** No `{MANIFEST}`, so its {DECLARATION} is not the whole")
            print(f"dependency set and there is no channel resolution to report.\n")
            continue
        if not adapter.channel:
            # lock and verify fail this adapter as [CONFIG]; saying nothing here made
            # the CI report look complete while an adapter was never resolved.
            blocked += 1
            print(f"## {adapter.name}\n")
            print(f"**Configuration error.** `{MANIFEST}` has no `channel`, so neither lock")
            print(f"can be checked.\n")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            try:
                pypi, pypi_index, _ = resolve(adapter, "pypi", workdir)
                channel, channel_index, channel_platforms = resolve(adapter, "channel", workdir)
            except Blocker as blocker:
                print(f"## {adapter.name}\n")
                cause = str(blocker)
                recorded = adapter.blocked_by and blocked_distributions(adapter) <= missing_distributions(cause)
                if recorded:
                    print(f"**Blocked (recorded).** `{MANIFEST}` records `blocked_by: {adapter.blocked_by}`,")
                    print("so there is no channel lock yet. The channel still cannot serve it:\n")
                else:
                    blocked += 1
                    print(f"**Blocked.** The channel cannot serve this declaration:\n")
                print(f"```\n{cause}\n```\n")
                if recorded:
                    print("Nothing to do until AIPCC publishes it; `make deps-verify` fails as soon as")
                    print("it does, so the note cannot outlive its cause.\n")
                else:
                    print("Either onboard the missing distribution into AIPCC, or move the declaration")
                    print("to a version the channel publishes.\n")
                continue

        print(f"## {adapter.name}\n")
        print(f"| | |")
        print(f"|---|---|")
        print(f"| declaration | `{DECLARATION}`, {len(adapter.direct)} direct pins |")
        if adapter.base_image:
            print(f"| base image | `{adapter.base_image}` |")
        print(f"| PyPI | {len(pypi)} packages from `{pypi_index}` |")
        print(f"| channel | {len(channel)} packages from `{channel_index}` |")
        print(f"| channel platforms | {', '.join(channel_platforms)} |")
        print("")

        direct_moves = [
            (name, direct_version(pypi, name), direct_version(channel, name))
            for name in adapter.direct
            if name in pypi and name in channel and pypi[name].version != channel[name].version
        ]
        print("**Direct pins** — one declaration resolved by each index; a moved range is listed here:\n")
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
