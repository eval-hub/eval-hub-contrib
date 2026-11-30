# Adapter dependency locks

An adapter declares its Python dependencies **once**, in `requirements.txt`. Every
file that pins them more precisely is generated from that declaration and a named
index. This document is the convention; `scripts/deps.py` is the generator.

The reason is the AIPCC split. A community adapter installs from PyPI; the RHOAI
image of the same adapter installs from a curated AIPCC channel. Those are two
resolutions of one dependency set, and keeping the second one by hand is how the
two drift apart.

## The four files

| File | Written by | What it is |
|---|---|---|
| `requirements.txt` | a human | the declaration: direct pins and why they are there |
| `aipcc.yaml` | a human | the adapter's AIPCC identity: channel, Python, architectures, base image |
| `requirements.lock` | `make deps` | PyPI resolution — community image and tests |
| `requirements.aipcc.lock` | `make deps` | channel resolution, hashes across every architecture — RHOAI image and Hermeto prefetch |

An adapter is **converted** once it has `aipcc.yaml`; that file is the opt-in
marker, so converting one adapter never rewrites another's files.

## Commands

```bash
make deps                      # regenerate the locks of every converted adapter
make deps ADAPTERS=clear       # regenerate one adapter
make deps-verify               # fail if a committed lock is not what the generator writes
make deps-report               # print the PyPI/channel diff for the converted adapters
```

`make deps-verify` regenerates into a temporary directory and compares bytes. It
fails on a hand-edited lock (in either direction) and on a declaration changed
without regenerating. Editing a comment in `requirements.txt` does not invalidate
a lock: the banner records a hash of the *pins*, not of the file.

`make deps-report` writes nothing. It prints the direct-pin check and the list of
resolved transitives that differ between the two indexes — the diff a reviewer
reads instead of a thousand-line lockfile. CI attaches it to the run.

Both resolutions see only the index the banner names: the generator strips
inherited `UV_*`/`PIP_*` index settings and runs uv with `--no-config`, so neither a
developer's mirror nor a `uv.toml` on the way up from the working directory can
supply a pin the channel build would not find.

## What the locks guarantee

- **The direct declarations are shared; their resolved versions need not be.**
  Both locks are generated from one `requirements.txt`, but a range such as
  `pandas>=2.0.0` is resolved against each index independently, so the two locks
  can pin different versions of a direct dependency — `make deps-report` prints
  them in its direct-pin table. Only an exact `==` pin is identical in both by
  construction. The report is the review surface for a moved direct pin; there is
  no failing check for it, because a channel ceiling that stops short of the
  newest PyPI release is a legitimate outcome.
- **Resolved transitives may differ**, because the channel's ceiling is not
  PyPI's. That is expected, is reported, and needs no approval.
- **The channel lock carries hashes for every architecture in `aipcc.yaml`**, so
  one file feeds a multi-arch Hermeto prefetch. If two architectures resolve
  different versions of the same distribution, the generator fails rather than
  emitting a lock that cannot build. A distribution the channel publishes for
  only some of those architectures gets a `platform_machine` marker on its pin
  instead of applying to all of them, and `report` lists the same packages under
  *Platform coverage*.
- **The channel lock is resolved with `--no-build`**: AIPCC publishes wheels, so
  a resolution that would need an sdist is a finding, not a slow build.

## When the channel cannot serve a pin

Two outcomes, in the order to consider them:

1. **Onboard the distribution into AIPCC.** `make deps` prints the resolver cause
   and the distribution names. The request goes in
   `collections/onboarding/cpu-ubi9/requirements/<package>.txt` in the AIPCC
   repository, and the weekly promotion job moves it into the channel.
2. **Move the declaration to a version the channel publishes.** This changes what
   the community image ships too, so it is a deliberate decision: if the moved
   version changes behaviour, the adapter's own tests say so.

There is no third option that records the split and moves on. The channel lock is
one resolution of the shared declaration, generated with hashes and installed with
`--no-deps`, so a version the channel does not publish cannot appear in it: the
generator fails before writing anything, and a note in the repository cannot
change that. A distribution that is **entirely absent** from the channel is the
same blocker in a larger form — a single-index hermetic build cannot install what
the channel does not publish. `make deps-verify` reports either case as `[GAP]`
and exits non-zero.

## Building the two tiers

One `Containerfile` builds both, because the differences are two build arguments.
`adapters/clear/Containerfile` shows the shape:

```bash
# community image — PyPI
podman build -f adapters/clear/Containerfile -t quay.io/evalhub/community-ibm-clear:latest adapters/clear

# RHOAI image — AIPCC channel, no build toolchain, Hermeto prefetch from
# adapters/clear/requirements.aipcc.lock
# Set the complete reference first: unquoted, `<tag>` and `<digest>` are shell
# redirections, not placeholders.
AIPCC_BASE_IMAGE='quay.io/aipcc/base-images/cpu-torch2.13-el9.8:<tag>@sha256:<digest>'
podman build -f adapters/clear/Containerfile \
  --build-arg BASE_IMAGE="${AIPCC_BASE_IMAGE}" \
  --build-arg REQUIREMENTS=requirements.aipcc.lock \
  --build-arg INSTALL_BUILD_TOOLS=false \
  -t quay.io/rhoai/odh-eval-hub-ibm-clear-rhel9:latest adapters/clear
```

Both locks are copied into the build context and installed with `--no-deps`: the
lock is already the complete closure, so the resolver is not allowed to add
anything. Each lock carries its own `--index-url`; under a hermetic build
`--no-index` overrides it with the prefetched wheels.

`BASE_IMAGE` and `REQUIREMENTS` are a pair, not independent knobs. The channel's
wheels link against runtime libraries that only the AIPCC base image ships — with
CLEAR, `numpy`/`scipy` need `libopenblasp.so.0` — so installing
`requirements.aipcc.lock` on a plain UBI base succeeds and then fails on
`import pandas`.

What was run: the channel lock installs 192 packages with every hash checked in a
clean `ubi9/python-312` container, and through the `Containerfile` on a plain UBI
base it installs 192 of 192 and then fails `import pandas` on the missing AIPCC
runtime libraries. The build on the real AIPCC base image has **not** been run —
that image is not anonymously pullable — so its install and import check is
pending until the product pipeline runs it.

## Converting another adapter

1. Add `adapters/<name>/aipcc.yaml` with the channel, Python version, platforms
   and base image (`adapters/clear/aipcc.yaml` is the template).
2. Run `make deps ADAPTERS=<name>`. If the channel cannot serve the declaration,
   follow the two outcomes above before going further.
3. Switch the `Containerfile` to install from `$(REQUIREMENTS)` instead of
   `requirements.txt`, with `ARG BASE_IMAGE` / `ARG REQUIREMENTS` and the
   build-toolchain switch if the PyPI resolution needs one.
4. Run `make deps-verify` and the adapter's tests; build the community image once
   to confirm the lock installs.
5. Commit the three files together. CI (`verify-deps.yml`) keeps them honest from
   then on.

Converting an adapter does not change what it ships: the lock is the resolution
the declaration already produced at build time, made explicit and reviewable.

## Prior art

`llama-stack-provider-trustyai-garak` and `llama-stack-provider-ragas` already
keep one `pyproject.toml` plus one uv-compiled requirement set. They still compile
a second lock in the downstream repository, and those two have drifted — which is
why the lock here is generated once, from the upstream declaration, for both
tiers.
