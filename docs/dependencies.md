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
| `requirements-overrides.txt` | a human | optional: pins a normal resolve cannot express (see below) |
| `aipcc.yaml` | a human | the adapter's AIPCC identity: channel, Python, architectures, base image |
| `requirements.lock` | `make deps` | PyPI resolution — community image and tests |
| `requirements.aipcc.lock` | `make deps` | channel resolution, hashes across every architecture — RHOAI image and Hermeto prefetch |

An adapter is **converted** once it has `aipcc.yaml`; that file is the opt-in
marker, so converting one adapter never rewrites another's files. Naming an
adapter that was never converted on the command line is refused rather than
generated: its hand-maintained lock is not something this generator can
reproduce.

### `requirements-overrides.txt`

A pin a dependency's own metadata forbids — lighteval 0.13.0 declares
`nltk==3.9.1`, whose resolution has 42 advisories, and no declaration can raise
it without a conflict — goes in `requirements-overrides.txt` instead. The
generator passes the file to uv as `--override` for **both** flavours, so the
raise applies to the channel lock exactly as it does to the PyPI one; the
lock's banner names it, and its pins are folded into the declaration digest, so
editing it invalidates a lock the way editing `requirements.txt` does. The file
is opt-in like the manifest: an adapter without it resolves as before.

The override must not name a dependency the declaration pins directly — such a
pin belongs in `requirements.txt`, where a reader expects to find it and where
the drift check looks for it; the generator rejects the configuration in both
`lock` and `verify` instead of writing a lock its own verification reports.

An adapter whose pin the channel does not publish yet is converted **as far as the
channel allows**: `aipcc.yaml` carries `blocked_by: <name>==<version>`, the PyPI
lock is written and verified, and no channel lock exists. Verification resolves
the channel on every run and fails as soon as it starts serving the pin, so the
recorded blocker cannot outlive its cause. The report prints it as *Blocked
(recorded)* instead of an unexplained omission. The community image still builds:
the `Containerfile` copies the lock files that exist, so only the RHOAI tier waits
for the channel lock.

## Commands

```bash
make deps                      # regenerate the locks of every converted adapter
make deps ADAPTERS=clear       # regenerate one adapter
make deps-verify               # fail if a committed lock is not what the generator writes
make deps-report               # print the PyPI/channel diff for the converted adapters
```

The `update-deps-locks` workflow runs `make deps` for every converted adapter
weekly (and on maintainer dispatch) and opens a pull request with whatever
moved, carrying the `make deps-report` diff in its body. A failure fails the
run rather than producing a partial PR. It proposes; it never merges: moving a
version stays an explicit, reviewed decision.

The proposal PR is opened with the workflow's token, which GitHub's recursion
guard keeps from triggering pull_request workflows, so the run dispatches
`verify-deps.yml` and each changed adapter's test workflow against the branch
itself (`workflow_dispatch` is exempt from the guard) and links those runs in
the PR body. That is how a lock refresh gets the same gates any other PR gets;
if the repository ever provides a GitHub App or PAT token for it, the dispatch
step can be dropped in favour of the PR triggering the gates directly.

`make deps-verify` regenerates into a temporary directory and compares bytes. It
fails on a declaration changed without regenerating, on a lock whose bytes differ
from the generator output (including line endings), and on a committed **direct**
pin that is not a version the declaration allows — so a hand-edited direct pin is
reported even though the resolution itself would keep it. Editing a comment in
`requirements.txt` does not invalidate a lock: the banner records a hash of the
*pins*, not of the file.

What verification does **not** do is ask what the index publishes today: it
resolves at the committed versions, so the day a range like `pandas>=2.0.0` has a
new upstream release the lock is still current. Moving a version is `make deps`,
which is an explicit decision to take the newest resolution. A hand-edited
*transitive* pin that is still resolvable is therefore not reported as stale — the
direct-pin check is what covers hand edits, and `make deps` is what brings
transitives up to date.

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
- **The community lock is an x86_64 resolution.** The PyPI tier resolves one
  platform, so a community image built for another architecture installs a set
  that was never resolved for it; pip cannot repair that because the lock is
  installed with `--no-deps`. The channel lock does not have this limitation — it
  is resolved for every architecture in `aipcc.yaml`. Resolving the community
  lock per architecture is a known gap: the two indexes do not always agree
  (`agent-lifecycle-toolkit` and `aiofiles` resolve differently on ppc64le), so
  turning it on needs a per-platform lock rather than the current single file.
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

There is no third way to *resolve* the pin. The channel lock is one resolution of
the shared declaration, generated with hashes and installed with `--no-deps`, so a
version the channel does not publish cannot appear in it: `make deps` writes no
channel lock, and a note in the repository cannot change that. A distribution that
is **entirely absent** from the channel is the same blocker in a larger form — a
single-index hermetic build cannot install what the channel does not publish.
Without a recorded blocker, `make deps-verify` reports either case as `[GAP]` and
exits non-zero.

What can be recorded is the blocker, not the split: `aipcc.yaml` with
`blocked_by: <name>==<version>` (see above) makes the adapter converted as far as
the channel allows. `make deps` then writes the PyPI lock only and prints
`[blocked]`, and `make deps-verify` exits zero for as long as that pin is the one
the channel cannot serve. It fails the moment the channel starts serving it, so
the note cannot outlive its cause.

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

The `Containerfile` installs with `--no-deps`, and adds `--require-hashes` when
the selected lock carries hashes (the channel lock does; the community lock does
not). That keeps a non-hermetic RHOAI build verifying the wheels it installs
instead of trusting the index, while the community tier keeps installing from an
unhashed PyPI resolution.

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
   and base image (`adapters/clear/aipcc.yaml` is the template). An adapter whose
   pins a normal resolve cannot express also carries
   `adapters/<name>/requirements-overrides.txt` (see the section above).
2. Switch the `Containerfile` to install from `$(REQUIREMENTS)` instead of
   `requirements.txt`, with `ARG BASE_IMAGE` / `ARG REQUIREMENTS` and the
   build-toolchain switch if the PyPI resolution needs one. Name the AIPCC base
   image in the file: the generator requires the manifest's `base_image` to be
   named here, so this comes before step 3. Both sides are compared by repository,
   so `base_image` may carry the tag and the `tag@sha256:<digest>` pin the
   productised build uses.
3. Run `make deps ADAPTERS=<name>`. If the channel cannot serve the declaration,
   either follow the two outcomes above, or record the pin as `blocked_by` and
   convert the PyPI tier only; the channel lock and the RHOAI image follow when the
   channel catches up. Recording the state is better than a half-written pair of
   locks: `lock` and `verify` then agree that the adapter is converted but the
   channel is behind, and `verify` fails as soon as it is not.
4. Run `make deps-verify` and the adapter's tests; build the community image once
   to confirm the lock installs.
5. Commit the four files together. CI (`verify-deps.yml`) keeps them honest from
   then on.

Converting an adapter does not change what it ships: the lock is the resolution
the declaration already produced at build time, made explicit and reviewable.

## Prior art

`llama-stack-provider-trustyai-garak` and `llama-stack-provider-ragas` already
keep one `pyproject.toml` plus one uv-compiled requirement set. They still compile
a second lock in the downstream repository, and those two have drifted — which is
why the lock here is generated once, from the upstream declaration, for both
tiers.
