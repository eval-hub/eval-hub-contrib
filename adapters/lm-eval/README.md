# LM Evaluation Harness adapter

## Local checks

`make test-lm-eval` installs `requirements.lock` (the exact closure the community
image ships) plus the test dependencies, applies the reviewed task compatibility
fixes, then runs Ruff and the adapter tests.
For an existing virtual environment, run these in the adapter directory:

```sh
python scripts/apply_harness_fixes.py
python -m pytest tests/ -m "not local"
```

The Containerfile and registry CI job apply the same fixes to the Harness used
by the `lm_eval` CLI. They are scoped to the pinned version and exact source hashes;
a dependency change fails explicitly until the fixes are reviewed or removed.
Remove the compatibility patches when the consumed upstream release includes
the corresponding behavior. No runtime package files are rewritten.

## Image

```bash
cd adapters/lm-eval
podman build -f Containerfile -t quay.io/evalhub/community-lm-eval:latest .
```

From repo root: `podman build -f adapters/lm-eval/Containerfile -t quay.io/evalhub/community-lm-eval:latest adapters/lm-eval`

### Dependency locks

The image installs from a generated lock rather than resolving `requirements.txt`
at build time, so one Containerfile builds both tiers:

| Tier | `BASE_IMAGE` | `REQUIREMENTS` |
|------|--------------|----------------|
| community (PyPI) | `ubi9/python-312:latest` (default) | `requirements.lock` (default) |
| RHOAI (AIPCC channel) | `quay.io/aipcc/base-images/cpu-torch2.13-el9.8:<tag>@sha256:<digest>` | `requirements.aipcc.lock` |

Both locks resolve `lm_eval==0.4.12`: that is the newest harness the AIPCC channel
publishes, and the community image installs the same release so the two tiers
behave the same. A newer upstream release needs three things together — the pin,
the benchmark table (`python scripts/generate_benchmarks.py`) and the reviewed
task fixes in `scripts/apply_harness_fixes.py`, which refuses an unreviewed
version or source — and it can only reach the RHOAI image once AIPCC serves it.

After changing `requirements.txt`, run `make deps ADAPTERS=lm-eval` from the repo
root and commit both locks. `make deps-verify` fails if a lock no longer matches
the declaration or the generator's output, and `make deps-report` prints the
PyPI/channel difference (the channel is a curated rebuild, so its transitives can
sit lower than PyPI's). See [`docs/dependencies.md`](../../docs/dependencies.md)
for what the locks guarantee.

## Task compatibility fixes

- **tinyTruthfulQA (RHAI-51139, ODH Harness PRs #248/#249):** runs with other than
  exactly 100 completed anchor outcomes omit the standard IRT score. The adapter
  returns the executed sample count and `additional_info.aggregation` with
  `status: skipped`, `required_examples: 100`, and the reason. No zero score is
  substituted, and no scored EvalCard entry is emitted for an unscored run.
  Exactly 100 outcomes retain the original estimator. This does not establish
  that arbitrary reordered samples are valid anchors; the standard task and
  its predefined ordering must still be used. Other tiny tasks keep their
  aggregation behavior. Group means omit an unscored child's value, weight
  and stderr together; a group with no scored children remains unscored. The
  group mean covers the scored children only, while execution sample metadata
  still counts all completed samples. Full tiny-benchmark scoring still needs
  its existing optional `tinyBenchmarks` dependency; a partial execution check
  does not.
- **CAREQA (RHOAIENG-85393, ODH Harness PR #251):** importing the task for
  `careqa_open_perplexity` does not initialize generation metrics. Generated
  answers still load BLEU, ROUGE, BERTScore and BLEURT on first use and report
  the actual metric that failed to load. Their scoring definitions are unchanged.

These preserve fixes previously made in the ODH Harness adapter/task library
when using this standalone adapter. Job-level remote-code and unsafe-code
settings are outside this change.

## Unsupported SCROLLS Qasper benchmark

`scrolls_qasper` is not offered by this adapter. The pinned lm-eval 0.4.12 task
imports `transformers.data.metrics`, which is unavailable in Transformers
5.22.2. Requests using `scrolls_qasper` or `lm-eval/scrolls_qasper` fail before
model execution with this dependency-compatibility reason.
