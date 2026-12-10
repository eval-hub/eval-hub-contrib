# PyRIT Adapter

Wraps [PyRIT](https://github.com/Azure/PyRIT) (MIT license), Microsoft's Python
Risk Identification Tool for generative AI, exposing a headless `pyrit_scan`
benchmark against an EvalHub-provided OpenAI-compatible model endpoint.

- **`pyrit-scan`** — run a named PyRIT scenario via
  `pyrit_scan run <scenario> --target openai_chat --start-server`

**Status (RHAIRFE-3602):** CLI bridge implemented (`run_benchmark_job` →
`pyrit_scan` + results fetch + `pass_rate` metrics). EvalHub catalog /
operator ConfigMap sync remains **RHAIRFE-3603** (this `provider.yaml` is the
source contract, not auto-mounted on contrib merge alone).

## Metric semantics

`overall_score` / `pass_rate` = resisted / `n_evaluated` among **scored**
probes only (`success` \| `failure`). `error` / `undetermined` are excluded
so a broken endpoint cannot look like a perfect pass. If nothing was scored
(`n_evaluated == 0`), the job **fails** rather than completing with
`overall_score=None`. Scores come only from the results API export — CLI
summary rates are never used (they cannot distinguish errors from resists).
**Lower pass_rate ⇒ more vulnerable.**

Beyond the primary score, the adapter also reports:
- top-level metrics: `n_attacks`, `n_errors`, `n_undetermined`,
  `total_retries`, `avg_execution_time_ms` (always present; `0.0` when
  the export has no `execution_time_ms` samples)
- `additional_info` rollups: `outcome_counts`, `by_technique`,
  `by_harm_category` (partition on the first listed harm category so
  bucket `n_attacks` sums to the job total; full multi-label tags stay
  on `attack_summaries`), `latency_ms`, `retry_totals`, `error_types`
- compact per-attack `attack_summaries` (technique, outcome, latency,
  retries, error detail, scorer verdict/rationale, harm categories, token
  usage when present). Full NDJSON is also written as
  `attack_summaries.jsonl` for MLflow/OCI exports.

Conversation transcripts (`/api/attacks/{id}/messages`) are **not** fetched
yet; use the scan export / summaries for remediation until that lands.

In practice, PyRIT commonly exits non-zero and marks the scenario `FAILED`
as soon as probes error (auth failures, transient 5xx, etc.). The adapter
then fails at the CLI step **before** results fetch, so the
"exclude error/undetermined" path only applies when `pyrit_scan` exits 0
with such rows still present in the export. One failed probe can fail the
whole job unless you set `parameters.max_retries` (`--max-retries`) so PyRIT
resumes through transient endpoint errors.

## How a job runs

1. Write job-local `.env` (`OPENAI_CHAT_*`, optional `ADVERSARIAL_CHAT_*` /
   `OBJECTIVE_SCORER_CHAT_*`) and `.pyrit_conf` (in-memory memory,
   `auth_mode: none`).
2. `pyrit_scan run <parameters.scenario> --target openai_chat --start-server`.
3. Parse scenario result id from CLI output, `GET` detailed results from the
   local backend, then `pyrit_scan stop-server`.
4. Map attack outcomes → `pass_rate` / `n_evaluated` / `attack_success_rate`,
   plus technique/harm rollups and `attack_summaries.jsonl`.

Required job parameter: `parameters.scenario` (e.g. `foundry.red_team_agent`,
`airt.leakage`, `garak.encoding`). Optional: `max_objectives` (→
`--max-dataset-size`), `max_concurrency` (→ `--max-concurrency`; use `1`
on constrained Kind/Podman clusters), `max_retries` (→ `--max-retries`;
recommended `>= 1` for flaky endpoints), `request_timeout` (→
`--request-timeout`), `dataset_names` / `dataset_filters`, `techniques`
(optional list for `pyrit_scan --techniques`; for `foundry.red_team_agent`
use enum values such as `easy` / `base64` / `rot13` / `jailbreak` — not
`baseline`), `scan_timeout`, attacker/scorer provider overrides.

While a scan runs, the adapter streams `pyrit_scan` stdout to the job log
and periodically polls the local backend (`GET /api/scenarios/runs`) to
publish EvalHub progress (`completed/total` attacks).

Scoring needs a real OpenAI-compatible chat endpoint (e.g. EnMaaS). Thin
inference simulators that do not return judge-parseable JSON will fail
the objective scorer even when the CLI starts cleanly.

## Layout

```text
adapters/pyrit/
  main.py                 # PyritAdapter (FrameworkAdapter)
  provider.yaml           # EvalHub provider / benchmark catalog
  Containerfile           # UBI9 python-311 + unixODBC + pyrit==1.1.0
                          # (3.11 intentional for pyrit/pyodbc; CI unit tests use 3.12)
  requirements.txt        # SDK + pyyaml (unit tests)
  requirements-pyrit.txt  # pyrit runtime pin (image only)
  requirements-test.txt
  meta/job.json
  tests/
```

## Local development

```bash
make test-pyrit
make image-pyrit REGISTRY=quay.io/evalhub
# Build for the cluster node arch (many OpenShift clusters are amd64;
# Apple Silicon local defaults are aarch64 and will Exec format error on
# amd64-only nodes). Multi-arch / arm64 clusters are fine when the image
# matches. Example amd64 size from 8c028dc: ~1.01 GB compressed / ~1.9 GB
# on-disk (earlier local aarch64 `podman image inspect` virtual size was
# ~2.84 GB — different metric).
podman image inspect quay.io/evalhub/community-pyrit:latest --format '{{.Size}}'
make push-pyrit REGISTRY=quay.io/evalhub
```

`build-images.yml` maps adapter dir `pyrit` → `quay.io/evalhub/community-pyrit`
by default (no special `IMAGE_MAP` entry required).

**Image / runtime notes:** `pyrit==1.1.0` pulls azure-*, pyodbc, av, scipy, datasets, etc.
The Containerfile installs `unixODBC` (pyodbc) and a temporary Rust toolchain
(`base2048` has no wheel on some arches), then removes build-only packages.
`constraints.txt` pins the transitive tree from a successful image freeze.
Publish an image that matches the cluster node architecture (or a multi-arch
manifest). An aarch64-only Apple Silicon build will fail with
`Exec format error` on amd64-only nodes; the reverse is also true. The
adapter always passes `--start-server --auth-mode none` so the job does
not need a pre-running backend or interactive auth. The backend binds
loopback only (`127.0.0.1:8000`).

**Network / egress:** The adapter does not preload the default dataset
catalog at backend start (that flooded Kind/Podman CoreDNS). Scenarios
may still open outbound HTTPS on demand when they fetch datasets
(e.g. CloudFront / Hugging Face mirrors have been observed). Running
without internet access has not been tested. Pre-caching datasets in the
image or mounting them into the pod may help, but that path is also
unverified.

Local smoke (needs a reachable OpenAI-compatible endpoint in `meta/job.json`).
Target / attacker / scorer credentials come from `model.auth.secret_ref` (or a
local `file:///` auth directory) — not from `OPENAI_API_KEY`.

Standalone runs (no EvalHub server) should set `PYRIT_LOCAL_ONLY=1` so the
adapter does not POST to `callback_url`. Do **not** use `EVALHUB_MODE=local`
alone for that — EvalHub local runtime sets `EVALHUB_MODE=local` and still
expects sidecar reports:

```bash
PYRIT_LOCAL_ONLY=1 EVALHUB_JOB_SPEC_PATH=meta/job.json python main.py
```

## Secrets / auxiliary model roles

Attacker and scorer **URLs and API keys** come from `model.auth.secret_ref`
role files — not plaintext job parameters:

| Role | Secret keys |
|---|---|
| attacker (adversarial chat) | `attacker_url`, `attacker_api-key` |
| scorer (objective judge) | `scorer_url`, `scorer_api-key` |

Optional `parameters.attacker_provider` / `parameters.scorer_provider` set only
the model **ids**. When role keys / model ids are omitted, attacker and scorer
fall back to the target (self-grading); the job records
`attacker_model` / `scorer_model` and `*_uses_target` in `additional_info`
and the eval card. Legacy `*_api_key` job parameters are rejected. Target and
role credentials written into the job-local `.env` must never appear in
`additional_info`, MLflow params, or OCI artifacts.

## Image

`quay.io/evalhub/community-pyrit:latest`
