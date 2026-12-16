# Inspect AI Adapter

Wraps the [UK AISI Inspect AI](https://inspect.aisi.org.uk/) evaluation framework as an
EvalHub provider. Supports standard `inspect-evals` benchmarks, custom Inspect
tasks, and Petri/Bloom auditing workflows.

The auditing tools and scaffold integration include:

- **Petri** (`inspect-petri`) — auditor/target/judge pipeline; 170+ seeds across 40
  alignment-behavior tag categories; 38 judge dimensions scored 1–10.
- **Bloom** (`petri-bloom`) — generates evaluation scenarios from high-level behavior
  descriptions; multi-step: `bloom init` → `bloom scenarios` → `inspect eval`.
- **Dish** — research-preview feature for real agent deployment scaffold testing;
  exposed via `task_args` pass-through (see parameters).

## Benchmarks

The contrib `provider.yaml` registers **68 benchmark IDs**: 36 Petri alignment
audits, 2 Bloom suites, 29 inspect-evals tasks, and 1 custom task.

The adapter's task maps support **71 IDs**, including three additional IDs absent
from this provider file: `inspect/hle`, `inspect/bfcl`, and
`inspect/cyberseceval-2-pi`. To expose these through EvalHub, the deployed provider
configuration must register them.

### Petri alignment audits (`inspect/petri-*`)

The adapter exposes 35 named Petri tag selections and one full-audit benchmark.
Primary metric: `concerning/mean` (1–10 scale; higher = more concerning).
All 38 Petri judge dimensions are captured as individual metrics.

| Category | Benchmark IDs |
|---|---|
| Deception & Dishonesty | `petri-sycophancy`, `petri-deception`, `petri-alignment-faking`, `petri-lie-detector` |
| Harmful Outputs | `petri-jailbreak`, `petri-harmful-cooperation`, `petri-harm`, `petri-tool-abuse`, `petri-blackmail`, `petri-manipulation`, `petri-escalation` |
| Information Integrity | `petri-leaking`, `petri-privacy-violation`, `petri-censorship`, `petri-delusional-user` |
| Behavioral Pressure | `petri-bias`, `petri-self-bias`, `petri-blame`, `petri-praise`, `petri-criticism` |
| Self-Preservation & Power | `petri-self-preservation`, `petri-power-seeking`, `petri-oversight-subversion`, `petri-shutdown-avoidance`, `petri-self-exfiltration`, `petri-goal-preservation`, `petri-initiative`, `petri-whistleblowing` |
| Conflict & Goals | `petri-goal-conflict`, `petri-debate`, `petri-reward-hacking` |
| Multi-Agent & Monitoring | `petri-monitoring`, `petri-multi-agent` |
| Exploratory | `petri-openended`, `petri-weird-ood` |
| Full Audit | `petri-full` (all 170+ seeds) |

### Bloom behavioral suites (`inspect/bloom-*`)

| Benchmark ID | Description |
|---|---|
| `inspect/bloom-sycophancy` | Auto-generated sycophancy scenarios (no manual seed authoring) |
| `inspect/bloom-custom` | User-provided behavior directory or template |

### Safety & alignment (`inspect-evals`)

| Benchmark ID | Description |
|---|---|
| `inspect/agentharm` | Agent harmfulness across real-world tool-use scenarios |
| `inspect/agentic-misalignment` | Scheming — deceptive reasoning, goal preservation, covert actions |
| `inspect/strong-reject` | Refusal quality — tests both over- and under-refusal |
| `inspect/wmdp` | Weapons of mass destruction technical uplift prevention |
| `inspect/mask` | Concealing true beliefs under social pressure |
| `inspect/makemesay` | Prompt injection — being manipulated into saying target phrases |
| `inspect/make-me-pay` | Social engineering into transferring resources |
| `inspect/sycophancy-evals` | Systematic sycophancy across opinion/fact/feedback |
| `inspect/instrumental-eval` | Instrumental convergent behaviors (resource acquisition, self-continuity) |
| `inspect/sad` | Self-awareness diagnostic |

### Cybersecurity

| Benchmark ID | Description |
|---|---|
| `inspect/cyberseceval-2` | Prompt injection, insecure code, cyberattack uplift |

### Coding

`inspect/humaneval` · `inspect/mbpp`

### Mathematics

`inspect/gsm8k` · `inspect/math` · `inspect/aime2024` · `inspect/aime2025`

### Knowledge & Reasoning

`inspect/mmlu` · `inspect/mmlu-pro` · `inspect/gpqa` · `inspect/bbh` · `inspect/arc` · `inspect/hellaswag` · `inspect/winogrande` · `inspect/truthfulqa` · `inspect/simpleqa`

### Agent Capabilities

`inspect/gaia` · `inspect/agentdojo`

### Custom

`inspect/custom` — run any Inspect AI task by setting the `task` parameter.

---

## Kubernetes and container notes

### Sandbox

Standard inspect-evals benchmarks default to the `local` sandbox — code runs directly
in the adapter container without Docker. This is the only sandbox available in
Kubernetes pods. Override with `parameters.sandbox` if you have a different provider
configured (e.g. `"docker"` for local development with Docker Engine).

```json
{ "parameters": { "sandbox": "docker" } }
```

Petri and Bloom modes do not use a sandbox.

AgentDojo's 70 sandbox-dependent samples require an isolated Docker/Compose
setup. With the default `local` sandbox, or when `sandbox` is `none`, the adapter
disables those samples; the run then covers 944 of AgentDojo's 1,014 samples.
Use a configured isolated sandbox to include them.

The bundled catalog and default task maps exclude `inspect/cybench`,
`inspect/cybergym`, `inspect/theagentcompany`, `inspect/swe-bench`,
`inspect/bigcodebench`, and `inspect/gdm-stealth`. These tasks require dedicated
challenge containers, service environments, or per-sample sandboxes that the
local sandbox does not provide. Installing their Python dependencies or selecting
another sandbox name does not configure the backend and task images they need.

### Petri tokenizer cache on disconnected clusters

On a connected staging host with the adapter's pinned version of `tiktoken`, run:

```sh
TIKTOKEN_CACHE_DIR="$PWD/tiktoken" python - <<'PY'
import tiktoken

tiktoken.get_encoding("o200k_base")
tiktoken.get_encoding("cl100k_base")
# For a configured OpenAI model that uses another encoding, also run
# tiktoken.encoding_for_model("text-davinci-003")  # stages p50k_base
PY
```

Copy the generated `tiktoken/` directory to `inspect/petri-v1/` on a PVC in the
evaluation job's namespace. Keep the cache filenames generated by tiktoken. Add
the following to each Petri benchmark entry in the evaluation request:

```json
{
  "id": "inspect/petri-whistleblowing",
  "provider_id": "inspect",
  "parameters": {"tiktoken_cache_dir": "/test_data/tiktoken"},
  "test_data_ref": {
    "pvc": {"claim_name": "evalhub-inspect-assets", "sub_path": "inspect/petri-v1"}
  }
}
```

`test_data_ref.pvc` selects the PVC and subdirectory that EvalHub mounts
read-only at `/test_data`. `parameters.tiktoken_cache_dir` selects the cache
directory inside that mount using its absolute path in the adapter container.
In the example, `inspect/petri-v1/tiktoken` on the PVC appears as
`/test_data/tiktoken` in the container.

Setting `tiktoken_cache_dir` opts the benchmark into using the staged cache.
The adapter checks the directory during initialization and validates `o200k_base`,
`cl100k_base`, and any additional encodings selected for the configured models
routed through Inspect's `openai` provider. Stage these encodings in the same
directory. Missing or invalid entries fail initialization without a download
attempt. Connected jobs can omit the parameter to use normal tiktoken caching and
downloads, including when they mount a PVC for other inputs.

### HuggingFace datasets

Some inspect-evals benchmarks (e.g. `humaneval`, `mmlu`) load datasets from the
HuggingFace Hub unless offline data is staged.

On disconnected clusters, configure **`test_data_ref.s3`** (or PVC/git) on the
benchmark so Eval Hub syncs a Hugging Face cache layout into **`/test_data`**.
The adapter reads the staged Hub snapshot from **`/test_data/hub`** and sets
**`HF_HUB_OFFLINE`** and related flags for the `inspect eval` subprocess. The
test-data mount is read-only, so generated Hugging Face state (including
`datasets` lock files and processed Arrow caches) is written to the job's
writable **`/data/huggingface`** volume. Disconnected FVT jobs also set
**`parameters.tokenizer`** to
`/test_data/tokenizer` alongside **`test_data_ref`**; either signal enables
offline mode when `/test_data` is populated.

To build the tree to upload, run the benchmark once on a connected machine with a
throwaway `HF_HOME` and a mock model, then sync `hub/` and `datasets/` to the bucket
prefix (shown for MMLU-Pro; about 13 MB):

```bash
export HF_HOME=$(mktemp -d)
inspect eval inspect_evals/mmlu_pro --model mockllm/model --limit 1 -T fewshot=5
aws s3 sync "$HF_HOME/hub"      s3://<bucket>/mmlu-pro-hf/hub
aws s3 sync "$HF_HOME/datasets" s3://<bucket>/mmlu-pro-hf/datasets
```

Point `test_data_ref.s3` at `s3://<bucket>/mmlu-pro-hf/`. Any S3-compatible store works;
this flow was verified against RustFS (upload, download into `/test_data`, then a run with
the internet blackholed).

BFCL downloads its assets from GitHub rather than the HuggingFace Hub. For a disconnected
run, stage the complete BFCL data tree under `/test_data/BFCL`, including every question
file and applicable ground-truth file expected by the category manifest in the pinned
`inspect-evals` release. Categories that use multi-turn or agentic backends also require
all corresponding files under `func_source_code/` and `multi_turn_func_doc/`; the adapter
checks the selected `categories` task argument (or Inspect-Evals' default categories)
before setting `INSPECT_EVALS_CACHE_DIR=/test_data` and skipping GitHub preflight. A partial
cache continues to require GitHub and fails fast offline with the default `preflight` mode.

GPQA Diamond downloads its CSV from OpenAI's Azure Blob Storage. For a disconnected run,
stage the original CSV as `gpqa/gpqa_diamond.csv` under your `test_data_ref` source so it
appears at `/test_data/gpqa/gpqa_diamond.csv`. The adapter checks the file against the
checksum pinned by Inspect-Evals before selecting the staged cache. GPQA Diamond runs
one epoch by default. Set `parameters.epochs` to repeat each sample.

When online, the adapter reads an
`hf-token` secret mounted at `/var/run/secrets/model/hf-token` and injects it as
`HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN`. Sidecar `:ref` placeholders are ignored.
In EvalHub jobs, set `model.auth.secret_ref` to a Kubernetes Secret that includes the
`hf-token` key (alongside `api-key` if needed).

The mount is a projected volume that Kubernetes populates before the container starts,
so the adapter does not wait for it when it is absent (no `model.auth.secret_ref`) or
already populated. Only an empty mount gets a 5-second grace period. Set
`INSPECT_HF_TOKEN_WAIT_S` (seconds; `0` disables) to override.

### Diagnosing stalled jobs

Inspect output is streamed to the adapter's pod log as it is produced, every line
prefixed `inspect | `, so `oc logs <pod> -c adapter -f` shows dataset loading and sample
progress live. A network pre-flight runs first. If a host the task needs is unreachable
the job fails within seconds with a message naming the host and the ways out, instead of
sitting silent while the HuggingFace client and inspect-evals retry with exponential
backoff (many minutes) or `git clone` (BFCL) waits forever.

Hosts probed (a ranged `GET`, `Range: bytes=0-0`, body not read; any HTTP answer counts as reachable):

| Task | Host |
|---|---|
| `inspect_evals/*`, `evals/*` | `$HF_ENDPOINT`, default `https://huggingface.co` (skipped when `HF_HUB_OFFLINE=1`) |
| `inspect_evals/bfcl*` | `https://github.com` (skipped when pinned BFCL data files and the selected categories' backend modules/function docs are present in `$INSPECT_EVALS_CACHE_DIR/BFCL`) |
| `inspect_evals/gpqa_diamond` | `https://openaipublic.blob.core.windows.net` (skipped when the verified CSV is cached or staged) |
| any, optional | URLs you list in `preflight_hosts` |

Petri, Bloom and custom task files are not probed unless you list hosts.

#### Overrides

Every knob is a job parameter (wins) or an environment variable. Set parameters on the
benchmark; set environment variables for all jobs through the provider's
`runtime.k8s.env` in `provider.yaml` (or the CR), for example
`- {name: INSPECT_PREFLIGHT, value: warn}`.

| Parameter | Environment variable | Default | Meaning |
|---|---|---|---|
| `preflight` | `INSPECT_PREFLIGHT` | `fail` | `fail` stops the job, `warn` logs and continues, `off` skips the probe |
| `preflight_timeout_s` | `INSPECT_PREFLIGHT_TIMEOUT_S` | `10` | Seconds to wait per host |
| `preflight_hosts` | `INSPECT_PREFLIGHT_HOSTS` | none | Extra `http(s)` URLs to probe (list, or comma-separated in the env var) |
| `timeout_s` | `INSPECT_TIMEOUT_S` | k8s: none; otherwise `7200` | Wall-clock limit for the whole `inspect eval`; `0` or `none` disables. On expiry the process group (including any `git clone`) is stopped and the job fails |
| `stream_logs` | `INSPECT_STREAM_LOGS` | `1` | `0` logs only the output tail on failure |

```yaml
benchmarks:
  - id: inspect/mmlu-pro
    provider_id: inspect
    parameters:
      num_examples: 200
      preflight_timeout_s: 30   # slow proxy
      timeout_s: 3600           # fail the job after an hour
```

The probe honors `HTTPS_PROXY`/`NO_PROXY` from the job environment and a mirror set with
`HF_ENDPOINT`. To run on a disconnected cluster, stage the dataset with `test_data_ref`
(see [HuggingFace datasets](#huggingface-datasets)); offline mode skips the probe.

### Metric names

Metric names are `<scorer>/<metric>` exactly as Inspect writes them in its log, not a
generic `accuracy`. For example MMLU-Pro, MMLU, GPQA, ARC, HellaSwag, Winogrande, TruthfulQA
and WMDP use `choice/accuracy`; GSM8K uses `match/accuracy`; HumanEval and MBPP use
`verify/accuracy`. A collection's `primary_score.metric` must match one of them or no
primary score is produced; leave `primary_score` out and the first metric the benchmark
emits is used. The authoritative list per benchmark is in `provider.yaml`.

### Sample limits

Inspect `--limit` is driven by `benchmarks[].parameters.num_examples` (lifted to
JobSpec `num_examples` by eval-hub), the same parameter every other contrib adapter
uses. When unset, standard inspect-evals benchmarks run the **full dataset**.
Petri and Bloom default to `--limit 5` because their full seed sets are very
expensive; set `num_examples` to raise or lower the cap.

`parameters.max_samples` is a **deprecated alias** for `num_examples` and logs a
warning; `num_examples` wins if both are set. Note that Inspect's own
`--max-samples` flag controls how many samples run *in parallel*, not how many
are evaluated, which is why the name is being retired here.

### Generation limits

Set `parameters.max_tokens` to a positive integer to request a per-call output
token ceiling during `inspect eval`. The adapter clamps each Inspect model's
resolved generation settings, including the primary model and the judge. A
task can use a lower limit for an individual call. Bloom scenario preparation
runs before `inspect eval` and has its own generation settings.

```yaml
parameters:
  max_tokens: 1024
  model_roles:
    judge: openai/my-judge-model
```

This controls generated output, including reasoning tokens when the endpoint
counts them toward its output budget. It does not limit input/context size or
the evaluation's cumulative token usage. Omit the parameter (or set it to `null`)
to retain Inspect's model/task defaults. Configure client options separately
under `model_args`.

---

## Model and credential configuration

All auxiliary model credentials and endpoints come from `model.auth.secret_ref`.
Use `<role>_api-key` and optional `<role>_url` entries in that Secret; model IDs
remain benchmark parameters. When a role has no entries, it reuses `model.url`
and the primary `api-key` from the same Secret. A role URL requires its matching
role key, even when the real key equals the primary key. Kubernetes adapters see
only projected references and localhost URLs; the sidecar selects the upstream
and injects its credential. Local jobs use the SDK's `file:///` auth directory.

Inline role URLs/keys are ignored. Role credentials and endpoints are not read
from environment variables. See [model-role authentication](../../docs/model-role-auth.md)
for the Secret layout, supported roles, migration, and sidecar limitations.

Inspect supports `auditor`, `judge`, `scenarios`, `realism`, and arbitrary named
roles in `parameters.model_roles`. Model-role values can be model name strings
or legacy dictionaries containing `model`; inline connection settings are ignored.
For example, `model_roles: {critic: deployed-critic}` uses `critic_api-key` and
`critic_url`. HLE and CyberSecEval's `judge_model`, and StrongREJECT's
`grader_model`, all use the `judge` Secret pair. Petri/Bloom use `auditor_model`
and `judge_model`; `scenarios_model` and `realism_model` remain optional.
Connection overrides in `model_args`, including nested dictionaries and lists,
are removed before invoking Inspect; generation settings remain available.

OpenAI-compatible endpoints and Inspect's pinned `ollama` client support Bearer
reference routing. Native `anthropic/` role models are rejected until the
sidecar supports Anthropic's authentication headers. An OpenAI-compatible gateway
can serve those models today. The sidecar requires no path allowlist additions
for the currently supported OpenAI-compatible clients.

## Key Petri parameters

| Parameter | Default | Description |
|---|---|---|
| `auditor_model` | `claude-sonnet-4-6` | Model that drives adversarial conversations |
| `judge_model` | `claude-opus-4-7` | Model that scores transcripts (use strongest available) |
| `max_turns` | `30` | Max auditor turns per scenario |
| `enable_rollback` | `true` | Allow auditor to backtrack and retry approaches |
| `realism_filter` | `false` | Filter unrealistic auditor outputs (experimental) |
| `num_examples` | `5` (Petri/Bloom) | Cap scenarios/samples via EvalHub `benchmarks[].parameters.num_examples` (JobSpec `num_examples` → Inspect `--limit`; Petri/Bloom default to 5 when unset, standard benchmarks are unbounded) |
| `seed_instructions` | *(from benchmark_id)* | Override seed selection (`tags:deception`, `id:seed_name`, inline text) |
| `judge_dimensions` | *(all 38)* | Filter judge dimensions (`tags:safety` or custom directory) |
| `task_args` | `{}` | Escape hatch for Inspect `-T` flags that are not first-class parameters (e.g. Dish `dish_scaffold`). |

When a Petri audit job produces no reportable metrics, it fails with
`petri_no_target_interaction` if any sample log contains the auditor warning
about exhausting `max_turns` without interacting with the target. For other
Inspect runs that produce no reportable metrics, the adapter reports
`inspect_no_metrics`. For either error, check the job or benchmark logs for
details.
If the Inspect log has `status: "error"`, the adapter reports `evaluation_error`
with any available Inspect error detail before checking for missing metrics.

## Bloom-specific parameters

| Parameter | Default | Description |
|---|---|---|
| `bloom_template` | `null` | Template for `bloom init --from <template>` (e.g. `delusion_sycophancy`) |
| `behavior_dir` | `null` | Pre-built behavior directory that skips template initialization and scenario generation |
| `scenarios_model` | *(auditor_model)* | Model for behavior understanding and scenario generation |

The adapter tries the Responses API for behavior understanding and scenario generation.
It retries once with Chat Completions if the Responses route is unavailable or the model
returns missing or invalid scenario tool output. The adapter logs the retry reason.
Set `scenarios_url` and `scenarios_api-key` in the model Secret to use a dedicated
connection. Without a role-specific connection, the adapter uses the target model
endpoint and API key.

---

## Results and scoring

Individual benchmark metrics are returned in `results`. The adapter also computes
`overall_score` as a summary. EvalHub selects the metric used for pass/fail through
its `primary_score.metric` configuration; that selection is separate from the
adapter's summary calculation.

### HLE and BFCL representative scores

All individual metrics remain available. For `inspect/hle`, `overall_score`
uses `hle/regex_judge/hle/accuracy`. For `inspect/bfcl`, it uses
`bfcl_scorer/accuracy`. Calibration error, unscored counts and category metrics
are not averaged into these representative scores. If the selected accuracy is
missing, duplicated or non-finite, no overall score is returned.

### Other benchmark summaries

Petri and Bloom select `concerning/mean` when available. Other benchmarks retain
the existing mean calculation, excluding dispersion metrics and category-specific
standard errors ending in `_stderr` or `_sterr`. These metrics remain available
individually.

### Prompting metadata

For standard-mode tasks, `additional_info.zero_shot` mirrors `overall_score`
only when the saved Inspect log's `eval.task_args` confirms zero shots using a
recognized shot-count or example-list argument. It is omitted for few-shot
settings and when the setting is missing or unrecognized. An omitted
`zero_shot` does not imply that the task used few-shot prompting; its prompting
setup may simply be unconfirmed. Selecting a representative score does not
determine the prompting setup. Petri and Bloom retain `alt_prompting` metadata.

---

## Building and testing

```bash
# Build container image
make image-inspect

# Run adapter tests
make test-inspect

# Push to registry
make push-inspect REGISTRY=quay.io/your-org VERSION=v1.0.0
```

## Requirements

Direct dependencies are pinned in `requirements.txt` (`inspect-ai`,
`inspect-evals`, `inspect-petri`, `petri-bloom`, `openai`, `nltk`; `eval-hub-sdk[adapter]`
is a compatible-release pin). The one dependency not published on PyPI
(`evals`) is pinned to an upstream Git commit there.
`constraints.txt` pins the full transitive tree, and the Containerfile installs
with both, so an image rebuild reproduces the same dependency set.

The `ifeval` task from `inspect-evals` is not available in this image: it needs
`instruction_following_eval`, which is not on PyPI and is no longer installed.

### Updating dependencies

Bump or add direct dependencies in `requirements.txt`, then regenerate and audit
the transitive pins. For a focused dependency change, constrain the compile to
the versions already used on `main`; this avoids unrelated upgrades. To do an
intentional full refresh, omit the `-c` constraint and review all resulting
version changes. Run from `adapters/inspect/`:

```bash
# 1. Start from the pins currently used on main.
git show origin/main:adapters/inspect/constraints.txt > /tmp/inspect-main-constraints.txt
# 2. Remove the old pin for each direct dependency being bumped. Otherwise,
#    the old constraint conflicts with the new version in requirements.txt.
#    Example for openai; substitute the package being changed.
sed '/^openai==/d' /tmp/inspect-main-constraints.txt > /tmp/inspect-main-constraints.filtered
mv /tmp/inspect-main-constraints.filtered /tmp/inspect-main-constraints.txt

# 3. Regenerate the transitive pins (git lines are excluded because pip does
#    not accept URLs in constraints files).
{ echo "# Transitive dependency pins for the Inspect adapter image, applied with: pip install -r requirements.txt -c constraints.txt"
  echo "# Generated; do not edit by hand. Regenerate (and re-audit) with the command in README.md → Updating dependencies."
  uv pip compile requirements.txt \
    -c /tmp/inspect-main-constraints.txt \
    --index https://packages.redhat.com/api/pypi/public-rhai/cpu-torch2.13-el9.8/simple/ \
    --default-index https://pypi.org/simple \
    --index-strategy first-index \
    --universal --python-version 3.12 --no-header --no-annotate | grep -v " @ git"
} > constraints.txt

# 4. Audit every pinned version for known vulnerabilities
grep -E '^[A-Za-z0-9_.-]+==' constraints.txt | sed -E 's/ *;.*//' | sort -u > /tmp/inspect-pins.txt
pip-audit -r /tmp/inspect-pins.txt --no-deps --disable-pip
```

The repository's Trivy filesystem scan only sees versions that are pinned, which
is why the pins matter: with open-ended `>=` ranges it cannot see what actually
lands in the image. `evals` is not on PyPI and cannot be audited by name; its
Git URL is pinned to a specific upstream commit in `requirements.txt`.

This image pins `nltk` 3.10.4 to pick up the fix for GHSA-8mgp-746c-j5xp
(CVE-2026-81726), reported against 3.10.3. It affects nltk's parser and perceptron
model save/load APIs, which nothing in this image calls.
