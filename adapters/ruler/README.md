# RULER Adapter

## Overview

This adapter integrates [NVIDIA RULER](https://github.com/NVIDIA/RULER) (**What's the Real
Context Size of Your LLM?**) with EvalHub. RULER is a synthetic long-context benchmark that
evaluates LLMs across 13 tasks at configurable context lengths, providing a principled measure
of *effective* context utilisation rather than a simple token-count ceiling.

## Architecture

### Key Components

| File | Purpose |
|---|---|
| `main.py` | `RulerAdapter` — EvalHub `FrameworkAdapter` implementation |
| `provider.yaml` | EvalHub provider manifest (benchmarks, runtime, parameters) |
| `Containerfile` | Container image definition (UBI9 Python 3.12) |
| `requirements.txt` | Runtime Python dependencies |
| `requirements-test.txt` | Test-only dependencies |
| `prepare_assets.py` | Prepare and verify required runtime data assets |
| `DATA_LICENSES.md` | Data sources, attribution and licenses |
| `scripts/` | Vendored NVIDIA RULER data-generation and evaluation scripts |
| `meta/job.json` | Sample `JobSpec` for local testing |

### Benchmark Tasks (13 total)

| Category | Benchmark IDs |
|---|---|
| Needle-in-a-Haystack | `niah-single-noise`, `niah-single-essay`, `niah-single-uuid`, `niah-multikey`, `niah-needle-bg`, `niah-multikey-uuid`, `niah-multivalue`, `niah-multiquery` |
| Variable Tracking | `variable-tracking` |
| Aggregation | `common-words-extraction`, `frequency-words-extraction` |
| Question Answering | `qa-squad`, `qa-hotpotqa` |

### Adapter Lifecycle

```
INITIALIZING → LOADING_DATA → RUNNING_EVALUATION → POST_PROCESSING → PERSISTING_ARTIFACTS
```

For each (task, context-length) pair:

1. **Data generation** — calls vendored `scripts/data/prepare.py` to produce a synthetic
   JSONL dataset with the target number of tokens.
2. **Inference** — sends each sample to an OpenAI-compatible endpoint and collects predictions.
3. **Evaluation** — applies per-task string-match metrics from `scripts/eval/synthetic/constants.py`.
4. **Aggregation** — averages per-context-length scores into a task-level and overall score.

## Supported Model Providers

Any **OpenAI-compatible inference endpoint** (vLLM, LiteLLM, Red Hat RHOAI ServingRuntime, etc.).
Set `model.url` in the JobSpec to the `/v1` endpoint and `model.name` to the model ID.

## Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `benchmarks` | array | null | Override: run multiple benchmark IDs in one job |
| `context_lengths` | array | `[4096, 8192, 16384]` | Context sizes (tokens) to evaluate |
| `num_samples` | integer | 10 | Samples per (task × context length) |
| `tokenizer_path` | string | model.name | HF model ID or tiktoken model for data generation |
| `tokenizer_type` | string | `hf` | `hf` (HuggingFace) or `openai` (tiktoken) |
| `model_template` | string | `base` | Chat prompt template (see `scripts/data/template.py`) |
| `tokens_to_generate` | integer | null | Max generation tokens (defaults to per-task value) |
| `batch_size` | integer | 1 | Inference batch / log interval |
| `random_seed` | integer | 42 | Seed for reproducible data generation |
| `data_gen_timeout_seconds` | integer | 600 | Timeout for the essay downloader and each task-generation subprocess; each word-list/QA download uses this value capped at 60 seconds |

## Example Job Spec

```json
{
  "id": "ruler-niah-essay-001",
  "provider_id": "ruler",
  "benchmark_id": "niah-single-essay",
  "model": {
    "url": "http://vllm.svc.cluster.local:8000/v1",
    "name": "meta-llama/Meta-Llama-3-8B-Instruct"
  },
  "num_examples": 20,
  "parameters": {
    "context_lengths": [4096, 8192],
    "tokenizer_path": "meta-llama/Meta-Llama-3-8B-Instruct",
    "tokenizer_type": "hf",
    "model_template": "meta-llama3",
    "random_seed": 42
  },
  "callback_url": "https://evalhub.apps.example.com"
}
```

## Local Testing

```bash
# Set up virtual environment
cd adapters/ruler
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-test.txt

# Provision sentence tokenizer data for real essay-generation tests
export NLTK_DATA="$PWD/.venv/nltk_data"
.venv/bin/python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab

# Run tests
.venv/bin/pytest tests/ -v

# Run a single test file
.venv/bin/pytest tests/test_task_config.py -v
```

From the repository root, `make test-ruler` installs dependencies and NLTK data
and runs the suite, including real `niah_single_2` generation at 4096 tokens
with a local Hugging Face tokenizer and a deterministic prose fixture.
The image includes `punkt` and `punkt_tab` under `/usr/local/share/nltk_data`,
readable by arbitrary runtime UIDs; essay sentence tokenization needs no
runtime download or PyTorch installation.

## Building the Container Image

```bash
# From repo root
make image-ruler

# Push to a registry
make push-ruler REGISTRY=quay.io/your-org VERSION=v0.1.0
```

## Vendored Scripts

`scripts/` contains a curated subset of NVIDIA RULER scripts adapted for the EvalHub
adapter pattern. The original NeMo-based prediction pipeline (`scripts/pred/call_api.py`)
and NeMo-based evaluation pipeline (`scripts/eval/evaluate.py`) are not called by the
adapter — the adapter implements its own OpenAI-compatible inference loop and invokes
only the metric functions from `scripts/eval/synthetic/constants.py`.

## Data-generation assets

All external datasets use the same runtime preparation flow. Before any task
datasets are generated, `prepare_assets.py` resolves the inputs required by the
selected tasks, validates existing cache files, and downloads only missing or
invalid inputs. The image contains the preparation code and source URLs;
dataset payloads are excluded from its build context.

| Selected task | Required input |
|---|---|
| Common words extraction (CWE) | `english_words.json` |
| SQuAD QA | `squad.json` |
| HotpotQA QA | `hotpotqa.json` |
| NIAH or VT configured with an essay haystack | `PaulGrahamEssays.json` |
| FWE, default VT, noise/needle NIAH | No external dataset |

All inputs are stored in the job's temporary `data/assets/` directory, under
`/tmp` by default. Generators read this shared directory via `RULER_DATA_DIR`.
Inputs are prepared once and reused across tasks and context lengths within
the job. The cache is removed with the job's temporary data, so a new job
downloads its required inputs again. Directly invoking `_generate_task_data`
requires preparing the inputs first; `run_benchmark_job` handles this order.

The word list and QA JSON files are checked against fixed SHA-256 digests and
valid JSON before replacement. The NVIDIA word-list URL pins commit
`c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a`; HotpotQA uses the fixed Hugging Face
revision in NVIDIA's official downloader. Essays use the vendored NVIDIA URL
list and must produce non-empty JSON text. Remote essay contents can change
between runs. A failed download or invalid completed input stops preparation
before inference; the vendored essay downloader still logs and continues after
individual URL failures, so its download counts should be checked.

Connected jobs download missing inputs and may resolve a Hugging Face tokenizer
from the Hub. Disconnected jobs use the staged-data contract below and do not
fall back to those downloads.

### Disconnected jobs and staged assets

For a disconnected EvalHub job, set `test_data_ref` on each benchmark job that
needs staged files. The referenced bundle is mounted read-only at `/test_data`.
RULER copies only the inputs required by the selected task into its writable
per-job cache, validates them, and fails with a list of missing or invalid files
instead of attempting a download.

Place each required JSON file at the root of the staged bundle:

| Selected task | Required staged file |
|---|---|
| Common words extraction (CWE) | `/test_data/english_words.json` |
| SQuAD QA | `/test_data/squad.json` |
| HotpotQA QA | `/test_data/hotpotqa.json` |
| NIAH or variable tracking configured with an essay haystack | `/test_data/PaulGrahamEssays.json` |
| FWE, default VT, noise/needle NIAH | No task dataset file |

Every disconnected RULER job also needs a local Hugging Face tokenizer, including
tasks that do not require a dataset file. Stage the complete tokenizer directory
at `/test_data/tokenizer/`; include all files required by that tokenizer (for
example `tokenizer.json` or vocabulary/model files, `tokenizer_config.json`, and
`special_tokens_map.json` when used). If `parameters.tokenizer_path` is omitted
or equals the evaluated model name, the adapter uses `/test_data/tokenizer`. You
can set `parameters.tokenizer_path` to a path relative to `/test_data` or an
absolute local path. The tokenizer is loaded with local-files-only mode. The
`openai`/tiktoken tokenizer backend is not supported for disconnected jobs in
this increment.

The adapter image already includes NLTK's `punkt` and `punkt_tab` resources.
Offline data generation verifies these resources and fails without attempting
to download them if the image is missing them. For connected jobs, NLTK can
still provision missing resources at runtime.

For collections containing multiple RULER benchmarks, provide `test_data_ref`
for each benchmark job that needs staged files. Uploading assets to object
storage alone does not make a job disconnected; the job must reference the
staged data source. Each benchmark only needs its own task inputs and tokenizer
in its referenced bundle.

Sources, attribution and licensing information for all four inputs are in
[DATA_LICENSES.md](DATA_LICENSES.md), installed at `/app/DATA_LICENSES.md`.

## License

Adapter code: Apache 2.0 — see repository root `LICENSE`.
Downloaded data retains its upstream licensing; see [DATA_LICENSES.md](DATA_LICENSES.md).
Vendored NVIDIA RULER scripts retain their original NVIDIA copyright.

## Model and tokenizer authentication

For EvalHub jobs, set `model.auth.secret_ref` to the existing model credential
Secret. The adapter uses the SDK's mounted `api-key` credential, including the
sidecar reference token, for model requests. Keep the configured proxy URL;
the sidecar resolves the reference to the actual model credential.

For Kubernetes jobs using the local sidecar, an API key is optional when the
sidecar supplies ServiceAccount authentication. The adapter recognizes this
route by the shared loopback origin of the model and callback URLs with
`EVALHUB_MODE=k8s`, and creates the client with a `local` placeholder. The sidecar replaces this
placeholder with its ServiceAccount token before forwarding. Direct model
endpoints still require credentials.

The Secret's `hf-token` is passed to the tokenizer precheck and inherited by
synthetic data-generation subprocesses as `HF_TOKEN` and
`HUGGING_FACE_HUB_TOKEN`. Tokens are not passed as CLI arguments.

For direct model endpoints, `MODEL_API_KEY` or `OPENAI_API_KEY` remains supported
when no SDK credential is available. Existing HF token environment variables
remain supported when no mounted `hf-token` is available.

## Inference failures

Inference uses the OpenAI client's built-in retries. If a request still fails,
the job reports `FAILED` and stops before scoring or exporting result artifacts.
The error identifies the task/context pair, sample index, exception type and
HTTP status when available. API failures are never recorded as empty answers or
included in the score. A successful response containing an empty or incorrect
answer is still scored normally and remains in the sample count.

## Prompt format

Each sample is sent as a single user message: the generated `input` followed by
the task's `answer_prefix` (for example ` Answer:` or `The special magic ... are`),
exactly as the official RULER `scripts/pred/call_api.py` joins them. The data
generators store the answer cue in a separate field, and earlier versions of this
adapter did not send it, so scores from those versions are **not comparable** with
scores from this version or with published RULER numbers.

With a chat-completions endpoint the cue ends the user turn; it is not the start
of the assistant turn. The `input` saved in `samples.jsonl` is the full prompt
that was sent, including the cue.

## Empty and truncated completions

RULER caps generation at small token budgets (30–128 tokens by default). A
reasoning model can spend the whole budget in its reasoning field and return
`content=None`; the sample is then scored as a miss and the job still completes.
To make this visible, the adapter counts two conditions for every task and context
length:

| Count | Meaning |
|---|---|
| `empty_completions` | The response had no answer text (`content` was `None` or blank). |
| `truncated_completions` | The response stopped at the token limit (`finish_reason == "length"`), with or without text. |

The two overlap when a truncated response is empty. Both counts appear in the
metadata of each `<task>.ctx_<length>.score` and `<task>.overall` result, as
job-level `empty_completions` and `truncated_completions` in `evaluation_metadata`,
and per sample as `empty_completion` and `finish_reason` in `samples.jsonl`. A
warning is logged whenever either count is non-zero.

Counting does not change scores or fail the job: empty answers stay in the sample
count and score as misses. If a model scores 0.0 and `empty_completions` equals the
sample count, the score reflects the token budget, not the model's ability. Raise
`tokens_to_generate` or use the model's non-thinking mode for reasoning models.

## EvalCard prompting metadata

The official CWE and variable-tracking prompts include one worked example by
default. Their EvalCard scores use `alt_prompting`, with a `1-shot` description;
`zero_shot` is omitted. CWE follows `num_fewshot` in its generator task
configuration. NIAH, FWE and QA scores use `zero_shot`.

Each EvalCard row averages task overall scores within the same category and
shot count. For example, a job containing CWE and FWE produces separate
aggregation rows for their 1-shot and zero-shot scores. This metadata does not
change the generated prompts, per-task metrics or job `overall_score`.

## Per-example diagnostics

The result directory includes `samples.jsonl` alongside `summary.csv` and
`results.json`. When OCI export is configured, all three files are included in
the result artifact before temporary predictions are deleted.

Each JSONL row contains `job_id`, `benchmark_id`, `model_name`, `task_id`,
`context_length`, the original sample `index`, `input` (full prompt as sent,
including the answer cue), `outputs`
(expected answers, including expected variable names for variable tracking), and
`pred` (model answer), plus `finish_reason` (the endpoint's reason for stopping,
or `null` if it did not report one) and `empty_completion` (`true` when `pred`
has no text). It also includes `metric_name`, `scorer`, `score` (0–1),
and `reference_matches` (one case-insensitive substring-match flag per expected
answer, in the same order as `outputs`). Indices can repeat across tasks/context
lengths; use `(task_id, context_length, index)` to identify a sample.

Scores use the same upstream metric function as aggregate scoring:
`string_match_all` gives partial credit for the fraction of expected answers
found, while QA uses `string_match_part` and gives credit when any expected
answer is found. These are substring metrics, not exact answer comparisons.
The upstream scorer rounds percentages to two decimals, so averaging rounded
sample scores can differ slightly from the aggregate score. Diagnostics are
saved for successfully completed evaluations; they do not recover samples from
previous runs whose temporary prediction files were already deleted.
