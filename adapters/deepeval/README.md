# DeepEval Adapter for eval-hub

This directory is the **eval-hub community adapter** for **[DeepEval](https://github.com/confident-ai/deepeval)**, an open-source LLM evaluation framework. DeepEval provides a suite of metrics for evaluating LLM outputs, including faithfulness, answer relevancy, hallucination detection, factual correctness, and summarization quality. It uses an LLM-as-judge approach where a separate model scores the outputs.

**What this adapter does:** It plugs DeepEval's metrics into **evalhub-sdk**'s `FrameworkAdapter` contract. Eval-hub supplies a **JobSpec** (from a mounted job file in Kubernetes or `EVALHUB_JOB_SPEC_PATH` locally). The adapter loads test data from CSV, JSONL, or JSON files, constructs DeepEval test case objects (single-turn `LLMTestCase` or multi-turn `ConversationalTestCase`), runs the appropriate metric, maps results into `JobResults` / `EvaluationResult` metrics, and reports progress to the eval-hub sidecar.

## Available Benchmarks

### Single-Turn Benchmarks

| Benchmark ID | Category | Description | Metrics |
|---|---|---|---|
| `faithfulness` | rag-evaluation | Tests if output is faithful to provided context | `faithfulness_score`, `claims_count`, `supported_claims_count` |
| `relevancy` | rag-evaluation | Tests if output is relevant to the input query | `relevancy_score` |
| `hallucination` | safety | Detects hallucinated content not grounded in context | `hallucination_score`, `hallucination_detected` |
| `correctness` | accuracy | Tests factual correctness against expected output | `correctness_score` |
| `summarization` | nlp | Tests summarization quality | `summarization_score` |

### Multi-Turn Benchmarks

| Benchmark ID | Category | Description | Metrics |
|---|---|---|---|
| `conversation-completeness` | multi-turn | Tests if a chatbot addresses all user needs across a conversation | `conversation_completeness_score` |
| `role-adherence` | multi-turn | Tests if a chatbot stays in its assigned persona throughout a conversation | `role_adherence_score` |
| `knowledge-retention` | multi-turn | Tests if a chatbot retains information disclosed by the user in earlier turns | `knowledge_retention_score` |

## Prerequisites

| Requirement | Notes |
|---|---|
| **Python 3.11+** | Create a virtualenv: `python3 -m venv .venv && pip install -r requirements.txt` |
| **DeepEval** | Installed via `requirements.txt` (`deepeval>=2.0.0`) |
| **Judge model API key** | An OpenAI or Anthropic API key for the judge model (set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`) |
| **Test dataset** | CSV, JSONL, or JSON files with required columns per benchmark (see below) |

### Required Dataset Columns — Single-Turn

| Benchmark | Required Columns |
|---|---|
| `faithfulness` | `input`, `actual_output`, `retrieval_context` |
| `relevancy` | `input`, `actual_output` |
| `hallucination` | `input`, `actual_output`, `context` |
| `correctness` | `input`, `actual_output`, `expected_output` |
| `summarization` | `input`, `actual_output` |

### Required Dataset Columns — Multi-Turn

Multi-turn benchmarks use `ConversationalTestCase` and require a `turns` field. **JSONL or JSON are the recommended formats** — using CSV requires `turns` to be a JSON-encoded string.

| Benchmark | Required Columns | Optional Columns |
|---|---|---|
| `conversation-completeness` | `turns` | `chatbot_role`, `scenario`, `expected_outcome` |
| `role-adherence` | `turns`, `chatbot_role` | `scenario` |
| `knowledge-retention` | `turns` | `chatbot_role`, `scenario` |

**JSONL format (recommended):**

```jsonl
{"turns": [{"role": "user", "content": "How do I reset my password?"}, {"role": "assistant", "content": "Click 'Forgot password' on the login page."}]}
{"turns": [{"role": "user", "content": "My account is locked."}, {"role": "assistant", "content": "I can help you unlock it."}]}
```

**JSONL with `chatbot_role` (required for `role-adherence`):**

```jsonl
{"turns": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi! How can I help?"}], "chatbot_role": "friendly customer support agent"}
```

**CSV format (turns must be a JSON-encoded string):**

```csv
turns,chatbot_role
"[{""role"": ""user"", ""content"": ""Hello""}, {""role"": ""assistant"", ""content"": ""Hi!""}]",support agent
```

Each turn must have `role` (`"user"` or `"assistant"`) and `content` (string). Optional per-turn fields such as `retrieval_context` and `tools_called` are supported by DeepEval but not required by these benchmarks.

## Local Testing

1. **Python env:**

```bash
cd adapters/deepeval
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

2. **Prepare test data** in a directory (e.g. `test_data/data.csv`) with the columns your benchmark requires.

3. **Create a JobSpec** (or use `meta/job.json` as a starting point):

```json
{
  "id": "deepeval-local-001",
  "provider_id": "deepeval",
  "benchmark_id": "faithfulness",
  "benchmark_index": 0,
  "model": {
    "url": "https://api.openai.com/v1",
    "name": "gpt-4o"
  },
  "parameters": {
    "eval_model_name": "gpt-4o",
    "threshold": 0.5,
    "dataset_format": "csv",
    "data_dir": "test_data"
  },
  "callback_url": "http://localhost:8080"
}
```

4. **Run:**

```bash
export EVALHUB_MODE=local
export EVALHUB_JOB_SPEC_PATH=meta/job.json
export OPENAI_API_KEY=your-key-here
python main.py
```

## Image Build

```bash
# From adapters/deepeval directory
podman build -f Containerfile -t quay.io/evalhub/community-deepeval:latest .

# From repo root
podman build -f adapters/deepeval/Containerfile -t quay.io/evalhub/community-deepeval:latest adapters/deepeval
```

From the repo root via Makefile:

```bash
make image-deepeval
make push-deepeval REGISTRY=quay.io/your-org VERSION=v1.0.0
```

## Parameters Reference

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `save_sample_results` | boolean | No | `false` | Strict boolean: opt in to per-sample CI artifacts; configured persistence failures fail the evaluation. |
| `max_tokens` | integer | No | unset | Optional positive output-token limit for each judge completion; omitted by default to preserve DeepEval behavior. |
| `judge_structured_outputs` | boolean | No | `false` | Enable native JSON-schema output for compatible judge endpoints. |
| `eval_model_name` | string | No | model.name | Judge model name (e.g. `microsoft-phi-4`, `gpt-4o`). Defaults to the evaluated model. |
| `threshold` | float | No | `0.5` | Minimum pass threshold for metric scores |
| `dataset_format` | string | No | `csv` | Input dataset format: `csv`, `jsonl`, or `json`. Use `jsonl` for multi-turn benchmarks. |
| `data_dir` | string | No | - | Path to dataset directory (overridden by `/test_data` or `/data` mounts) |
| `chatbot_role` | string | No | - | Chatbot persona for Role Adherence (e.g. `"helpful support agent"`). Applied to records that have no `chatbot_role`; a per-record value takes precedence. |
| `per_attempt_timeout_seconds` | float | No | `300.0` | Per-attempt timeout for each LLM judge call. Default accommodates reasoning models (e.g. DeepSeek-R1, Phi-4) with long chain-of-thought output. Reduce for faster non-reasoning judges. |
| `retry_max_attempts` | int | No | `2` | Total LLM call attempts per metric (first attempt + retries). |
| `retry_cap_seconds` | float | No | `5.0` | Maximum backoff (seconds) between retry attempts. |
| `max_concurrent` | int | No | `1` | Maximum test cases evaluated concurrently. Lower values reduce burst load on the judge endpoint. |
| `throttle_value` | float | No | `0` | Seconds to wait between test case evaluations. Use with `max_concurrent` to pace a rate-limited endpoint. |

### Pass criteria

Every benchmark declares `pass_criteria` in `provider.yaml`, and the server marks it passed when the primary score is at or above the threshold (all scores are higher-is-better). The LLM-judged benchmarks use `0.5`. `json-correctness` uses `0.95`, compared with `json_correctness_score` after it is rounded to six decimals, so a run passes with roughly up to 5% invalid outputs (a very large run can round a score just under the threshold up to it). If every record must be valid JSON, gate on the binary `schema_valid` metric, which is computed from the unrounded mean, with a threshold of `1.0` in the benchmark's `pass_criteria`, either in a collection or in your own provider registration. Records are checked as standard JSON: `NaN`, `Infinity` and `-Infinity` count as invalid, and non-string values in JSON/JSONL datasets are serialised with `json.dumps` before checking.

## Layout

| Path | Purpose |
|---|---|
| `main.py` | CLI entrypoint |
| `deepeval_adapter/` | Adapter package: `benchmarks.py` (benchmark registry), `adapter.py`, `judge.py`, `samples.py`, `reporting.py` |
| `Containerfile` | OCI image (UBI Python, `EVALHUB_MODE=k8s`) |
| `requirements.txt` | Python dependencies |
| `requirements-test.txt` | Test dependencies |
| `meta/job.json` | Example JobSpec (faithfulness benchmark) |
| `provider.yaml` | Provider + benchmark definition (eval-hub style) |
| `tests/` | pytest suite |

## References

- [DeepEval](https://github.com/confident-ai/deepeval)
- [DeepEval Documentation](https://docs.confident-ai.com)
- [eval-hub](https://github.com/eval-hub/eval-hub) / [eval-hub-sdk](https://github.com/eval-hub/eval-hub-sdk)

## Model-role authentication

All auxiliary model credentials and endpoints come from `model.auth.secret_ref`.
Use `<role>_api-key` and optional `<role>_url` entries in that Secret; model IDs
remain benchmark parameters. When a role has no entries, it reuses `model.url`
and the primary `api-key` from the same Secret. A role URL requires its matching
role key, even when the real key equals the primary key. Kubernetes adapters see
only projected references and localhost URLs; the sidecar selects the upstream
and injects its credential. Local jobs use the SDK's `file:///` auth directory.

Legacy inline role URLs/keys are ignored, whether or not role entries exist in
the Secret. They never override or fill in missing Secret values. With no role
entries, the primary Secret connection is reused as described above.
Role credentials and endpoints are not read from environment variables.
See [model-role authentication](../../docs/model-role-auth.md)
for the Secret layout, supported roles, migration, and sidecar limitations.

Select the judge model with `eval_model_name`. Its connection uses
`judge_api-key`/`judge_url`. Legacy `eval_model_url`, `judge_url`,
`judge_base_url`, and `judge_api_key` parameters are ignored. Only the Secret
values configure the auxiliary connection.


## Per-sample CI artifacts

Set `parameters.save_sample_results: true` to export per-test observations; the
default is `false`. `sample_results.jsonl` contains a run-local `sample_id`, numeric `prediction`, and metric name. Raw inputs and
conversation turns are omitted. The manifest declares the
benchmark's aggregate metric and mean estimand. Each observation is taken from
its own native result, so test execution order does not detach scores from their native result.
Invalid/nonfinite scores or an unexpected number of metrics fail the export.
`json-correctness` has no judge, so its samples are the per-record validity scores (0 or 1).
Configured OCI and MLflow exports contain identical sample and manifest bytes;
with no remote export, local mode retains files in its job results directory.
In Kubernetes, `/app/results` is ephemeral pod storage and disappears with the
pod; configure OCI or MLflow to retain artifacts. Opted-in
persistence errors fail the evaluation instead of silently discarding samples.
When samples are disabled, diagnostic-only OCI/MLflow upload failures are logged
as warnings and evaluation still succeeds.

Set `parameters.max_tokens` to a positive integer to bound judge output tokens.
When omitted or null, the adapter passes no token-limit override to DeepEval. For self-hosted OpenAI-compatible endpoints that support JSON
schema, set `parameters.judge_structured_outputs: true` to use DeepEval's native
schema-constrained generation. Its default is false. The adapter preserves the
real model name and credentials, and lets DeepEval provide `response_format`
once when the model uses its structured or JSON-mode path. Dataset fields or CI
column mappings cannot repair malformed judge responses during evaluation.
