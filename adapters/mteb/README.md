# MTEB Adapter for eval-hub

This adapter integrates [MTEB (Massive Text Embedding Benchmark)](https://github.com/embeddings-benchmark/mteb) with the eval-hub evaluation service using the evalhub-sdk framework adapter pattern.

## Overview

MTEB is a comprehensive benchmark for evaluating text embedding models across diverse tasks:

- **Semantic Textual Similarity (STS)**: Measure semantic similarity between sentence pairs
- **Retrieval**: Evaluate document retrieval capabilities
- **Classification**: Text classification tasks
- **Clustering**: Document clustering evaluation
- **Reranking**: Passage reranking tasks
- **Bitext Mining**: Parallel sentence mining
- **Pair Classification**: Sentence pair classification

This adapter implements the `FrameworkAdapter` pattern from evalhub-sdk, enabling seamless integration with the eval-hub service for embedding model evaluation.

## Architecture

The adapter follows the eval-hub framework adapter pattern:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              MTEBAdapter                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                   │
│  │   JobSpec    │───▶│   Validate   │───▶│  Build CLI   │                   │
│  │   (input)    │    │   Config     │    │   Command    │                   │
│  └──────────────┘    └──────────────┘    └──────────────┘                   │
│                                                 │                           │
│                                                 ▼                           │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                   │
│  │   Report     │◀───│   Execute    │◀───│   MTEB CLI   │                   │
│  │   Progress   │    │  Subprocess  │    │  `mteb run`  │                   │
│  └──────────────┘    └──────────────┘    └──────────────┘                   │
│         │                   │                                               │
│         ▼                   ▼                                               │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                   │
│  │  Callbacks   │    │ Parse Results│───▶│  Normalize   │                   │
│  │  (sidecar)   │    │    Files     │    │ to JobResults│                   │
│  └──────────────┘    └──────────────┘    └──────────────┘                   │
│                                                 │                           │
│                                                 ▼                           │
│                                          ┌──────────────┐                   │
│                                          │ OCI Artifact │                   │
│                                          │  Persistence │                   │
│                                          └──────────────┘                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Key Components

| Component | Description |
|-----------|-------------|
| `MTEBAdapter` | Main adapter class extending `FrameworkAdapter` |
| `run_benchmark_job()` | Orchestrates the complete evaluation lifecycle |
| `_validate_config()` | Validates JobSpec fields and benchmark_config |
| `_resolve_tasks()` | Resolves benchmark_id to task list (presets or explicit) |
| `_build_mteb_command()` | Constructs MTEB CLI command from configuration |
| `_run_mteb_subprocess()` | Executes MTEB CLI with timeout and error handling |
| `_parse_results()` | Reads JSON results from MTEB output directory |
| `_extract_evaluation_results()` | Converts MTEB results to `EvaluationResult` objects |
| `_compute_overall_score()` | Aggregates task scores into single metric |
| `_save_detailed_results()` | Persists results for OCI artifact creation |

## Supported Benchmarks

### Benchmark Presets

The adapter provides convenient benchmark presets that expand to curated task lists:

| benchmark_id | Tasks |
|--------------|-------|
| `mteb_sts` | STS12, STS13, STS14, STS15, STS16, STS17, STSBenchmark, SICK-R |
| `mteb_retrieval` | NFCorpus, SciFact, ArguAna, TRECCOVID, Touche2020 |
| `mteb_classification` | AmazonReviewsClassification, Banking77Classification, EmotionClassification |
| `mteb_clustering` | ArxivClusteringP2P, ArxivClusteringS2S, BiorxivClusteringP2P |
| `mteb_reranking` | AskUbuntuDupQuestions, MindSmallReranking, SciDocsRR |

### Supported Task Types

You can also filter tasks by type using the `task_types` parameter:

- `BitextMining`
- `Classification`
- `Clustering`
- `InstructionRetrieval`
- `MultilabelClassification`
- `PairClassification`
- `Reranking`
- `Retrieval`
- `STS`
- `Summarization`

## Configuration

### JobSpec Structure

```json
{
  "id": "mteb-job-abc123",
  "benchmark_id": "mteb_sts",
  "model": {
    "name": "sentence-transformers/all-MiniLM-L6-v2",
    "url": null
  },
  "num_examples": null,
  "benchmark_config": {
    "tasks": ["STS12", "STS13", "STS14"],
    "task_types": null,
    "task_categories": null,
    "languages": ["eng"],
    "batch_size": 32,
    "device": null,
    "verbosity": 2,
    "co2_tracker": false,
    "overwrite_results": true
  },
  "callback_url": "http://localhost:8080",
  "timeout_seconds": 7200
}
```

### benchmark_config Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `tasks` | `list[str]` | `null` | Explicit list of MTEB task names |
| `task_types` | `list[str]` | `null` | Filter by task type (e.g., `["STS", "Retrieval"]`) |
| `task_categories` | `list[str]` | `null` | Filter by category (e.g., `["s2s", "p2p"]`) - maps to `--categories` |
| `languages` | `list[str]` | `["eng"]` | Language codes to include |
| `batch_size` | `int` | `32` | Positive JSON integer batch size for encoding. String and floating-point values are rejected. |
| `num_examples` | `int` or `null` | `null` | Maximum examples per evaluation split and subset for each task. Retrieval tasks limit queries and matching relevance judgments while retaining and processing the full corpus; retrieval corpus loading and encoding time are not bounded by this parameter. Unsupported task data layouts fail with a clear error. Partial-sample scores are not directly comparable to full-dataset scores. |
| `device` | `str` | `null` | Device override: `cpu`, `mps`, `cuda`, or `cuda:<index>` (for example, `cuda:0`). Omit to let MTEB choose the device. Jobs with an override use the Python API so full-dataset and sample-limited runs accept the same values. |
| `save_sample_results` | `bool` | `false` | Opt in to native predictions and per-record contributions to existing accuracy for one text classification task/subset/split. Configured persistence failures fail the job. |
| `data_dir` | `str` or `null` | `null` | Staged classification evaluation directory; automatically uses `/test_data` when mounted, independently of sample export. See the staged-data format below. |
| `verbosity` | `int` | `2` | MTEB verbosity level (0-3) |
| `co2_tracker` | `bool` | `false` | Enable CO2 emissions tracking |
| `overwrite_results` | `bool` | `true` | Overwrite existing results |

## Usage

### Building the Container

```bash
# Using podman
podman build -t mteb-adapter:latest -f Containerfile .

# Using docker
docker build -t mteb-adapter:latest -f Containerfile .
```

### Running Locally

For local testing without Kubernetes:

```bash
# Set environment for local mode
export EVALHUB_MODE=local
export EVALHUB_JOB_SPEC_PATH=meta/job.json
export LOG_LEVEL=DEBUG

# Run the adapter directly
python main.py
```

### Running with Container

```bash
# Create a test job spec (or use meta/job.json)
cat > /tmp/job.json <<EOF
{
  "id": "test-mteb-001",
  "benchmark_id": "mteb_sts",
  "model": {
    "name": "sentence-transformers/all-MiniLM-L6-v2",
    "url": null
  },
  "benchmark_config": {
    "tasks": ["STS12"],
    "batch_size": 32
  },
  "callback_url": "http://localhost:8080",
  "timeout_seconds": 3600
}
EOF

# Run the container
podman run --rm \
  -v /tmp/job.json:/meta/job.json:ro \
  -e EVALHUB_MODE=k8s \
  -e LOG_LEVEL=INFO \
  mteb-adapter:latest
```

### Example Configurations

#### STS Benchmark Suite

```json
{
  "id": "mteb-sts-full",
  "benchmark_id": "mteb_sts",
  "model": {
    "name": "sentence-transformers/all-MiniLM-L6-v2"
  },
  "benchmark_config": {
    "batch_size": 64,
    "languages": ["eng"]
  },
  "callback_url": "http://localhost:8080",
  "timeout_seconds": 3600
}
```

To cap each selected task's evaluation data, set `num_examples`. For example,
`"num_examples": 1` evaluates at most one example per evaluation split and
subset. The effective `num_examples` and `batch_size`, along with actual sample
counts per task and `total_examples_evaluated`, are included in
`additional_info`. The shared `JobResults.num_examples_evaluated` field keeps
its existing MTEB meaning: the number of selected tasks, not the number of
dataset rows.
Some metrics require a minimum sample count: STS Pearson/Spearman correlations,
for example, need at least two examples, so an STS task cannot be scored with
`num_examples: 1`.

For sample-limited runs, task data is loaded and validated one task at a time,
then released before MTEB evaluates the task set. MTEB reloads and applies the
same sample cap when each task is evaluated, allowing its normal per-task data
cleanup to run. Retrieval sampling caps evaluated queries and their qrels, but
the complete corpus remains available and may dominate runtime and memory use.

#### Single Task Evaluation

```json
{
  "id": "mteb-banking77",
  "benchmark_id": "Banking77Classification",
  "model": {
    "name": "BAAI/bge-large-en-v1.5"
  },
  "benchmark_config": {
    "batch_size": 32,
    "device": "cuda"
  },
  "callback_url": "http://localhost:8080",
  "timeout_seconds": 1800
}
```

#### Task Type Filter

```json
{
  "id": "mteb-retrieval-all",
  "benchmark_id": "retrieval_evaluation",
  "model": {
    "name": "intfloat/e5-large-v2"
  },
  "benchmark_config": {
    "task_types": ["Retrieval"],
    "languages": ["eng"],
    "batch_size": 16,
    "device": "cuda:0"
  },
  "callback_url": "http://localhost:8080",
  "timeout_seconds": 14400
}
```

#### Multi-Task Custom Evaluation

```json
{
  "id": "mteb-custom-suite",
  "benchmark_id": "custom_benchmark",
  "model": {
    "name": "intfloat/multilingual-e5-large"
  },
  "benchmark_config": {
    "tasks": [
      "STS12",
      "STS13",
      "Banking77Classification",
      "ArxivClusteringP2P",
      "AskUbuntuDupQuestions"
    ],
    "batch_size": 16,
    "device": "cuda:0",
    "co2_tracker": true
  },
  "callback_url": "http://localhost:8080",
  "timeout_seconds": 7200
}
```

## Output Artifacts

The adapter persists the following files as OCI artifacts:

| File | Description |
|------|-------------|
| `mteb_results.json` | Raw MTEB output for all evaluated tasks |
| `results.json` | Structured results in eval-hub format |
| `summary.txt` | Human-readable evaluation summary |

### Structured Results Format

```json
{
  "job_id": "mteb-sts-001",
  "benchmark_id": "mteb_sts",
  "model_name": "sentence-transformers/all-MiniLM-L6-v2",
  "framework": "mteb",
  "framework_version": "1.14.0",
  "overall_score": 0.823,
  "num_tasks": 8,
  "results": [
    {
      "metric_name": "STS12.test.main_score",
      "metric_value": 0.847,
      "metric_type": "float",
      "metadata": {
        "task": "STS12",
        "split": "test",
        "languages": ["eng-Latn"]
      }
    }
  ]
}
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `EVALHUB_MODE` | Execution mode (`k8s` or `local`) | `local` |
| `EVALHUB_JOB_SPEC_PATH` | Path to job specification JSON | `/meta/job.json` |
| `LOG_LEVEL` | Logging level (DEBUG, INFO, WARNING, ERROR) | `INFO` |
| `REGISTRY_URL` | OCI registry URL for artifact storage | - |
| `REGISTRY_USERNAME` | Registry authentication username | - |
| `REGISTRY_PASSWORD` | Registry authentication password | - |
| `REGISTRY_INSECURE` | Allow insecure HTTP registry | `false` |

## Supported Models

The adapter works with any model supported by MTEB, including:

### Sentence Transformers
- `sentence-transformers/all-MiniLM-L6-v2`
- `sentence-transformers/all-mpnet-base-v2`
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

### BGE Models
- `BAAI/bge-small-en-v1.5`
- `BAAI/bge-base-en-v1.5`
- `BAAI/bge-large-en-v1.5`

### E5 Models
- `intfloat/e5-small-v2`
- `intfloat/e5-base-v2`
- `intfloat/e5-large-v2`
- `intfloat/multilingual-e5-large`

### Other Models
- Any model compatible with Sentence Transformers
- Custom models with `encode()` method

## References

- [MTEB Documentation](https://embeddings-benchmark.github.io/mteb/)
- [MTEB GitHub Repository](https://github.com/embeddings-benchmark/mteb)
- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
- [eval-hub-sdk Documentation](https://github.com/eval-hub/eval-hub-sdk)
- [Sentence Transformers](https://www.sbert.net/)

## Staged classification data and per-sample results

Set `parameters.save_sample_results: true` (strict boolean, default false) for one
ordinary text `Classification` task, with one subset and evaluation split. For example
use the existing `mteb_classification` benchmark with `tasks: [EmotionClassification]`.
Other task types, cross-validation and multiple selected tasks/subsets/splits fail
clearly in this mode. Without staged data or sample export, existing CLI, sampling and
device behavior is unchanged. Staged data and sample export are independent: either can
be enabled alone.

MTEB writes its native predictions through `prediction_folder`. The adapter retains
those files under `evalhub_samples/native_predictions/`, plus
`evalhub_samples/sample_references.json` with native class labels and prediction arrays,
without input texts. Canonical `evalhub_samples/sample_results.jsonl` contains IDs and
each record's fraction of correct native predictions across all classification
experiments. Their mean must match the existing `<task>.<split>.accuracy` metric at
MTEB's six-decimal disk precision before publishing. No new metric, benchmark,
classifier settings or experiment counts are introduced. The manifest identifies that
accuracy metric; `num_examples_evaluated` counts exported unique records in sample mode
(historical task-count behavior remains outside it).

To use supplied evaluation records (with or without sample export), stage
`<split>.jsonl` through the existing `test_data_ref` (normally `/test_data/test.jsonl`),
or set `parameters.data_dir`. An explicit directory overrides `/test_data`; null uses
the mount when present, and empty/invalid explicit paths fail. Exactly one matching
`<split>.jsonl` must exist anywhere beneath that directory; ambiguous, missing or
unreadable files fail. No separate staging opt-out is needed: omit
`test_data_ref`/`data_dir` to use native data.

Each record needs a unique nonempty string `sample_id`, the native text column (`text`
for EmotionClassification) and native label (`label`). Native `ClassLabel` features
require integer IDs in range, with the ID-to-name mapping included in errors. Other
supported scalar features require the native type and training-label domain. Booleans do
not substitute for integer IDs. Unknown encodings fail clearly. These checks cannot
detect a permutation of otherwise valid integer IDs; supplied labels must preserve the
native class mapping. The Python runner replaces only the selected evaluation split on
each MTEB load, retaining normal native training data and scoring. Empty, missing or
invalid staged data fails; it does not fall back to the upstream evaluation split.
`num_examples`, if set, then caps the staged split normally. Native training data/model
downloads still need connectivity or an already populated cache.

Samples, native predictions and reference labels are included in configured OCI and
MLflow exports. Opted-in export errors or missing references fail the evaluation. With
no export configured, local results remain on the filesystem; pod-local files are
ephemeral in Kubernetes. The runner uses a fresh per-job cache, so `overwrite_results:
false` also produces predictions. Missing native prediction output is an export failure;
changing the overwrite setting is not its prescribed remedy.

`main()` owns the single MLflow save for both sample modes, after evaluation and before
reporting success. Direct callers of `run_benchmark_job` must save
`adapter.mlflow_artifacts` synchronously using the same job spec before reporting
results; the retained files survive runner cleanup. SDK MLflow errors already emit
FAILED and are not reported a second time. A configured sample export returning no run
ID also fails. Sample artifacts occupy only the adapter-owned `evalhub_samples/`
directory, which is cleared on replay/opt-out; unrelated generic files in the local
results root are untouched. The API has no new top-level fields; these are free-form
parameters.
