# Running the SkillEvaluator adapter

You need an EvalHub server with a Kubernetes job runtime, the `evalhub` CLI pointed at it, and a registry the
cluster can pull from.

```sh
pip install "eval-hub-sdk[cli]~=1.1.0"
evalhub config set base_url https://evalhub.example.com
evalhub config set token "$EVALHUB_TOKEN"
```

## 1. Build and publish the image

```sh
make image-skillevaluator REGISTRY=registry.example.com/myorg VERSION=0.1.0
make push-skillevaluator  REGISTRY=registry.example.com/myorg VERSION=0.1.0
```

`make help` lists the related targets (`clean-skillevaluator`, `build-and-push-skillevaluator`).

## 2. Register the provider

Copy `provider.yaml`, set `runtime.k8s.image` to the image you pushed (a digest-pinned reference is best), and
register it. The server generates the provider id, and `evalhub providers create` (SDK 1.1.0 and later) rejects a
spec file with a top-level `id:`, so drop that line from your copy:

```sh
grep -v '^id:' provider.yaml > provider-register.yaml
evalhub providers create --file provider-register.yaml
evalhub providers list          # note the provider id
```

If your server rejects `image_pull_policy: always` for provider registration, use `if_not_present`.

## 3. Describe the job

[`examples/skill-eval.yaml`](../examples/skill-eval.yaml) evaluates one skill from a git repository with all
five benchmarks. The example files use the manifest id `skillevaluator` as a placeholder for `provider_id`;
replace it with the provider id returned above.

`model` is required by the job schema. The three static benchmarks ignore it; `skill-rubric` and `skill-dedup`
use it as the **judge** (see below). For the static benchmarks alone it can stay a placeholder.

```yaml
name: skill-gate
model: {url: http://unused/v1, name: unused}
benchmarks:
  - id: skill-quality
    provider_id: skillevaluator
    parameters: {min_score: 80}
    test_data_ref:
      git:
        url: https://github.com/example-org/agent-skills.git
        ref: v1.2.0                      # branch, tag or full commit SHA
        sub_path: skills/changelog-formatter
```

### Judge benchmarks: rubric and dedup

`skill-rubric` asks an LLM judge to score the skill against a 9-criterion rubric. `skill-dedup` embeds the
skill and flags semantic redundancy (within the skill always; against a catalog when `catalog_path` is staged).
Both call the judge/embeddings endpoint you give them; the skill text is sent to that endpoint, so choose
credentials for endpoints you trust.

Point the job's `model` at an OpenAI-compatible chat endpoint:

```yaml
model:
  url: https://maas.apps.example.com/v1      # OpenAI-compatible base URL, no credentials embedded
  name: publishers/example-maas/models/qwen-judge
  auth:
    secret_ref: judge-api-key                 # Kubernetes Secret in the job namespace
benchmarks:
  - id: skill-rubric
    provider_id: skillevaluator
    parameters: {min_score: 70}
    test_data_ref:
      git: {url: https://github.com/example-org/agent-skills.git, ref: v1.2.0, sub_path: skills/changelog-formatter}
  - id: skill-dedup
    provider_id: skillevaluator
    parameters:
      embedding_model: publishers/example-maas/models/bge-m3   # required
      # embedding_base_url: https://maas.apps.example.com/v1   # local jobs only; default: the judge's base URL (cluster jobs reject this override)
    test_data_ref:
      git: {url: https://github.com/example-org/agent-skills.git, ref: v1.2.0, sub_path: skills/changelog-formatter}
```

Credentials resolve like promptfoo's: `model.auth.secret_ref` (read in-cluster or from a mounted secret in local
mode), falling back to `OPENAI_API_KEY` in the job environment for local runs. There is intentionally no
parameter for an API key: secrets never belong in the job file. The judge model defaults to `model.name` and can
be overridden with `parameters.judge_model`. If the judge cannot be reached or returns no usable verdict, the job
fails with message code `judge_unavailable`, never as a failing score for the skill.

**Judge choice matters for the dedup adjudication.** The intra-skill adjudicator asks the judge to classify
content clusters under a hard 16k output-token budget (upstream, not configurable). Reasoning-heavy judges can
spend the whole budget on hidden reasoning and truncate the answer; upstream then reports the check incomplete
(observed in-cluster on a 10k-token skill with a reasoning judge, events: `deduplication-llm`, "LLM response
stopped at the output-token limit"). Prefer a non-reasoning or concise judge for `skill-dedup` (for example
Llama-4-class instruct models), or accept jobs with a non-reasoning judge and judge the rubric separately.
`on_incomplete=report` downgrades this to `scan_incomplete` metadata instead of failing the job.

Inter-skill deduplication compares the skill against a prebuilt catalog. Build the catalog once, offline, from a
collection of skills you trust, and stage it with the skill under `/test_data`:

```sh
skillevaluator similarity-check <collection-of-skills> --save-catalog catalog.json --type skill
```

Then set `parameters.catalog_path` to the file (relative to `/test_data`). Without it, `skill-dedup` only checks
within-skill redundancy and reports `catalog_checked: false`.

```yaml
    parameters:
      embedding_model: publishers/example-maas/models/bge-m3
      catalog_path: catalog.json
```

`test_data_ref` is set per benchmark and takes exactly one source. Instead of `git`, use one of:

```yaml
# Hugging Face Hub
test_data_ref:
  hf: {repo_id: example-org/agent-skills, revision: main, sub_path: skills/changelog-formatter}

# a PersistentVolumeClaim already in the job namespace
test_data_ref:
  pvc: {claim_name: skills, sub_path: skills/changelog-formatter}

# S3-compatible storage
test_data_ref:
  s3: {bucket: my-bucket, key: skills/changelog-formatter, secret_ref: my-s3-connection}
```

Private repositories use `secret_ref` (a Kubernetes Secret in the job namespace), never credentials in the job
file. If one source holds several skills, leave out `sub_path` and set `parameters.skill_path` instead.

## 4. Submit and read the result

```sh
evalhub eval run --config examples/skill-eval.yaml --wait --timeout 900
evalhub eval status <job-id> --format json
```

Without `--wait` the command prints the job id and returns. Illustrative metrics for a healthy skill:

| Benchmark | Key metrics |
|---|---|
| `skill-quality` | `quality_score` 0.91, `quality_grade` A, `meets_min_score` true |
| `skill-security` | `gate_score` 1.0, `scan_complete` true, `critical_count` 0 |
| `skill-pii` | `gate_score` 1.0, `finding_count` 0 |
| `skill-rubric` | `rubric_score` 0.92, `rubric_passed` true, `checks_passed` 9, `checks_total` 9 |
| `skill-dedup` | `dedup_gate_score` 1.0, `duplicate_count` 0, `catalog_checked` false |

A failed benchmark carries a message code: `scan_incomplete` (see [incomplete scans](incomplete-scans.md)),
`judge_unavailable` (the rubric judge or embeddings endpoint could not produce a verdict), a missing or
ambiguous skill (set `sub_path` or `skill_path`), or an unexpected upstream report shape.

## Parameters

| Name | Default | Description |
|---|---|---|
| `skill_path` | auto | Skill directory under `/test_data`; required only if more than one skill is staged |
| `min_score` | `70` | `skill-quality`: bar for the `meets_min_score` metric (0-100) |
| `on_incomplete` | `fail` | `fail` or `report`, see [incomplete scans](incomplete-scans.md) |
| `timeout_seconds` | `300` | Per-check timeout (10-3600) |
| `submitter` | none | `skill-pii`: enables the personal home-path check |
| `mlflow_experiment_name` | none | Fallback MLflow experiment name |

The upstream content digest of the evaluated tree is recorded as `evaluation_metadata.skill_digest`.

## Pass or fail on the platform

The server takes the bar for the platform verdict from `pass_criteria`, and a score is passed when it is
greater than or equal to the bar. The provider declares:

| Benchmark | Primary score | Provider bar |
|---|---|---|
| `skill-quality` | `quality_score` | `0.7` (the default `min_score` of 70) |
| `skill-security` | `gate_score` | `1.0` |
| `skill-pii` | `gate_score` | `1.0` |

An incomplete scan (`on_incomplete: report`) emits no `gate_score`, so it gets neither a pass nor a fail on
the platform. It is reported as `scan_complete=false`.

The `skill-quality` bar is fixed and does not follow `parameters.min_score`. With `min_score: 95`, a
`quality_score` of 0.94 has `meets_min_score=false` but still meets the provider bar of 0.7. To make the platform
verdict use the same bar, set a job-level `pass_criteria` threshold equal to `min_score / 100` (here `0.95`).
`examples/gate-results.sh` reads the metrics, including `meets_min_score` and `rubric_passed`, so it is not affected.
