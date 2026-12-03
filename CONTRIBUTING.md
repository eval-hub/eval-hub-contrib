# Contributing

This repository contains community-contributed adapters that integrate evaluation frameworks with [eval-hub](https://github.com/eval-hub/eval-hub). Each adapter implements the `FrameworkAdapter` pattern from the evalhub-sdk.

## Adding an adapter

1. Create a new directory under `adapters/` named after the framework (e.g. `adapters/my-framework/`)
2. Add a `provider.yaml` describing the provider — CI will reject new adapters without one (see [Provider definition](#provider-definition-provideryaml) below)
3. Implement `main.py` using the `FrameworkAdapter` pattern from evalhub-sdk
4. Add a `Containerfile` and `requirements.txt`
5. Add build/push targets to the root `Makefile`
6. Document the adapter in its own `README.md`

## Provider definition (`provider.yaml`)

Every adapter directory **must** contain a `provider.yaml`. CI checks for its presence and validates that it is well-formed YAML on every pull request that adds a new adapter.

The file describes the provider to eval-hub: its identity, runtime resource requirements, and the benchmarks it exposes. The top-level fields are:

| Field | Required | Description |
|---|---|---|
| `id` | ✓ | Unique identifier used in API calls (e.g. `mteb`) |
| `name` | ✓ | Human-readable display name |
| `description` | ✓ | Short description of what the adapter evaluates |
| `type` | ✓ | `builtin` for community adapters |
| `runtime.k8s.image` | ✓ | Container image for Kubernetes jobs |
| `runtime.k8s.entrypoint` | ✓ | Command to run inside the container |
| `runtime.k8s.cpu_request` / `memory_request` | ✓ | Kubernetes resource requests |
| `runtime.k8s.cpu_limit` / `memory_limit` | ✓ | Kubernetes resource limits |
| `benchmarks` | ✓ | List of benchmark definitions (id, name, description, category, metrics, tags) |
| `parameters` | — | Optional list of configurable parameters with types and defaults |

See [`adapters/mteb/provider.yaml`](adapters/mteb/provider.yaml) and [`adapters/clear/provider.yaml`](adapters/clear/provider.yaml) for complete, annotated examples.

## Building adapters

```sh
# Build a specific adapter
make image-lighteval
make image-guidellm

# Build all adapters
make images

# Push to a registry
make push-lighteval REGISTRY=quay.io/your-org VERSION=v1.0.0
make push-guidellm REGISTRY=quay.io/your-org VERSION=v1.0.0
```

## Annotating metric result types (`metrics_schema`)

Every adapter should declare the type of each metric it submits by passing a `metrics_schema` list to `JobResults`. This tells the eval-hub UI how to render comparisons between runs without relying on shape-based inference.

### ResultType values

| Value | When to use |
|---|---|
| `ResultType.NUMERIC` | Scalar float or int (accuracy, F1, perplexity, latency, etc.) — the default |
| `ResultType.CATEGORICAL` | Distribution over discrete labels (e.g. per-class accuracy, pass/fail counts) |
| `ResultType.ARRAY_ORDERED` | Ordered list where position matters (ranked results, top-K lists) |
| `ResultType.ARRAY_UNORDERED` | Unordered set of values (multi-label predictions, tag sets) |
| `ResultType.TIME_SERIES` | Sequence of values over time or load (latency over request rate) |

### How to annotate

Import `MetricSchema` and `ResultType` from the SDK, build a `metrics_schema` list alongside your `EvaluationResult` list, then pass it to `JobResults`:

```python
from evalhub.models import EvaluationResult, JobResults, MetricSchema, ResultType

evaluation_results = []
metrics_schema = []

for metric_name, metric_value in my_results.items():
    evaluation_results.append(
        EvaluationResult(metric_name=metric_name, metric_value=metric_value)
    )
    metrics_schema.append(
        MetricSchema(name=metric_name, type=ResultType.NUMERIC)
    )

job_results = JobResults(
    results=evaluation_results,
    metrics_schema=metrics_schema,
    ...
)
```

### Choosing the right type

- **All aggregated scores are floats?** Use `ResultType.NUMERIC` for all metrics. This covers the majority of adapters (lm-eval, lighteval, GuideLLM, MTEB, etc.).
- **Raw per-attempt data is pass/fail but you aggregate to a rate?** The submission is still `NUMERIC`. If you want to surface the categorical distribution, restructure the result to emit per-label counts as separate metrics with `ResultType.CATEGORICAL`.
- **Not sure?** Default to `ResultType.NUMERIC`. The field can be updated when the adapter is extended.

### Reference implementation

See [`adapters/lighteval/main.py`](adapters/lighteval/main.py) for a working example. The relevant section is in `_extract_evaluation_results()`, which builds `metrics_schema` alongside `evaluation_results` and returns both.

## End-to-end checks (k8s-tests)

The `test-<adapter>.yml` workflows run an adapter's unit tests, with the framework calls monkeypatched: they prove the plumbing, not that the built image works when EvalHub submits a job. The
[`k8s-tests`](https://github.com/trustyai-explainability/k8s-tests) harness covers that gap. It clones `trustyai-service-operator` at `main`, builds the module and workload operator images, creates a Kind cluster, deploys the operators and EvalHub, builds the adapter's image from this checkout with the adapter's own `Containerfile`, loads it onto the node, and submits the real benchmark the adapter's section covers.

That whole stack is expensive, so it runs **only for the adapters a pull request changes**, decided from the changed paths under `adapters/`. Which adapters have a section, and how each one is reached, is the `COVERAGE` table in
[`.github/scripts/k8s_tests_adapters.py`](.github/scripts/k8s_tests_adapters.py). A pull request that changes an adapter with no entry runs nothing and gets a notice on the run page saying so, so a gap is visible rather than silently passing.

### Adding end-to-end coverage for an adapter

1. Land the adapter's section in `k8s-tests` (its `tests/evalhub/` directory, plus a section name and an image setting).
2. Add one line to `COVERAGE` in `.github/scripts/k8s_tests_adapters.py` naming that section and image flag.
3. Bump `K8S_TESTS_REF` in `.github/workflows/k8s-tests.yml` to the commit that carries the section.

ATIF is the worked example: `adapters/atif/**` triggers `k8s-tests test --section adapters-atif`, which deploys MLflow and a stub judge and asserts the manifest, provenance, digest and version-range behaviour.

MTEB is the second: `adapters/mteb/**` triggers `k8s-tests test --section adapters-mteb`, which submits one task from the `mteb_sts` preset to a model the adapter loads itself and asserts the scores it reported. It is the section that needs egress to the Hugging Face Hub for the model and the dataset, and whose image is the largest of the two.

### Running the same check locally

```sh
k8s-tests --adapters atif --atif-img localhost/community-atif:dev up   # build + load, no registry
k8s-tests test --section adapters-atif                                 # reads that image back
k8s-tests --adapters mteb --mteb-img localhost/community-mteb:dev up
k8s-tests test --adapter-mteb                                          # the same as --section adapters-mteb
```

See the `k8s-tests` README for the prerequisites (`kind`, `kubectl`, `podman` or `docker`, `uv`) and the other sections.

## Commit messages

This project uses [Conventional Commits](https://www.conventionalcommits.org). All commit messages must follow the format:

```
<type>(<scope>): <subject>
```

**Common types:** `feat`, `fix`, `docs`, `chore`, `refactor`, `test`, `ci`

**Examples:**

```
feat(lighteval): add support for custom task configuration
fix(guidellm): handle connection timeout on benchmark run
docs: update adapter development guide
chore: bump dependencies
```

PRs targeting `main` will fail CI if any commit message does not follow this format.

If you have [pre-commit](https://pre-commit.com) installed, commit messages are also checked locally:

```sh
pre-commit install --hook-type commit-msg
```
