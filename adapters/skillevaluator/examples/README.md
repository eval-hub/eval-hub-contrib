# Examples

Everything here is illustrative or runnable as-is against a real EvalHub server.
Nothing in `examples/` is used by the test suite or the built image.

| File | What it shows |
|---|---|
| `skill-eval.yaml` | One job running **all five benchmarks** — the three deterministic Tier 1 checks and both LLM-backed ones (`skill-rubric`, `skill-dedup`) |
| `skill/SKILL.md` | A minimal, well-formed sample skill you can stage through `test_data_ref` and evaluate |
| `build-catalog.sh` | How to build the prebuilt dedup catalog used by `parameters.catalog_path` |
| `gate-results.sh` | A CI gate over `evalhub eval run --format json` output; fails closed on any benchmark failure or incomplete scan |

## Walkthrough: all capabilities in one job

```sh
# 1. Build and register the provider (once per cluster)
make image-skillevaluator REGISTRY=registry.example.com/myorg VERSION=0.2.0
grep -v '^id:' provider.yaml > /tmp/provider-register.yaml   # the server assigns the id
evalhub providers create --file /tmp/provider-register.yaml

# 2. Edit examples/skill-eval.yaml: point provider_id at the id from step 1,
#    set the git url/ref/sub_path (or s3/hf/pvc), and set the judge model
#    + a secret_ref for its API key.
evalhub eval run --config examples/skill-eval.yaml --wait
```

Expected metrics (healthy skill): `quality_score`, `gate_score` (security/pii), `rubric_score`,
`dedup_gate_score`, plus `reference_missing_count` when a skill points at files it does not bundle
(the scan still passes — that is the v1.4.0 `complete_with_caveats` acceptance, not a hidden gap).

## Inter-skill deduplication: the catalog flow

`skill-dedup` always checks **within-skill** redundancy. To also check **against a catalog of skills
you trust**:

```sh
# 1. Build the catalog once, offline, from a collection of skills
#    (duplicates inside the collection are findings, but the catalog is still written)
examples/build-catalog.sh <collection-dir> catalog.json

# 2. Stage catalog.json alongside the skill (same test_data_ref; both live under /test_data)
#    and reference it:
#      parameters:
#        catalog_path: catalog.json
```

The EvalHub job never builds catalogs; it only reads the file (must stay inside `/test_data`).
This lets CI answer "does this new skill duplicate something we already ship?".

## Judge and embeddings notes

- **Static benchmarks** (`skill-quality`, `skill-security`, `skill-pii`) make no network calls and ignore
  `model`. Run them in clusters with no egress.
- **LLM-backed benchmarks** call only the endpoints configured on the job: the judge (`model.url` /
  `model.name` / `model.auth.secret_ref`) and, for `skill-dedup`, the embeddings endpoint (defaults to
  the judge's base URL; override with `embedding_base_url` in local jobs only; cluster jobs reject
  the override because the runtime sidecar-routes only `model.url`). Skill **text** is sent to those endpoints.
  Point them at endpoints whose data policy you accept (internal MaaS/EnMaaS is a good default) and
  deny other egress.
- **Judge choice matters.** The intra-skill adjudicator runs under a hard 16k output-token budget
  (upstream, not configurable). Reasoning-heavy judges can exhaust it on large skills and the check
  comes back incomplete (`scan_incomplete` with default `on_incomplete=fail`). A concise
  non-reasoning judge avoids this. See `docs/running.md` for details.
- A judge that cannot produce a verdict fails the job with message code `judge_unavailable`;
  it never scores the skill.

## Gating CI on results

`gate-results.sh` treats any non-completed benchmark, failed `gate_score`/`dedup_gate_score`,
`meets_min_score=false`, `rubric_passed=false` (judge verdict) or incomplete scan as a failure. `ALLOW_INCOMPLETE=1` downgrades incomplete
to a warning; use only if a missing scan is acceptable. See `docs/ci-pipelines.md`.

## Verifying the sample skill locally

```sh
export SKILLEVALUATOR_BIN=/path/to/.venv-skillevaluator/bin/skillevaluator
export SKILLEVALUATOR_SKILLSPECTOR_PATH=/path/to/.venv-skillspector/bin/skillspector
mkdir -p /tmp/catalog-src
cp -r examples/skill /tmp/catalog-src/changelog-formatter
examples/build-catalog.sh /tmp/catalog-src /tmp/catalog.json
$SKILLEVALUATOR_BIN quality-check examples/skill -r json -o /tmp/report
```
