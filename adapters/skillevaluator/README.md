# SkillEvaluator adapter

Evaluation of **agent skills** (a directory containing `SKILL.md`, per the
[Agent Skills specification](https://agentskills.io/)) with
[NVIDIA SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator)
([docs](https://docs.nvidia.com/skills/skillevaluator)), Apache-2.0 and Experimental upstream.

## Do these benchmarks execute the skill? No.

**No part of this adapter executes skill code, imports it, spawns it or installs its dependencies — at any
point, in any benchmark.** The skill is staged read-only at `/test_data`; everything the adapter does is
read and analyse files:

- **Tier 1 (`skill-quality`, `skill-security`, `skill-pii`)** — static analysis only. AST traversal, regex,
  YARA signatures and pattern rules. SkillSpector itself never executes the scanned skill. These checks
  require no network access and no model; they produce deterministic reports.
- **`skill-rubric`** — sends the skill's *text* to the judge endpoint you configure (an LLM). The judge reads
  and rates the content; it never runs it. No tools are given to the judge.
- **`skill-dedup`** — chunks and embeds the skill text against the configured embeddings endpoint, and sends
  candidate-duplicate clusters to the judge for adjudication. Again, nothing is executed.
- The image runs as UID 1001 (any arbitrary UID works), with a read-only root filesystem and a read-only
  skill mount. Finding text is never put into metrics, logs or failure messages; only counts and severity/rule
  names are exposed (the full report is available as the OCI artifact when `exports.oci` is set).

Two honest caveats, because "not executed" is often misread:

1. **The skill text does leave the pod**, but only in the two LLM-backed benchmarks, and only to the endpoints
   you configure on the job (`model.url` judge, and for dedup the embeddings endpoint). Tier 1 keeps
   everything in-cluster and needs no egress at all. The skill's code is never executed anywhere, but for
   `skill-dedup`, text from the skill's `.py` files (module docstrings and function/class signatures, not
   implementation bodies) and `.sh` files (function bodies and comment blocks) is chunked and sent to the
   configured embeddings endpoint. Only text is ever sent, to your chosen endpoint.
2. **Not executing does not mean safe.** A skill can be dangerous when an agent installs and runs it — that is
   the threat this adapter helps you gate (`skill-security` plus a malicious-skill benchmark such as
   MaliciousSkillBench). Running the skill for real belongs to a future, separate Tier 3 sandboxed provider
   (`skillevaluator-live`), not to these benchmarks.

## Benchmarks

All five benchmarks share the same mechanics: the adapter shells out to the pinned `skillevaluator` CLI,
parses its versioned JSON report and maps it onto metrics. An unexpected report shape fails the job loudly
instead of producing a plausible score. The provider verdict is upstream's (`overall_status`); the adapter
never re-implements gate logic.

### `skill-quality` — deterministic static scoring

Upstream `quality-check`. A composite 0-100 quality score weighted across four dimensions:
correctness (35%), discoverability (25%), reliability (25%), efficiency (15%), with an A-F grade.
The check adapts to the skill's shape (script-based, lib-based, resource-based, guide-only or hybrid).

- Metrics: `quality_score` (0-100 mapped to 0..1), `quality_grade`, `meets_min_score`,
  `correctness_score`, `discoverability_score`, `reliability_score`, `efficiency_score`, `issue_count`.
- Passes at `quality_score >= 0.7` (the default `min_score` 70; the provider threshold is fixed — set a
  job-level pass_criteria for a custom bar).
- No model, no network. Never executes the skill.

### `skill-security` — static security scan

Upstream `security-scan --no-llm`, which runs **SkillSpector** over the skill (23 analyzers: prompt injection,
data exfiltration, supply chain fetch-and-run, credential access, tool misuse, memory poisoning, SSRF, …;
static patterns, behavioral AST and taint tracking, MCP checks and YARA signatures).

- Metrics: `gate_score` (1.0 = scan completed with no blocking findings, else 0.0), `gate_passed`,
  per-severity counts (`critical/high/medium/low_count`), `finding_count`, `high_or_critical_count`,
  `scan_complete`, and `reference_missing_count` (references to files the skill bundles not, when the bundle
  is fully inspected — SkillSpector ≥2.13.4 `complete_with_caveats`, accepted as a warning since SkillEvaluator
  v1.4.0; the scan still passes).
- A pass is **not** proof a skill is benign: SkillSpector static analysis scored 0% malicious recall on
  [MaliciousSkillBench](https://arxiv.org/abs/2608.19901). Use it as a gate, not a guarantee.
- If analysis is genuinely partial (parse limits, unreadable files), the scan is `incomplete`, not zero
  findings: no gate_score, no counts; the job fails with `scan_incomplete` unless `parameters.on_incomplete`
  is `report`. See [incomplete scans](docs/incomplete-scans.md).
- No model, no network. Never executes the skill.

### `skill-pii` — regex scan for personal data

Upstream `pii-scan`. Regex detection of: personal paths, emails, phone numbers, SSNs, card numbers, API keys,
private keys, JWTs, webhooks, public IPs and crypto wallet addresses.

- Metrics: `gate_score` (1.0 = no blocking findings), `gate_passed`, severity counts, `finding_count`,
  `high_or_critical_count`, `scan_complete`.
- The personal home-path check only runs when `parameters.submitter` is set.
- Passes at `gate_score >= 1.0`.
- No model, no network. Never executes the skill.

### `skill-rubric` — LLM-as-judge quality rubric

Upstream `rubric-eval`. An LLM judge (the job's `model`, by default) rates the skill against a 9-criterion
rubric: description clarity, instruction clarity, example quality, documentation completeness, scope
definition, professional tone, trigger simulation, workflow completeness, error handling quality. Importance
weights high=3 / medium=2 / low=1; a criterion passes at its judge score ≥7; aggregation is the
importance-weighted mean; `requires_all_criteria_pass` governs the overall verdict.

- Metrics: `rubric_score` (judge 0-100 mapped to 0..1), `rubric_passed`, `judge_score`, `checks_passed`,
  `checks_total`, `meets_min_score`, `issue_count`.
- The verdict comes from the judge; `min_score` only drives `meets_min_score`.
- **Requires a judge endpoint** (`model.url` + `model.auth.secret_ref`, or `judge_model` to override
  `model.name`). If the judge cannot produce a verdict, the job fails with message code `judge_unavailable`
  — never as a failing score for the skill.
- **Skill text is sent to the judge.** Nothing executes; the judge only reads and scores content.
- Passes when the judge's verdict is pass (`rubric_passed`); the verdict does not depend on
  `rubric_score`. The provider declares a server-side pass criterion of `rubric_score >= 0.7` on the
  primary score, and `min_score` (default 70) only drives `meets_min_score`. The CI gate
  (`examples/gate-results.sh`) fails the build when `rubric_passed` is false.

### `skill-dedup` — semantic redundancy detection

Upstream Tier 2 deduplication, two layers:

1. **Within-skill** (always runs): `context-optimization-check` chunks the skill, embeds each chunk,
   clusters near-duplicates, and asks the judge to adjudicate each cluster ("is this the same guidance
   repeated?"). Catches skills that say the same thing in three sections.
2. **Inter-skill** (optional): `similarity-check --catalog <file> --type skill` embeds the skill and compares
   it against a **prebuilt catalog** of skills you trust (built offline with `build-catalog.sh` /
   `similarity-check --save-catalog`, staged with the skill, referenced via `parameters.catalog_path`).
   Catches "this new skill duplicates one we already ship".

- Metrics: `dedup_gate_score` (1.0 = no duplicates found by any executed check), `scan_complete`,
  `catalog_checked` (false when no catalog was staged), `duplicate_count` (within-skill clusters);
  with a catalog: `similarity_gate_score`, `duplicate_match_count`, `match_count`, `max_similarity_score`.
- Requires `parameters.embedding_model` (e.g. `bge-m3` on MaaS/EnMaaS). Embeddings default to the judge's
  base URL (`embedding_base_url` to override, local jobs only; cluster jobs reject
  the override because the runtime sidecar-routes only `model.url`).
- **Skill text is sent to the embeddings and judge endpoints.** Nothing executes.
- Judge choice matters: the intra-skill adjudicator runs under a hard 16k output-token budget upstream.
  Reasoning-heavy judges can exhaust it on large skills, yielding an `incomplete` check (job fails with
  `scan_incomplete` unless `on_incomplete` is `report`). Prefer a concise non-reasoning judge; see
  [running](docs/running.md).

## Supplying the skill

The skill is staged read-only at `/test_data` through `test_data_ref`. The adapter targets RHOAI 3.6 and later,
where `git`, `hf`, `s3` and `pvc` are all supported, and never fetches anything itself. Exactly one skill is
expected; if the staged material holds several, set `parameters.skill_path` (relative to `/test_data`).

`skill-rubric` and `skill-dedup` additionally require the job's `model` to point at an
OpenAI-compatible judge endpoint (`model.url` base URL, `model.name` judge model,
`model.auth.secret_ref` or `OPENAI_API_KEY` for the API key), and `skill-dedup` requires
`parameters.embedding_model`. Inter-skill dedup compares against a prebuilt catalog staged with the skill
(`parameters.catalog_path`). See [running](docs/running.md#judge-benchmarks-rubric-and-dedup).

## Quick start

```sh
make image-skillevaluator push-skillevaluator REGISTRY=registry.example.com/myorg VERSION=0.2.0
grep -v '^id:' adapters/skillevaluator/provider.yaml > provider-register.yaml  # the server assigns the id
evalhub providers create --file provider-register.yaml
evalhub eval run --config adapters/skillevaluator/examples/skill-eval.yaml --wait
```

For a full walkthrough with a sample skill and the catalog flow, see
[examples/README.md](examples/README.md).

## Documentation

| Topic | Page |
|---|---|
| Worked examples: full job, sample skill, catalog builder, CI gate | [examples/README.md](examples/README.md) |
| Build, register, job files, sources, results, parameters | [docs/running.md](docs/running.md) |
| CI pipelines with the `evalhub` CLI, gating on results | [docs/ci-pipelines.md](docs/ci-pipelines.md) |
| `on_incomplete` and partial scans | [docs/incomplete-scans.md](docs/incomplete-scans.md) |
| Threat model and what a pass means | [docs/security-model.md](docs/security-model.md) |
| Layout, tests, upgrading, roadmap | [docs/development.md](docs/development.md) |
