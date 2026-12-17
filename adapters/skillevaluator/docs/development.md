# Development

## Layout

| File | Role |
|---|---|
| `main.py` | `SkillEvaluatorAdapter`: validates parameters, runs the CLI, reports status, builds the cards |
| `_runner.py` | Runs the CLI by subprocess with an allow-listed environment; never logs its output |
| `_results.py` | Pure mapping from the CLI's JSON report to metrics and an outcome |
| `_skill_source.py` | Finds the skill under `/test_data` and keeps it inside that directory |
| `examples/` | Example job file and the CI gate script |

## Implementation notes

- SkillEvaluator documents a CLI and a versioned JSON report, not a Python API, so the adapter drives the CLI and
  parses the report. An unexpected report shape fails the job loudly instead of producing a plausible score.
- `skill-rubric` and `skill-dedup` need the `skillevaluator[tier2]` extra (openai, anthropic, litellm) in the
  image; Tier 1 benchmarks still never call the network. The judge is the job's model by default; an unavailable
  judge fails the job with `judge_unavailable` and never with a failing score.
- `skill-dedup` runs `context-optimization-check` always and adds `similarity-check --type skill --catalog` only
  when `parameters.catalog_path` stages a prebuilt catalog file inside `/test_data` (build it offline with
  `skillevaluator similarity-check <collection> --save-catalog <file>`).
- SkillSpector is not published on PyPI, and SkillEvaluator is only published there for some releases. Both are
  installed from a pinned release commit into their own virtualenv in the image
  (`requirements-skillevaluator.txt`, `requirements-skillspector.txt`), so the two are pinned the same way and
  neither dependency stack constrains the adapter's. `git` exists only in the build stage.
- Tier 1 `publication_status` is ignored: upstream reports `incomplete` whenever Tier 2 or Tier 3 did not run,
  which is the normal case here.
- The EvalHub `target_type` enum has no skill/artifact value; the provider declares `agent` and receives the
  skill through `test_data_ref`.

## Tests

```sh
make test-skillevaluator        # offline: stubbed CLIs replay golden reports (tests/fixtures/reports)
make test-skillevaluator-live   # real pinned CLIs; needs git and network; guards the report contract
```

The offline suite stubs the CLI with a per-subcommand router (`stub_cli_router` in `conftest.py`): each
invocation is answered with the matching golden report and appended to a log the tests assert on. The live suite
runs the real pinned CLIs against the benign fixture skill, a generated malicious skill (never committed), and,
when `SKILL_EVAL_LLM_*` / `SKILL_EVAL_EMBEDDING_MODEL` are set, the LLM-backed benchmarks. The gate script test
needs `jq` and is skipped without it. The golden reports are real CLI output with finding text redacted and
paths normalised.

CI also enforces lint (`ruff==0.17.4`) and docstring coverage of at least 80% (`interrogate`, tests included).

## Upgrading SkillEvaluator or SkillSpector

1. Change the commit in `requirements-skillevaluator.txt` / `requirements-skillspector.txt` (and the SkillSpector
   version SkillEvaluator documents).
2. Run `make test-skillevaluator-live`. A schema change fails here first. The download guard only detects a
   Gitleaks or SkillSpector download that lands in the paths it checks under `HOME` (`.local/share/skillevaluator`
   and files named `*gitleaks*`), and it runs with network access, so it does not prove the job pod (which has no
   egress) can run offline.
   To check that, build the image and run each benchmark with the network disabled, a read-only root and a skill
   mounted at `/test_data`. Run it from the repository root and write the report to a host directory, because the
   container is disposable. `security-scan` takes `--no-llm`. Exit code 1 means either a failed gate or an
   incomplete scan, and any other non-zero code means the tool itself failed, so read `overall_status` from the
   report rather than relying on the exit code:

   ```sh
   out="$(mktemp -d)" && chmod 0777 "$out"
   docker run --rm --network=none --read-only --tmpfs /tmp -e HOME=/tmp -w /tmp \
     -v "$PWD/adapters/skillevaluator/tests/fixtures/skills/good-skill:/test_data/skill:ro" \
     -v "$out:/out" \
     -e SKILLEVALUATOR_SKILLSPECTOR_PATH=/opt/skillspector/bin/skillspector \
     --entrypoint /opt/skillevaluator/bin/skillevaluator IMAGE \
     security-scan --no-llm /test_data/skill -r json -o /out
   jq -r .overall_status "$out"/*.json    # must print "passed"
   ```

   Accept only `passed` for this clean fixture. `incomplete` means the scanner could not run offline, which is
   exactly what this check exists to catch, and `failed` on a clean skill is also a regression.
3. If the report shape changed, regenerate `tests/fixtures/reports/*.json` from real output (redact `message`,
   `line_content`, `suggestion`, `[CATEGORY-SEVERITY]` lines and `metadata.reasoning`; normalise paths) and
   update `_results.py`.
4. Re-run the container checks in `.github/workflows/test-skillevaluator.yml`.

## Roadmap

- ~~**LLM stages**~~ done in 0.2.0: `rubric-eval` (judge on any OpenAI-compatible endpoint via the job model)
  and Tier 2 deduplication (`skill-dedup`, embeddings endpoint parameter).
- ~~**Parse SkillSpector coverage**~~ done in 0.2.0 by bumping the SkillEvaluator pin to v1.4.0: a scan whose
  bundle is fully inspected and whose only gap is references to files the skill does not bundle is accepted
  with a warning instead of failing (`complete_with_caveats`). The adapter surfaces the count as
  `reference_missing_count`. Genuinely partial scans (parse limits, missing scanners) still fail with
  `scan_incomplete`.
- **Tier 3 live evaluation** (`skillevaluator-live`, separate provider): with/without-skill agent runs, five
  dimensions, Skill Lift, pass@k. Needs a sandbox that works in a pod (upstream's default is Docker).
- **Code integrity checks** (Semgrep, Gitleaks, Bandit) as a separate benchmark.
- An evaluation collection pairing this adapter with a malicious-skill benchmark.
