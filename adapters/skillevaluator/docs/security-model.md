# Security model

Skills are untrusted input.

- Nothing in the skill is executed by these benchmarks: Tier 1 is static analysis, and the judge benchmarks
  (`skill-rubric`, `skill-dedup`) only send the skill **text** to the judge/embeddings endpoint configured on
  the job. Skill code is never run.
- `skill-rubric` and `skill-dedup` call the judge/embeddings endpoint taken from the job (`model.url`,
  `model.auth.secret_ref`). The skill text is sent there. Choose endpoints whose data-handling rules you
  accept (an internal MaaS/EnMaaS gateway is a good default); deny other egress from the job pod. Static
  benchmarks keep working with no egress.
- The skill path is validated to stay inside `/test_data` (no `..`, no symlink escapes) and symlinked or hidden
  directories are not traversed during discovery. Every entry inside the skill tree is also checked: a file or
  directory symlink that resolves outside `/test_data` fails the job, because the scanners quote matched lines
  in their reports.
- The `skillevaluator` CLI runs by `subprocess` with a fixed argument list (no shell) and an allow-listed
  environment: job credentials and service-account variables are not forwarded.
- Finding text and matched lines quote skill content, so they are never put in metrics, logs or failure messages.
  Only counts and the scanner's own rule names are exposed; the full report is kept as the OCI artifact when
  `exports.oci` is set.
- Static benchmarks need no network access: `security-scan` runs with `--no-llm`, and Semgrep (not used by these
  benchmarks) is configured upstream with metrics off. Judge benchmarks need egress to the configured endpoints
  only. Deny all other egress from the job pod.
- No scanner is downloaded at run time. SkillEvaluator's `validate` command fetches a pinned Gitleaks for its
  code-integrity secrets scan, and fetches SkillSpector when none is configured. These benchmarks run
  `quality-check`, `security-scan --no-llm`, `pii-scan`, `rubric-eval` and the Tier 2 checks, with SkillSpector
  installed in the image, so nothing is fetched and the static benchmarks produce no `incomplete` result offline. `pii-scan` covers credentials in skill text; it is
  not a Gitleaks run. `test_real_cli_downloads_no_scanner_for_any_benchmark` fails if an upgrade changes this.
- The image runs read-only as a non-root user, including with an arbitrary UID.
- Credentials for private skill sources are referenced through `secret_ref`, never placed in the job request.

## What a pass does not mean

SkillSpector static analysis scored **0% malicious recall** on
[MaliciousSkillBench](https://arxiv.org/abs/2608.19901). A passing `skill-security` result means the static rules
found nothing, not that the skill is benign. Use it as one gate, alongside a malicious-skill benchmark.
