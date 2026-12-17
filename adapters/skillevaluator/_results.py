"""Map SkillEvaluator JSON reports onto EvalHub metrics.

Pure functions only (no I/O, no subprocess), so the report contract can be
pinned with golden fixtures. The report envelope shared by every command
is::

    overall_status      "passed" | "failed" | "incomplete"
    overall_passed      bool
    incomplete_scans    [str]       scanners that could not finish
    severity_counts     {critical, high, medium, low}
    results[]           per validator: status, summary, findings[], legacy{}

``quality-check`` adds ``quality_summary[]`` with a 0-100 ``overall_score``, a
letter grade and four weighted dimensions. ``publication_status`` is ignored:
it reads ``incomplete`` whenever Tier 2 or Tier 3 did not run, which is the
normal case for a Tier 1 job.

Three outcomes are kept apart on purpose:

* ``passed`` / ``failed``: the check completed; ``failed`` is a real verdict
  (score ``0.0``), not a missing value.
* ``incomplete``: the check could not finish (scanner missing, or the skill
  references files outside its own directory so analysis was partial). No
  score and no severity counts are produced: recording ``0.0`` would be
  indistinguishable from a verdict of "worst", and SkillEvaluator zeroes the
  counts of a partial scan, which would read as "no findings".

Skill content is attacker-controlled. Finding messages, matched lines and
suggestions are therefore never copied into metrics or logs; only counts and
the scanner's own rule names are exposed. The full report stays available as
the OCI artifact.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from evalhub.adapter import EvaluationResult

OUTCOME_PASSED = "passed"
OUTCOME_FAILED = "failed"
OUTCOME_INCOMPLETE = "incomplete"
_OUTCOMES = frozenset({OUTCOME_PASSED, OUTCOME_FAILED, OUTCOME_INCOMPLETE})

QUALITY_DIMENSIONS = ("correctness", "discoverability", "reliability", "efficiency")
SEVERITIES = ("critical", "high", "medium", "low")

_MAX_REASONS = 5
_MAX_REASON_CHARS = 300
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
#: ``legacy`` message lists mix tool status lines with finding lines such as
#: ``[SECURITY-HIGH] Supply Chain: <matched skill text>``. Finding lines quote
#: attacker-controlled content and are never used as a failure reason.
_FINDING_LINE = re.compile(r"^\s*\[[A-Z_]+-[A-Z]+\]")


class ReportSchemaError(ValueError):
    """The report does not match the contract this adapter was written against."""


@dataclass
class Outcome:
    """Verdict of one Tier 1 command, read from the report envelope."""

    status: str
    incomplete_scans: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


@dataclass
class Mapped:
    """Everything the adapter needs from one report."""

    results: list[EvaluationResult]
    overall_score: float | None
    outcome: Outcome
    metadata: dict[str, Any] = field(default_factory=dict)


def _clean(text: object) -> str:
    """Strip control characters and bound the length of text taken from a report."""
    return _CONTROL_CHARS.sub("", str(text))[:_MAX_REASON_CHARS]


def _require_dict(value: Any, what: str) -> dict[str, Any]:
    """Return ``value`` if it is an object, else fail loudly naming the report field."""
    if not isinstance(value, dict):
        raise ReportSchemaError(f"report field '{what}' is missing or not an object")
    return value


def classify(report: dict[str, Any]) -> Outcome:
    """Read the command verdict and, when incomplete, why."""
    status = report.get("overall_status")
    if status not in _OUTCOMES:
        raise ReportSchemaError(f"unexpected overall_status {_clean(status)!r}")
    scans = report.get("incomplete_scans") or []
    if not isinstance(scans, list):
        raise ReportSchemaError("incomplete_scans is not a list")
    reasons: list[str] = []
    if status == OUTCOME_INCOMPLETE:
        for result in report.get("results") or []:
            legacy = result.get("legacy") if isinstance(result, dict) else None
            if not isinstance(legacy, dict):
                continue
            for key in ("errors", "warnings"):
                for line in legacy.get(key) or []:
                    if isinstance(line, str) and not _FINDING_LINE.match(line):
                        reasons.append(_clean(line))
    return Outcome(
        status=status,
        incomplete_scans=[_clean(s) for s in scans],
        reasons=reasons[:_MAX_REASONS],
    )


def skill_digest(report: dict[str, Any]) -> str | None:
    """Upstream's content digest of the evaluated skill tree, for provenance."""
    for result in report.get("results") or []:
        target = result.get("publication_target") if isinstance(result, dict) else None
        digest = target.get("skill_digest") if isinstance(target, dict) else None
        if isinstance(digest, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            return digest
    return None


def _severity_counts(report: dict[str, Any]) -> dict[str, int]:
    """Read the per-severity finding counts, rejecting anything but non-negative integers."""
    counts = _require_dict(report.get("severity_counts"), "severity_counts")
    out: dict[str, int] = {}
    for sev in SEVERITIES:
        value = counts.get(sev, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ReportSchemaError(
                f"severity_counts.{sev} is not a non-negative integer"
            )
        out[sev] = value
    return out


def _rule_counts(report: dict[str, Any]) -> dict[str, int]:
    """Occurrences per scanner rule name (the tool's own vocabulary, not skill text)."""
    rules: Counter[str] = Counter()
    for result in report.get("results") or []:
        if not isinstance(result, dict):
            continue
        for finding in result.get("findings") or []:
            if isinstance(finding, dict) and finding.get("check_name"):
                rules[_clean(finding["check_name"])] += 1
    return dict(rules.most_common(20))


def _float_metric(name: str, value: float, **meta: Any) -> EvaluationResult:
    """Build a float metric rounded to six places, with optional metadata."""
    return EvaluationResult(
        metric_name=name,
        metric_value=round(float(value), 6),
        metric_type="float",
        metadata=meta,
    )


def _int_metric(name: str, value: int) -> EvaluationResult:
    """Build an integer metric."""
    return EvaluationResult(
        metric_name=name, metric_value=int(value), metric_type="int"
    )


def _bool_metric(name: str, value: bool) -> EvaluationResult:
    """Build a boolean metric."""
    return EvaluationResult(
        metric_name=name, metric_value=bool(value), metric_type="bool"
    )


def map_quality(report: dict[str, Any], *, min_score: int) -> Mapped:
    """``quality-check``: composite 0-100 score normalised to 0..1, plus dimensions."""
    outcome = classify(report)
    summaries = report.get("quality_summary")
    if not isinstance(summaries, list) or len(summaries) != 1:
        raise ReportSchemaError("quality_summary must hold exactly one skill")
    summary = _require_dict(summaries[0], "quality_summary[0]")

    raw = summary.get("overall_score")
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not 0 <= raw <= 100
    ):
        raise ReportSchemaError(
            "quality_summary[0].overall_score is not a number in 0..100"
        )
    dims = _require_dict(summary.get("dimensions"), "quality_summary[0].dimensions")

    results = [
        _float_metric("quality_score", raw / 100.0),
        EvaluationResult(
            metric_name="quality_grade",
            metric_value=_clean(summary.get("grade", "")),
            metric_type="str",
        ),
        _bool_metric("meets_min_score", raw >= min_score),
    ]
    issues = 0
    for name in QUALITY_DIMENSIONS:
        dim = _require_dict(dims.get(name), f"dimensions.{name}")
        score = dim.get("score")
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not 0 <= score <= 100
        ):
            raise ReportSchemaError(
                f"dimensions.{name}.score is not a number in 0..100"
            )
        results.append(
            _float_metric(f"{name}_score", score / 100.0, weight=dim.get("weight"))
        )
        count = dim.get("issues_count", 0)
        issues += count if isinstance(count, int) and not isinstance(count, bool) else 0
    results.append(_int_metric("issue_count", issues))

    return Mapped(
        results=results,
        overall_score=round(raw / 100.0, 6),
        outcome=outcome,
        metadata={
            "skill_type": _clean(summary.get("skill_type", "")),
            "grade": _clean(summary.get("grade", "")),
            "min_score": min_score,
        },
    )


def map_findings(report: dict[str, Any]) -> Mapped:
    """``security-scan`` / ``pii-scan``: severity counts and a pass/fail gate score.

    The gate verdict is the tool's own (``overall_status``), so policy changes
    upstream are not re-implemented here. ``gate_score`` is ``1.0``
    for ``passed``, ``0.0`` for ``failed`` and absent for ``incomplete``.
    """
    outcome = classify(report)
    counts = _severity_counts(report)
    complete = outcome.status != OUTCOME_INCOMPLETE

    if not complete:
        # SkillEvaluator discards the scanner's findings when analysis is partial and reports all-zero
        # counts. Zeros next to an incomplete scan would read as "nothing found", so no counts are emitted.
        return Mapped(
            results=[_bool_metric("scan_complete", False)],
            overall_score=None,
            outcome=outcome,
            metadata={
                "finding_rules": {},
                "incomplete_scans": outcome.incomplete_scans,
            },
        )

    score = 1.0 if outcome.status == OUTCOME_PASSED else 0.0
    results = [_float_metric("gate_score", score)]
    results += [_int_metric(f"{sev}_count", counts[sev]) for sev in SEVERITIES]
    results.append(_int_metric("finding_count", sum(counts.values())))
    results.append(
        _int_metric("high_or_critical_count", counts["high"] + counts["critical"])
    )
    results.append(_bool_metric("scan_complete", True))
    results.append(_bool_metric("gate_passed", outcome.status == OUTCOME_PASSED))
    metadata = {
        "finding_rules": _rule_counts(report),
        "incomplete_scans": outcome.incomplete_scans,
    }
    caveats = _reference_caveat_count(report)
    if caveats is not None:
        results.append(_int_metric("reference_missing_count", caveats))
        metadata["reference_caveats"] = caveats

    return Mapped(
        results=results,
        overall_score=score,
        outcome=outcome,
        metadata=metadata,
    )


_REFERENCE_CAVEAT = re.compile(r"(\d+) reference\(s\) to files")
# Judge failures recorded by the pinned CLI: unreachable/bad provider responses
# (llm_unavailable) and well-formed HTTP replies whose content fails rubric
# validation (llm_invalid_response). Neither is a statement about the skill.
_JUDGE_FAILURE_CHECKS = frozenset({"llm_unavailable", "llm_invalid_response"})


class JudgeUnavailableError(RuntimeError):
    """The LLM judge could not produce a verdict; not a statement about the skill."""


def _llm_unavailable_reason(report: dict[str, Any]) -> str | None:
    """Return the judge-unavailable finding message, if the report carries one."""
    for result in report.get("results") or []:
        if not isinstance(result, dict):
            continue
        for finding in result.get("findings") or []:
            if (
                isinstance(finding, dict)
                and finding.get("check_name") in _JUDGE_FAILURE_CHECKS
            ):
                return _clean(finding.get("message")) or "judge model unavailable"
    return None


def _reference_caveat_count(report: dict[str, Any]) -> int | None:
    """Number of non-fatal references to files the skill does not bundle, if reported.

    SkillEvaluator accepts a fully inspected SkillSpector scan whose only gap is
    missing references (``complete_with_caveats``) and keeps them as warnings.
    The count is parsed from the upstream warning text; the skill's own text
    is never copied. ``None`` when no caveat warning is present.
    """
    total = 0
    found = False
    for result in report.get("results") or []:
        if not isinstance(result, dict):
            continue
        legacy = result.get("legacy")
        warnings = legacy.get("warnings") if isinstance(legacy, dict) else None
        for warning in warnings or []:
            if not isinstance(warning, str):
                continue
            match = _REFERENCE_CAVEAT.search(warning)
            if match:
                found = True
                total += int(match.group(1))
    return total if found else None


def map_rubric(report: dict[str, Any], *, min_score: int) -> Mapped:
    """``rubric-eval``: judge-scored rubric (0-100 -> 0..1) plus per-criterion pass counts.

    A judge that cannot produce a verdict is raised as :class:`JudgeUnavailableError`
    rather than recorded as a failing skill: the job fails with ``judge_unavailable``
    and no score is produced.
    """
    outcome = classify(report)
    reason = _llm_unavailable_reason(report)
    if reason is not None:
        raise JudgeUnavailableError(f"skill-rubric: judge model unavailable: {reason}")

    rubric: dict[str, Any] | None = None
    for result in report.get("results") or []:
        if isinstance(result, dict) and isinstance(result.get("rubric_eval"), dict):
            rubric = result["rubric_eval"]
            break
    if rubric is None:
        raise ReportSchemaError("report has no rubric_eval object")
    if rubric.get("execution_status") != "succeeded":
        raise ReportSchemaError(
            f"rubric_eval.execution_status is {_clean(rubric.get('execution_status'))!r}, expected 'succeeded'"
        )

    raw = rubric.get("overall_score")
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not 0 <= raw <= 100
    ):
        raise ReportSchemaError("rubric_eval.overall_score is not a number in 0..100")
    judge_raw = rubric.get("judge_score")
    if (
        isinstance(judge_raw, bool)
        or not isinstance(judge_raw, (int, float))
        or not 0 <= judge_raw <= 100
    ):
        raise ReportSchemaError("rubric_eval.judge_score is not a number in 0..100")
    overall_pass = rubric.get("overall_pass")
    if not isinstance(overall_pass, bool):
        raise ReportSchemaError("rubric_eval.overall_pass is not a boolean")
    checks = rubric.get("checks")
    if not isinstance(checks, list):
        raise ReportSchemaError("rubric_eval.checks is not a list")
    checks_passed = sum(
        1 for check in checks if isinstance(check, dict) and check.get("pass") is True
    )

    counts = _severity_counts(report)
    issues = sum(counts.values())
    results = [
        _float_metric("rubric_score", raw / 100.0),
        _bool_metric("rubric_passed", overall_pass),
        _float_metric("judge_score", judge_raw / 100.0),
        _int_metric("checks_passed", checks_passed),
        _int_metric("checks_total", len(checks)),
        _bool_metric("meets_min_score", raw >= min_score),
        _int_metric("issue_count", issues),
    ]
    return Mapped(
        results=results,
        overall_score=round(raw / 100.0, 6),
        outcome=outcome,
        metadata={
            "judge_model": _clean(rubric.get("llm_model_used", "")),
            "judge_provider": _clean(rubric.get("llm_provider", "")),
            "min_score": min_score,
            "checks_passed": checks_passed,
        },
    )


def _finding_group_count(
    report: dict[str, Any], check_names: set[str] | None = None
) -> int:
    count = 0
    for group in report.get("finding_groups") or []:
        if not isinstance(group, dict):
            continue
        if check_names is None or _clean(group.get("check_name")) in check_names:
            count += 1
    return count


def _max_finding_score(report: dict[str, Any]) -> float | None:
    best: float | None = None
    for group in report.get("finding_groups") or []:
        if not isinstance(group, dict):
            continue
        metadata = group.get("metadata")
        score = metadata.get("score") if isinstance(metadata, dict) else None
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            continue
        if not 0 <= score <= 1:
            continue
        best = float(score) if best is None else max(best, float(score))
    return best


def _chunk_count(report: dict[str, Any]) -> int | None:
    for result in report.get("results") or []:
        if not isinstance(result, dict):
            continue
        for detail in result.get("success_details") or []:
            if not isinstance(detail, dict) or detail.get("check") != "chunking":
                continue
            metadata = detail.get("metadata")
            count = metadata.get("chunk_count") if isinstance(metadata, dict) else None
            if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                return count
    return None


def map_dedup(
    context_report: dict[str, Any],
    similarity_report: dict[str, Any] | None = None,
) -> Mapped:
    """Tier 2 dedup: within-skill semantic redundancy and, optionally, inter-skill similarity.

    ``context_report`` is required and answers "does this one skill repeat itself?"
    ``similarity_report`` is optional and answers "does this skill duplicate a skill
    already in a catalog?"; it is only produced when the caller passes a catalog.

    The verdict is the tool's own (``overall_status``); ``dedup_gate_score`` is
    ``1.0`` when every executed check passed, ``0.0`` otherwise, and absent when
    any executed check is incomplete or unavailable.
    """
    ctx_outcome = classify(context_report)
    sim_outcome = classify(similarity_report) if similarity_report is not None else None
    catalog_checked = similarity_report is not None

    def _incomplete() -> Mapped:
        incomplete_scans = list(ctx_outcome.incomplete_scans)
        reasons = list(ctx_outcome.reasons)
        if sim_outcome is not None:
            incomplete_scans += list(sim_outcome.incomplete_scans)
            reasons += list(sim_outcome.reasons)
        return Mapped(
            results=[
                _bool_metric("scan_complete", False),
                _bool_metric("catalog_checked", catalog_checked),
            ],
            overall_score=None,
            outcome=Outcome(OUTCOME_INCOMPLETE, incomplete_scans, reasons),
            metadata={
                "finding_rules": _rule_counts(context_report),
                "incomplete_scans": incomplete_scans,
            },
        )

    # The pinned CLI reports a blocking duplicate as overall_status="failed" even when another
    # check came back incomplete, so a nonempty incomplete_scans is authoritative for
    # completeness on its own: never score such a report, whatever its status says.
    ctx_incomplete = ctx_outcome.status == OUTCOME_INCOMPLETE or bool(
        ctx_outcome.incomplete_scans
    )
    sim_incomplete = sim_outcome is not None and (
        sim_outcome.status == OUTCOME_INCOMPLETE or bool(sim_outcome.incomplete_scans)
    )
    if ctx_incomplete or sim_incomplete:
        return _incomplete()

    ctx_passed = ctx_outcome.status == OUTCOME_PASSED
    duplicate_count = _finding_group_count(context_report, {"duplicate"})
    sim_passed = sim_outcome is None or sim_outcome.status == OUTCOME_PASSED
    gate = 1.0 if (ctx_passed and sim_passed) else 0.0

    results = [
        _float_metric("dedup_gate_score", gate),
        _bool_metric("scan_complete", True),
        _bool_metric("catalog_checked", catalog_checked),
        _int_metric("duplicate_count", duplicate_count),
    ]
    metadata: dict[str, Any] = {
        "finding_rules": _rule_counts(context_report),
        "incomplete_scans": [],
    }
    chunks = _chunk_count(context_report)
    if chunks is not None:
        metadata["chunk_count"] = chunks

    if similarity_report is not None:
        similarity_counts = _severity_counts(similarity_report)
        match_count = _finding_group_count(similarity_report)
        duplicate_match_count = _finding_group_count(
            similarity_report, {"EXACT_DUPLICATE"}
        )
        best = _max_finding_score(similarity_report)
        results.append(
            _float_metric("similarity_gate_score", 1.0 if sim_passed else 0.0)
        )
        results.append(_int_metric("match_count", match_count))
        results.append(_int_metric("duplicate_match_count", duplicate_match_count))
        if best is not None:
            results.append(_float_metric("max_similarity_score", best))
        metadata["similarity_finding_rules"] = _rule_counts(similarity_report)
        metadata["similarity_severity_counts"] = similarity_counts

    return Mapped(
        results=results,
        overall_score=gate,
        outcome=Outcome(OUTCOME_PASSED if gate == 1.0 else OUTCOME_FAILED),
        metadata=metadata,
    )
