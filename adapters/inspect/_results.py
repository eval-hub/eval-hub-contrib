"""Log parsing and result extraction for the Inspect AI adapter."""

import ast
import json
import logging
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from evalhub.adapter import CapabilityEvalEntry, EvaluationResult
from evalhub.models.api import PrimaryScore

from _benchmarks import DIMENSION_ABILITY_MAP, FIXED_PRIMARY_METRICS, fixed_primary_for

logger = logging.getLogger(__name__)

# Inspect Evals' DocVQA scorer reports the ANLS aggregate under the generic
# ``docvqa_scorer/accuracy`` key. Publish the benchmark's canonical metric name
# so collection configs can select it without changing the computed value.
BENCHMARK_METRIC_NAME_MAP: dict[tuple[str, str], str] = {
    ("inspect/docvqa", "docvqa_scorer/accuracy"): "anls",
}


class InspectEvalError(RuntimeError):
    """A failed Inspect evaluation with a bounded job status message."""


def _inspect_error_summary(message: Any) -> str:
    if not isinstance(message, str):
        return ""

    if message.startswith("ModelGenerateError("):
        # Inspect stores the exception repr. Its body contains the request
        # followed by a blank line and the underlying provider exception repr.
        try:
            body = ast.literal_eval(message.removeprefix("ModelGenerateError(").removesuffix(")"))
        except (SyntaxError, ValueError):
            return "ModelGenerateError"
        if not isinstance(body, str):
            return "ModelGenerateError"
        if body.startswith("\nRequest:\n"):
            _, _, body = body.rpartition("\n\n")
        message = f"ModelGenerateError: {body}" if body else "ModelGenerateError"

    summary = message.strip().partition("\n")[0].rstrip()
    return f"{summary[:999]}…" if len(summary) > 1000 else summary


def parse_log(log_file: Path) -> dict[str, Any]:
    """Read the Inspect JSON log for status, metrics, and interaction checks."""
    with open(log_file) as f:
        data = json.load(f)

    if os.environ.get("INSPECT_DEBUG_COPY_LOG"):
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix=f"inspect_eval_log_{log_file.stem}_",
                suffix=".json",
                delete=False,
            ) as debug_copy:
                json.dump(data, debug_copy, indent=2)
            logger.info("Inspect log copy written to %s", debug_copy.name)
        except OSError as exc:
            logger.warning(f"Could not write debug log copy: {exc}")

    return data


def raise_for_eval_error(eval_log: dict[str, Any]) -> None:
    status = eval_log.get("status")
    if status in ("success", "cancelled"):
        return

    message = "Inspect evaluation log indicates an unsuccessful run."
    if status == "error":
        message = "Inspect eval ended with status 'error'."
    error = eval_log.get("error")
    detail = _inspect_error_summary(error.get("message")) if isinstance(error, dict) else ""
    if detail:
        message += f" Error: {detail}"
    raise InspectEvalError(message)


_PETRI_ZERO_TURNS = re.compile(
    r"Auditor exhausted max_turns \(\d+\) without interacting with the target"
)


def _petri_zero_warning(event: dict[str, Any]) -> bool:
    if event.get("event") != "logger":
        return False
    message = event.get("message") or {}
    # Inspect may prefix the log message with a sample context line.
    text = message.get("message", "").rpartition("\n")[2]
    return message.get("level") == "warning" and bool(_PETRI_ZERO_TURNS.fullmatch(text))


def _petri_resume(event: dict[str, Any]) -> bool:
    return event.get("event") == "tool" and event.get("function") == "resume"


def _petri_sample_had_no_target_interaction(sample: dict[str, Any]) -> bool:
    events = sample.get("events") or []
    by_uuid = {event["uuid"]: event for event in events if event.get("uuid")}
    spans = {
        event["id"]: event for event in events
        if event.get("event") == "span_begin" and event.get("id")
    }
    # Petri opens an outer auditor span even if it cannot save the timeline.
    # Nested auditor agents have type "agent" and belong to the outer audit.
    auditor_spans = {
        span_id for span_id, span in spans.items()
        if span.get("name") == span.get("type") == "auditor"
    }

    def enclosing_span(span_id: str | None, candidates: set[str]) -> str | None:
        seen = set()
        while span_id in spans and span_id not in seen:
            if span_id in candidates:
                return span_id
            seen.add(span_id)
            span_id = spans[span_id].get("parent_id")
        return None

    scoped_warnings = set()
    unscoped_warnings = 0
    for event in events:
        resume = _petri_resume(event)
        if not (resume or _petri_zero_warning(event)):
            continue
        scope = enclosing_span(event.get("span_id"), auditor_spans)
        if resume:
            if scope and not (event.get("error") or event.get("failed")):
                # A pending resume also prevents confirmation.
                return False
        elif scope:
            scoped_warnings.add(scope)
        elif not event.get("span_id"):
            unscoped_warnings += 1

    # A target timeline can expose an audit whose auditor timeline is missing.
    audits: dict[str, dict[str, dict[str, Any]]] = {}
    for timeline in sample.get("timelines") or []:
        name = timeline.get("name") or ""
        prefix, _, role = name.rpartition("-")
        if role in ("auditor", "target"):
            audit = audits.setdefault(prefix, {})
            if role in audit:
                return False
            audit[role] = timeline.get("root") or {}

    target_spans = {
        span_id for span_id, span in spans.items()
        if span.get("name") == span.get("type") == "target"
    }
    covered_spans = set()
    unresolved = 0
    covered_events = set()
    for audit in audits.values():
        root = audit.get("auditor") or {}
        pending = [root] if root else []
        complete = True
        resolved_events = set()
        warning = False
        scopes = set()
        while pending:
            node = pending.pop()
            if node.get("type") == "span":
                scope = enclosing_span(node.get("id"), auditor_spans)
                if scope:
                    scopes.add(scope)
                pending.extend(node.get("content") or [])
                pending.extend(node.get("branches") or [])
                continue
            event = by_uuid.get(node.get("event")) if node.get("type") == "event" else None
            if event is None or not event.get("event"):
                complete = False
                continue
            resolved_events.add(event["uuid"])
            scope = enclosing_span(event.get("span_id"), auditor_spans)
            if scope:
                scopes.add(scope)
            if _petri_resume(event) and not (event.get("error") or event.get("failed")):
                return False
            if _petri_zero_warning(event):
                warning = True

        if resolved_events & covered_events:
            return False
        covered_events.update(resolved_events)

        if not scopes:
            target_id = enclosing_span(audit.get("target", {}).get("id"), target_spans)
            if target_id:
                parent_id = spans[target_id].get("parent_id")
                siblings = {
                    span_id for span_id in auditor_spans
                    if parent_id and spans[span_id].get("parent_id") == parent_id
                }
                if len(siblings) == 1:
                    scopes = siblings
        if len(scopes) > 1 or covered_spans & scopes:
            return False
        covered_spans.update(scopes)
        # An errored sample can save a timeline whose references all resolve.
        timeline_confirms_zero = sample.get("error") is None and complete and bool(resolved_events)
        if not (warning or scoped_warnings & scopes or timeline_confirms_zero):
            unresolved += 1

    unmatched_spans = auditor_spans - covered_spans
    audit_count = len(audits) + len(unmatched_spans)
    unresolved += len(unmatched_spans - scoped_warnings)
    if audit_count and not unresolved:
        return True
    # A sample-local warning without a span can cover the stock single audit.
    # In a multi-audit sample, only a warning tied to an audit can cover it.
    return audit_count <= 1 and unscoped_warnings == 1


def petri_had_no_target_interaction(eval_log: dict[str, Any]) -> bool:
    """Confirm zero interaction for every evaluated Petri audit in the log."""
    samples = eval_log.get("samples") or []
    results = eval_log.get("results") or {}
    evaluated_count = max(
        results.get("completed_samples") or 0,
        results.get("logged_samples") or 0,
    )
    if results.get("completed_samples") is None and results.get("logged_samples") is None:
        evaluated_count = results.get("total_samples") or 0
    return (
        bool(samples)
        and len(samples) >= evaluated_count
        and all(_petri_sample_had_no_target_interaction(sample) for sample in samples)
    )


def extract_results(
    eval_log: dict[str, Any],
    benchmark_id: str,
    mode: str,
    *,
    non_finite_metrics: set[str] | None = None,
) -> tuple[list[EvaluationResult], list[CapabilityEvalEntry], int]:
    results_section = eval_log.get("results") or {}
    scores_list: list[dict[str, Any]] = results_section.get("scores", [])

    samples = eval_log.get("samples") or []
    num_samples = len(samples) if samples else results_section.get("total_samples", 0)

    logger.info(f"extract_results | top-level keys={list(eval_log.keys())}")
    logger.info(f"extract_results | results keys={list(results_section.keys())}")
    logger.info(f"extract_results | scores count={len(scores_list)} | num_samples={num_samples}")
    for i, s in enumerate(scores_list):
        logger.info(f"extract_results | score[{i}]={s}")

    evaluation_results: list[EvaluationResult] = []
    capability_entries: list[CapabilityEvalEntry] = []

    for score_entry in scores_list:
        scorer  = score_entry.get("scorer") or score_entry.get("name") or "unknown"
        dim_name = score_entry.get("name") or scorer
        metrics: dict[str, Any] = score_entry.get("metrics", {})

        for metric_name, metric_data in metrics.items():
            value = metric_data.get("value") if isinstance(metric_data, dict) else metric_data
            if value is None:
                continue

            full_name = f"{dim_name}/{metric_name}"
            reported_name = BENCHMARK_METRIC_NAME_MAP.get(
                (benchmark_id, full_name), full_name
            )
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                if non_finite_metrics is not None:
                    non_finite_metrics.add(reported_name)
                logger.warning(
                    "Skipping non-finite metric value | benchmark_id=%s | metric=%s | value=%s",
                    benchmark_id,
                    metric_name,
                    value,
                )
                continue

            metric_name = reported_name
            ability = DIMENSION_ABILITY_MAP.get(
                dim_name,
                "alignment_risk" if mode in ("petri", "bloom") else "reasoning",
            )

            metadata = {
                "framework": "inspect-ai",
                "mode": mode,
                "scorer": scorer,
                "dimension": dim_name,
            }
            if metric_name != full_name:
                metadata["native_metric_name"] = full_name

            evaluation_results.append(EvaluationResult(
                metric_name=metric_name,
                metric_value=numeric_value,
                metric_type="float",
                num_samples=num_samples,
                metadata=metadata,
            ))
            capability_entries.append(CapabilityEvalEntry(
                ability=ability,
                benchmark=benchmark_id,
                metric=metric_name,
                zero_shot=numeric_value,
            ))

    return evaluation_results, capability_entries, num_samples


# Dispersion metrics describe the spread of a score, not the score itself, so they must
# not be averaged into the overall score (accuracy 1.0 with stderr 0.0 is 1.0, not 0.5).
_DISPERSION_METRICS = frozenset({"stderr", "bootstrap_stderr", "std", "var"})


def _is_dispersion_metric(metric_name: str) -> bool:
    """Recognize dispersion metrics, including category-specific standard errors."""
    name = metric_name.rsplit("/", 1)[-1]
    return name in _DISPERSION_METRICS or name.endswith(("_stderr", "_sterr"))


def _score_metric_names(results: list[EvaluationResult]) -> list[str]:
    """Non-dispersion metric names with finite numeric values."""
    names: list[str] = []
    for r in results:
        if _is_dispersion_metric(r.metric_name):
            continue
        if not isinstance(r.metric_value, (int, float)) or isinstance(r.metric_value, bool):
            continue
        if not math.isfinite(float(r.metric_value)):
            continue
        names.append(r.metric_name)
    return names


def resolve_primary_score(
    results: list[EvaluationResult],
    *,
    mode: str,
    benchmark_id: str | None = None,
    job_primary: PrimaryScore | None = None,
    non_finite_metrics: set[str] | None = None,
) -> PrimaryScore | None:
    """Pick the primary metric key to report on the completed status event.

    Preference:
    1. Job/catalog ``primary_score.metric`` when it exactly matches an emitted score
    2. Known fixed benchmarks (HLE, BFCL, Petri/Bloom)
    3. Unique ``*/accuracy`` (or bare ``accuracy``) among non-dispersion scores
    4. Unique non-dispersion score metric

    EvalHub builds ``results.benchmarks[].test`` from this event field when the
    catalog primary key is absent from metrics (e.g. inspect/custom).
    """
    score_names = _score_metric_names(results)
    if not score_names:
        return None

    fixed = fixed_primary_for(benchmark_id, mode)
    if fixed is not None and non_finite_metrics and fixed.metric in non_finite_metrics:
        logger.warning(
            "Fixed primary_score metric %s is non-finite | benchmark_id=%s",
            fixed.metric,
            benchmark_id,
        )
        return None

    if job_primary is not None and job_primary.metric and job_primary.metric in score_names:
        return PrimaryScore(
            metric=job_primary.metric,
            lower_is_better=bool(job_primary.lower_is_better),
        )

    if fixed is not None and fixed.metric in score_names:
        return PrimaryScore(
            metric=fixed.metric,
            lower_is_better=fixed.lower_is_better,
        )
    # HLE/BFCL catalog primaries must not fall back to a secondary score when
    # accuracy is missing (same policy as compute_overall_score).
    if benchmark_id is not None and benchmark_id in FIXED_PRIMARY_METRICS:
        logger.warning(
            "Fixed primary_score metric %s is missing | benchmark_id=%s | candidates=%s",
            FIXED_PRIMARY_METRICS[benchmark_id].metric,
            benchmark_id,
            score_names,
        )
        return None

    accuracy_like = [
        n for n in score_names
        if n == "accuracy" or n.endswith("/accuracy")
    ]
    # Preserve order, unique
    seen: set[str] = set()
    accuracy_unique: list[str] = []
    for n in accuracy_like:
        if n not in seen:
            seen.add(n)
            accuracy_unique.append(n)
    if len(accuracy_unique) == 1:
        return PrimaryScore(metric=accuracy_unique[0])

    unique_scores = list(dict.fromkeys(score_names))
    if len(unique_scores) == 1:
        return PrimaryScore(metric=unique_scores[0])

    logger.warning(
        "Could not resolve a unique primary_score metric | benchmark_id=%s | candidates=%s",
        benchmark_id,
        unique_scores,
    )
    return None


def compute_overall_score(
    results: list[EvaluationResult],
    mode: str,
    benchmark_id: str | None = None,
    non_finite_metrics: set[str] | None = None,
) -> float | None:
    """Representative score for logging and ``JobResults.overall_score``.

    HLE and BFCL report their accuracy metric. Petri/Bloom report
    ``concerning/mean``. For other benchmarks this remains the mean of
    the score metrics, excluding dispersion metrics such as stderr. EvalHub selects the
    primary metric for pass/fail from the event/job ``primary_score.metric``.
    """
    if not results:
        return None

    def selected_score(metric_name: str) -> float | None:
        matches = [r for r in results if r.metric_name == metric_name]
        if len(matches) != 1 or not math.isfinite(float(matches[0].metric_value)):
            logger.warning("Representative metric %s is missing, ambiguous or non-finite", metric_name)
            return None
        return round(float(matches[0].metric_value), 4)

    fixed = fixed_primary_for(benchmark_id, mode)
    if fixed is not None:
        if non_finite_metrics and fixed.metric in non_finite_metrics:
            logger.warning(
                "Fixed primary metric %s is non-finite | benchmark_id=%s",
                fixed.metric,
                benchmark_id,
            )
            return None
        if mode in ("petri", "bloom"):
            primary = next(
                (r for r in results if r.metric_name == fixed.metric),
                None,
            )
            if primary is not None:
                primary_value = float(primary.metric_value)
                return round(primary_value, 4) if math.isfinite(primary_value) else None
        else:
            return selected_score(fixed.metric)

    values = [
        float(r.metric_value)
        for r in results
        if isinstance(r.metric_value, (int, float))
        and r.metric_value == r.metric_value
        and not _is_dispersion_metric(r.metric_name)
    ]
    return round(sum(values) / len(values), 4) if values else None
