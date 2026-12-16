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
    """A failed evaluation reported in an Inspect log."""


def parse_log(log_file: Path) -> dict[str, Any]:
    """Read the Inspect JSON log for status, metrics, and interaction checks."""
    with open(log_file) as f:
        data = json.load(f)

    if os.environ.get("INSPECT_DEBUG_COPY_LOG"):
        debug_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix=f"inspect_eval_log_{log_file.stem}_",
                suffix=".json",
                delete=False,
            ) as debug_copy:
                debug_path = Path(debug_copy.name)
                json.dump(data, debug_copy, indent=2)
        except OSError as exc:
            logger.warning("Could not write debug log copy: %s", exc)
            if debug_path is not None:
                try:
                    debug_path.unlink(missing_ok=True)
                except OSError as cleanup_exc:
                    logger.warning(
                        "Could not remove incomplete debug log copy %s: %s",
                        debug_path,
                        cleanup_exc,
                    )
        else:
            logger.info("Inspect log copy written to %s", debug_path)

    return data


def raise_for_eval_error(eval_log: dict[str, Any]) -> None:
    status = eval_log.get("status")
    if status in ("success", "cancelled"):
        return

    message = "Inspect evaluation log indicates an unsuccessful run."
    if status == "error":
        message = "Inspect eval ended with status 'error'."
    error = eval_log.get("error")
    detail = error.get("message") if isinstance(error, dict) else None
    if isinstance(detail, str) and detail:
        # Inspect drops provider_message when serializing ModelGenerateError.
        # Its string argument contains the request, a blank line, then repr(provider_error).
        # Decode the outer string first so escaped newlines inside the request stay escaped.
        if detail.startswith("ModelGenerateError(") and detail.endswith(")"):
            try:
                body = ast.literal_eval(detail[len("ModelGenerateError("):-1])
            except (SyntaxError, ValueError):
                body = None
            if isinstance(body, str) and body.startswith("\nRequest:\n"):
                _, separator, provider_error = body.rpartition("\n\n")
                if separator and provider_error:
                    detail = provider_error.replace(r"\n", " ")
        message += " Error: " + " ".join(detail.splitlines())
    raise InspectEvalError(message)


_PETRI_MAX_TURNS_WARNING = re.compile(
    r"Auditor exhausted max_turns \(\d+\) without interacting with the target"
)


def has_petri_max_turns_warning(eval_log: dict[str, Any]) -> bool:
    """Look for Petri's max_turns warning in any sample's log messages."""
    for sample in eval_log.get("samples") or []:
        if not isinstance(sample, dict):
            continue
        for event in sample.get("events") or []:
            if not isinstance(event, dict) or event.get("event") != "logger":
                continue
            payload = event.get("message")
            if not isinstance(payload, dict):
                continue
            message = payload.get("message")
            if isinstance(message, str) and _PETRI_MAX_TURNS_WARNING.search(message):
                return True
    return False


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
