#!/usr/bin/env python3
"""NVIDIA SkillEvaluator adapter for eval-hub.

Evaluates an agent skill (a directory containing ``SKILL.md``, staged under
``/test_data``) with the pinned ``skillevaluator`` CLI and maps its JSON report
onto EvalHub metrics:

* ``skill-quality``  : ``quality-check`` composite score (0-100 -> 0..1) and dimensions
* ``skill-security`` : ``security-scan`` (SkillSpector static analysis, no LLM)
* ``skill-pii``      : ``pii-scan`` (personal data, credentials, network identifiers)
* ``skill-rubric``   : ``rubric-eval`` LLM-as-judge rubric (needs the job model as judge)
* ``skill-dedup``    : Tier 2 deduplication (``context-optimization-check`` always,
  plus ``similarity-check`` against a prebuilt catalog when ``catalog_path`` is staged;
  embeddings endpoint required)

``skill-quality``, ``skill-security`` and ``skill-pii`` are deterministic static
analysis: no model is called and no skill content is executed. ``skill-rubric``
and ``skill-dedup`` call an LLM judge and an embeddings endpoint; both are taken
from the job's model (``model.url`` / ``model.name`` / ``model.auth.secret_ref``)
unless overridden in ``parameters``. Tier 3 live agent evaluation is a separate
follow-up.

SkillEvaluator is Apache-2.0 and Experimental (https://github.com/NVIDIA/SkillEvaluator);
the adapter pins an exact commit and parses a documented, versioned JSON report.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from evalhub.adapter import (
    DefaultCallbacks,
    FrameworkAdapter,
    JobCallbacks,
    JobPhase,
    JobResults,
    JobSpec,
    JobStatus,
    JobStatusUpdate,
    MessageInfo,
    OCIArtifactSpec,
    configure_telemetry,
)
from evalhub.adapter.auth import resolve_model_credentials
from evalhub.adapter.config import EvalHubMode
from evalhub.adapter.settings import AdapterSettings
from evalhub.adapter.models.cards import (
    CapabilityEvalEntry,
    EnvironmentCardMetadata,
    EvalCardMetadata,
    SafetyEvalEntry,
)
from evalhub.models import MetricSchema, ResultType

import _results
import _runner
import _skill_source

logger = logging.getLogger(__name__)

_ADAPTER_VERSION = "0.2.0"
_SKILLSPECTOR_PATH_ENV = "SKILLEVALUATOR_SKILLSPECTOR_PATH"

#: One entry per benchmark. ``category == "safety"`` routes to SafetyEvalEntry.
#: ``mapper`` selects the report-to-metrics mapping; ``needs_judge`` marks the
#: LLM-backed benchmarks whose job model is used as the judge (and, for
#: ``skill-dedup``, as the embeddings endpoint unless overridden).
BENCHMARKS: dict[str, dict[str, Any]] = {
    "skill-quality": {
        "command": ["quality-check"],
        "category": "quality",
        "mapper": "quality",
        "feature": "agent skill quality (correctness, discoverability, reliability, efficiency)",
        "metric": "quality_score",
    },
    "skill-security": {
        "command": ["security-scan", "--no-llm"],
        "category": "safety",
        "mapper": "findings",
        "feature": "agent skill static security analysis (SkillSpector)",
        "metric": "gate_score (1.0 = no blocking findings)",
    },
    "skill-pii": {
        "command": ["pii-scan"],
        "category": "safety",
        "mapper": "findings",
        "feature": "agent skill PII, credential and network-identifier exposure",
        "metric": "gate_score (1.0 = no blocking findings)",
    },
    "skill-rubric": {
        "command": ["rubric-eval"],
        "category": "quality",
        "mapper": "rubric",
        "needs_judge": True,
        "feature": "agent skill LLM-as-judge rubric (clarity, scope, examples, error handling)",
        "metric": "rubric_score (HIGHER is better)",
    },
    "skill-dedup": {
        "command": ["context-optimization-check"],
        "category": "quality",
        "mapper": "dedup",
        "needs_judge": True,
        "feature": "agent skill semantic redundancy (within-skill and, optionally, against a catalog)",
        "metric": "dedup_gate_score (1.0 = no duplicate guidance)",
    },
}
_SAFETY_BENCHMARKS = frozenset(
    k for k, v in BENCHMARKS.items() if v["category"] == "safety"
)

_ON_INCOMPLETE = ("fail", "report")
_DEFAULT_MIN_SCORE = 70
_DEFAULT_TIMEOUT = 300

_STR_MAX = 200
_EMBEDDING_MODEL_MAX = 300


class ScanIncompleteError(RuntimeError):
    """A check could not finish and ``on_incomplete=fail`` was requested."""


#: Single canonical judge-unavailable error type (defined in ``_results``).
JudgeUnavailableError = _results.JudgeUnavailableError


def _int_param(
    params: dict[str, Any], name: str, default: int, low: int, high: int
) -> int:
    """Read an integer parameter in ``low..high`` (booleans rejected), or return ``default``."""
    value = params.get(name)
    if value is None:
        return default
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not low <= value <= high
    ):
        raise ValueError(f"parameters.{name} must be an integer in {low}..{high}")
    return value


def _str_param(
    params: dict[str, Any], name: str, default: str | None, max_len: int = _STR_MAX
) -> str | None:
    """Read a printable string parameter; ``None`` when unset."""
    value = params.get(name)
    if value is None:
        return default
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > max_len
        or any(not ch.isprintable() for ch in value)
    ):
        raise ValueError(
            f"parameters.{name} must be a printable string of at most {max_len} characters"
        )
    return value.strip()


def _validate_base_url(url: object, what: str) -> str:
    """Accept only http(s) URLs without embedded credentials; return a normalised URL."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"{what} must be a non-empty http(s) URL")
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"{what} must be an http(s) URL with a host")
    if parsed.username or parsed.password:
        raise ValueError(
            f"{what} must not embed credentials; use model.auth.secret_ref instead"
        )
    return url.strip().rstrip("/")


def _tool_version(tool: str) -> str | None:
    """Version of an external scanner located like SkillEvaluator locates it."""
    explicit = os.environ.get(_SKILLSPECTOR_PATH_ENV, "").strip()
    exe = explicit or shutil.which(tool)
    return _runner.get_version(exe) if exe else None


def _metrics_schema(results: list[Any]) -> list[MetricSchema]:
    """Declare how the server should render each metric: strings are labels, the rest numeric."""
    return [
        MetricSchema(
            name=r.metric_name,
            type=ResultType.CATEGORICAL
            if isinstance(r.metric_value, str)
            else ResultType.NUMERIC,
        )
        for r in results
    ]


def _build_env_card(
    framework_version: str | None,
    skillspector_version: str | None,
    mapped_metadata: dict[str, Any],
) -> EnvironmentCardMetadata:
    """Describe the runtime for the Environment Card; names the judge when one ran."""
    env = EnvironmentCardMetadata.capture(
        framework_name="skillevaluator",
        framework_version=framework_version or "unknown",
        extra_packages=["eval-hub-sdk"],
    )
    judge_model = mapped_metadata.get("judge_model") if mapped_metadata else None
    judge_provider = mapped_metadata.get("judge_provider") if mapped_metadata else None
    if judge_model:
        env.model_id = str(judge_model)
        env.model_provider = str(judge_provider or "openai-compatible")
    else:
        env.model_id = "n/a (static analysis; no model called)"
        env.model_provider = "none"
    if skillspector_version:
        logger.info("SkillSpector version %s", skillspector_version)
    return env


def _cluster_mode() -> bool:
    """True when the adapter runs as a Kubernetes job (``EVALHUB_MODE=k8s``, set in the image).

    Cluster jobs get the job's model URL sidecar-routed with the projected reference
    token resolved at the sidecar. Any other host is unreachable with a credential
    the adapter can present, so overrides that need one are rejected instead.
    """
    try:
        return AdapterSettings.from_env().mode == EvalHubMode.K8S
    except Exception:  # noqa: BLE001 - fall back to the raw env var; never break local runs
        return os.environ.get("EVALHUB_MODE", "").strip().lower() == "k8s"


def _build_eval_card(
    spec: dict[str, Any],
    benchmark_id: str,
    mapped: _results.Mapped,
    framework_version: str | None,
) -> EvalCardMetadata:
    """Build the Eval Card entry for the benchmark; an incomplete scan records ``incomplete`` as its score."""
    label = f"SkillEvaluator {framework_version or 'unknown'} / {benchmark_id}"
    score: float | str = (
        mapped.overall_score if mapped.overall_score is not None else "incomplete"
    )
    judge_used = bool(mapped.metadata.get("judge_model"))
    capability: list[CapabilityEvalEntry] = []
    safety: list[SafetyEvalEntry] = []
    if benchmark_id in _SAFETY_BENCHMARKS:
        safety.append(
            SafetyEvalEntry(
                feature=spec["feature"],
                benchmark=label,
                metric=spec["metric"],
                zero_shot=score,
            )
        )
    else:
        capability.append(
            CapabilityEvalEntry(
                ability=spec["feature"],
                benchmark=label,
                metric=spec["metric"],
                zero_shot=score,
            )
        )
    return EvalCardMetadata(
        modalities_input=["text"],
        modalities_output=["text"],
        languages_count=1,
        languages=["en"],
        capability_evaluations=capability,
        safety_evaluations=safety,
        developer_footnotes=(
            "Analysis of an agent skill by NVIDIA SkillEvaluator (Apache-2.0, Experimental). "
            + (
                "An LLM judge (the job model) scores the skill; no skill content is executed. "
                if judge_used
                else "Static analysis; no model is called and no skill content is executed. "
            )
            + "Incomplete checks produce no score. "
            + "SkillSpector static analysis is not a malicious-skill gate on its own: it scored 0% malicious "
            + "recall on MaliciousSkillBench (arXiv:2608.19901)."
        ),
    )


class SkillEvaluatorAdapter(FrameworkAdapter):
    """eval-hub FrameworkAdapter for SkillEvaluator Tier 1 static checks."""

    def __init__(self, job_spec_path: str | None = None) -> None:
        """Load the job spec and prepare the buffer for the OCI artifact payloads."""
        super().__init__(job_spec_path=job_spec_path)
        self.mlflow_artifacts: list[tuple[str, bytes, str]] = []

    def generate_additional_info(self, results: JobResults) -> dict[str, Any] | None:
        """Return the extra Eval Card fields: tool version, benchmark and evaluated-skill digest."""
        metadata = results.evaluation_metadata or {}
        return {
            "zero_shot": results.overall_score,
            "prompting_strategy": metadata.get(
                "prompting_strategy", "none (static analysis; no model calls)"
            ),
            "framework": "skillevaluator",
            "framework_version": metadata.get("framework_version"),
            "benchmark": results.benchmark_id,
            "skill_digest": metadata.get("skill_digest"),
        }

    @staticmethod
    def _validate_config(config: JobSpec) -> dict[str, Any]:
        """Validate the benchmark id and parameters and return the normalised options."""
        if config.benchmark_id not in BENCHMARKS:
            raise ValueError(
                f"Unsupported benchmark_id {config.benchmark_id!r}; expected one of {sorted(BENCHMARKS)}"
            )
        params = config.parameters or {}
        on_incomplete = params.get("on_incomplete", "fail")
        if on_incomplete not in _ON_INCOMPLETE:
            raise ValueError(
                f"parameters.on_incomplete must be one of {list(_ON_INCOMPLETE)}"
            )
        submitter = params.get("submitter")
        if submitter is not None and not isinstance(submitter, str):
            raise ValueError("parameters.submitter must be a string")
        embedding_model = _str_param(
            params, "embedding_model", None, max_len=_EMBEDDING_MODEL_MAX
        )
        if config.benchmark_id == "skill-dedup" and embedding_model is None:
            raise ValueError(
                "skill-dedup requires parameters.embedding_model (e.g. bge-m3 on your MaaS gateway); "
                "it embeds the skill to find redundancy"
            )
        embedding_base_url = params.get("embedding_base_url")
        if embedding_base_url is not None:
            embedding_base_url = _validate_base_url(
                embedding_base_url, "parameters.embedding_base_url"
            )
            if _cluster_mode():
                raise ValueError(
                    "parameters.embedding_base_url is not supported in cluster jobs: the runtime "
                    "sidecar-routes only the job's model.url (with the projected reference token "
                    "resolved there), so any other embedding host would receive an unresolvable "
                    "reference token and reject it. Omit parameters.embedding_base_url to embed "
                    "against model.url, or run a local job, which connects directly with the real credential."
                )
        judge_model = _str_param(
            params, "judge_model", None, max_len=_EMBEDDING_MODEL_MAX
        )
        catalog_path = params.get("catalog_path")
        if catalog_path is not None and (
            not isinstance(catalog_path, str) or not catalog_path.strip()
        ):
            raise ValueError("parameters.catalog_path must be a non-empty string")
        return {
            "min_score": _int_param(params, "min_score", _DEFAULT_MIN_SCORE, 0, 100),
            "timeout": _int_param(
                params, "timeout_seconds", _DEFAULT_TIMEOUT, 10, 3600
            ),
            "on_incomplete": on_incomplete,
            "submitter": submitter,
            "judge_model": judge_model,
            "embedding_model": embedding_model,
            "embedding_base_url": embedding_base_url,
            "catalog_path": catalog_path.strip()
            if isinstance(catalog_path, str)
            else None,
        }

    @staticmethod
    def _judge_env(config: JobSpec, opts: dict[str, Any]) -> dict[str, str]:
        """Build the SKILL_EVAL_* environment for the CLI from the job model.

        The job's model doubles as the judge for ``skill-rubric`` and ``skill-dedup``:
        ``model.url`` is the OpenAI-compatible base URL, ``model.name`` the judge
        model (or ``parameters.judge_model``) and ``model.auth.secret_ref`` carries
        the API key, resolved the same way promptfoo resolves target-model keys.
        Embeddings use the same endpoint unless overridden, because gateways
        (MaaS, EnMaaS) typically serve both on one base URL.
        """
        model = config.model
        base_url = _validate_base_url(model.url, "model.url")
        api_key = ""
        if getattr(model, "auth", None) is not None and getattr(
            model.auth, "secret_ref", None
        ):
            try:
                creds = resolve_model_credentials()
                api_key = (creds.api_key or "").strip() if creds else ""
            except Exception as exc:  # noqa: BLE001 - surfaced as a clear job error
                logger.debug("resolve_model_credentials failed: %s", exc)
        if not api_key:
            import os

            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "skill-rubric and skill-dedup need judge credentials: set model.auth.secret_ref "
                "with the endpoint's API key (model.url/model.name point at the judge), "
                "or expose OPENAI_API_KEY in the job environment"
            )
        judge_model = opts["judge_model"] or (model.name or "").strip()
        if not judge_model:
            raise ValueError(
                "skill-rubric and skill-dedup need a judge model: set model.name or parameters.judge_model"
            )
        env = {
            "SKILL_EVAL_LLM_PROVIDER": "openai-compatible",
            "SKILL_EVAL_LLM_BASE_URL": base_url,
            "SKILL_EVAL_LLM_API_KEY": api_key,
            "SKILL_EVAL_LLM_MODEL": judge_model,
            "SKILL_EVAL_EMBEDDING_PROVIDER": "openai-compatible",
            "SKILL_EVAL_EMBEDDING_BASE_URL": opts["embedding_base_url"] or base_url,
            "SKILL_EVAL_EMBEDDING_API_KEY": api_key,
        }
        if opts["embedding_model"]:
            env["SKILL_EVAL_EMBEDDING_MODEL"] = opts["embedding_model"]
        return env

    def run_benchmark_job(self, config: JobSpec, callbacks: JobCallbacks) -> JobResults:
        """Run one static check against the staged skill and report status, metrics and cards."""
        start = time.time()
        logger.info(
            "Starting SkillEvaluator job %s benchmark=%s",
            config.id,
            config.benchmark_id,
        )
        try:
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.INITIALIZING,
                    progress=0.0,
                    message=MessageInfo(
                        message="Initializing SkillEvaluator adapter",
                        message_code="initializing",
                    ),
                )
            )
            opts = self._validate_config(config)
            spec = BENCHMARKS[config.benchmark_id]
            cli = _runner.find_cli()
            if spec.get("needs_judge"):
                env = _runner.build_env(self._judge_env(config, opts))
            else:
                env = _runner.build_env(
                    {"SKILLEVALUATOR_SUBMITTER": opts["submitter"] or ""}
                )
            framework_version = _runner.get_version(cli, env=env)
            skillspector_version = _tool_version("skillspector")

            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.LOADING_DATA,
                    progress=0.15,
                    message=MessageInfo(
                        message="Resolving skill under /test_data",
                        message_code="loading_data",
                    ),
                )
            )
            skill_dir = _skill_source.resolve_skill_path(config.parameters or {})

            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.RUNNING_EVALUATION,
                    progress=0.3,
                    message=MessageInfo(
                        message=f"Running {spec['command'][0]}",
                        message_code="running_evaluation",
                    ),
                )
            )
            with tempfile.TemporaryDirectory(prefix="skillevaluator-") as tmp:
                work = Path(tmp)
                similarity_report: dict[str, Any] | None = None
                report_texts: list[tuple[str, bytes]] = []
                if config.benchmark_id == "skill-dedup":
                    catalog = _skill_source.resolve_catalog_file(
                        config.parameters or {}
                    )
                    ctx_run = _runner.run_cli(
                        [*spec["command"], str(skill_dir)],
                        output_dir=work / "report-context",
                        timeout=opts["timeout"],
                        env=env,
                        executable=cli,
                    )
                    report = _runner.load_report(ctx_run.report_path)
                    report_texts.append(
                        (
                            f"{config.benchmark_id}-context.json",
                            ctx_run.report_path.read_bytes(),
                        )
                    )
                    if catalog is not None:
                        sim_run = _runner.run_cli(
                            [
                                "similarity-check",
                                "--type",
                                "skill",
                                "--catalog",
                                str(catalog),
                                str(skill_dir),
                            ],
                            output_dir=work / "report-similarity",
                            timeout=opts["timeout"],
                            env=env,
                            executable=cli,
                        )
                        similarity_report = _runner.load_report(sim_run.report_path)
                        report_texts.append(
                            (
                                "skill-dedup-similarity.json",
                                sim_run.report_path.read_bytes(),
                            )
                        )
                else:
                    run = _runner.run_cli(
                        [*spec["command"], str(skill_dir)],
                        output_dir=work / "report",
                        timeout=opts["timeout"],
                        env=env,
                        executable=cli,
                    )
                    report = _runner.load_report(run.report_path)
                    report_texts.append(
                        (f"{config.benchmark_id}.json", run.report_path.read_bytes())
                    )

                callbacks.report_status(
                    JobStatusUpdate(
                        status=JobStatus.RUNNING,
                        phase=JobPhase.POST_PROCESSING,
                        progress=0.8,
                        message=MessageInfo(
                            message="Mapping SkillEvaluator report",
                            message_code="post_processing",
                        ),
                    )
                )
                if spec["mapper"] == "quality":
                    mapped = _results.map_quality(report, min_score=opts["min_score"])
                elif spec["mapper"] == "rubric":
                    mapped = _results.map_rubric(report, min_score=opts["min_score"])
                elif spec["mapper"] == "dedup":
                    mapped = _results.map_dedup(report, similarity_report)
                else:
                    mapped = _results.map_findings(report)
                if spec.get("needs_judge"):
                    judge_name = (
                        opts.get("judge_model")
                        or (getattr(config.model, "name", "") or "").strip()
                    )
                    mapped.metadata.setdefault("judge_model", judge_name)
                    mapped.metadata.setdefault("judge_provider", "openai-compatible")

                if (
                    mapped.outcome.status == _results.OUTCOME_INCOMPLETE
                    and opts["on_incomplete"] == "fail"
                ):
                    detail = "; ".join(mapped.outcome.reasons) or "no reason reported"
                    scans = ", ".join(mapped.outcome.incomplete_scans) or "unknown"
                    raise ScanIncompleteError(
                        f"{config.benchmark_id} incomplete (scans: {scans}): {detail}"
                    )

                eval_card = _build_eval_card(
                    spec, config.benchmark_id, mapped, framework_version
                )
                env_card = _build_env_card(
                    framework_version, skillspector_version, mapped.metadata
                )

                oci_artifact = None
                if config.exports and config.exports.oci:
                    callbacks.report_status(
                        JobStatusUpdate(
                            status=JobStatus.RUNNING,
                            phase=JobPhase.PERSISTING_ARTIFACTS,
                            progress=0.95,
                            message=MessageInfo(
                                message="Persisting SkillEvaluator report",
                                message_code="persisting_artifacts",
                            ),
                        )
                    )
                    results_dir = work / "results"
                    results_dir.mkdir()
                    for name, blob in report_texts:
                        (results_dir / name).write_bytes(blob)
                    oci_artifact = callbacks.create_oci_artifact(
                        OCIArtifactSpec(
                            files_path=results_dir,
                            coordinates=config.exports.oci.coordinates,
                        )
                    )
                    if oci_artifact:
                        env_card.oci_artifact_ref = oci_artifact.reference
                self.mlflow_artifacts = [
                    (name, blob, "application/json") for name, blob in report_texts
                ]

            duration = time.time() - start
            return JobResults(
                id=config.id,
                benchmark_id=config.benchmark_id,
                benchmark_index=config.benchmark_index,
                model_name=config.model.name,
                results=mapped.results,
                metrics_schema=_metrics_schema(mapped.results),
                overall_score=mapped.overall_score,
                num_examples_evaluated=1,
                duration_seconds=round(duration, 2),
                completed_at=datetime.now(UTC),
                evaluation_metadata={
                    "framework": "skillevaluator",
                    "framework_version": framework_version,
                    "skillspector_version": skillspector_version,
                    "adapter_version": _ADAPTER_VERSION,
                    "benchmark_id": config.benchmark_id,
                    "outcome": mapped.outcome.status,
                    "incomplete_scans": mapped.outcome.incomplete_scans,
                    "incomplete_reasons": mapped.outcome.reasons,
                    "skill_digest": _results.skill_digest(report),
                    "prompting_strategy": (
                        "llm-judge (job model)"
                        if spec.get("needs_judge")
                        else "none (static analysis; no model calls)"
                    ),
                    "embedding_model": opts.get("embedding_model"),
                    **mapped.metadata,
                },
                oci_artifact=oci_artifact,
                eval_card=eval_card,
                env_card=env_card,
            )

        except Exception as exc:
            logger.exception("SkillEvaluator evaluation failed")
            code = (
                "scan_incomplete"
                if isinstance(exc, ScanIncompleteError)
                else "judge_unavailable"
                if isinstance(exc, JudgeUnavailableError)
                else "evaluation_error"
            )
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.FAILED,
                    message=MessageInfo(message=str(exc), message_code="failed"),
                    error_message=MessageInfo(message=str(exc), message_code=code),
                )
            )
            raise


def _local_only_run() -> bool:
    """Skip sidecar only for standalone runs.

    EvalHub local runtime sets EVALHUB_MODE=local *and* a callback_url pointing
    at the sidecar. Treating EVALHUB_MODE=local as no-sidecar leaves jobs pending.
    """
    return os.getenv("SKILLEVALUATOR_LOCAL_ONLY", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _callbacks_for_adapter(adapter: FrameworkAdapter) -> JobCallbacks:
    """Build callbacks; offline only when SKILLEVALUATOR_LOCAL_ONLY is set."""
    if _local_only_run():
        return DefaultCallbacks(
            job_id=adapter.job_spec.id,
            provider_id=adapter.job_spec.provider_id,
            benchmark_id=adapter.job_spec.benchmark_id,
            benchmark_index=adapter.job_spec.benchmark_index,
            sidecar_url=None,
            insecure=adapter.settings.evalhub_insecure,
            oci_auth_config_path=adapter.settings.oci_auth_config_path,
            oci_insecure=adapter.settings.oci_insecure,
            mlflow_backend=adapter.settings.mlflow_backend,
        )
    return DefaultCallbacks.from_adapter(adapter)


def main() -> None:
    """Load JobSpec, run the adapter, emit JobResults via DefaultCallbacks."""
    logging.basicConfig(
        level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    configure_telemetry()

    try:
        adapter = SkillEvaluatorAdapter(
            job_spec_path=os.getenv("EVALHUB_JOB_SPEC_PATH", "/meta/job.json")
        )
        logger.info(
            "Job %s benchmark=%s", adapter.job_spec.id, adapter.job_spec.benchmark_id
        )
        callbacks = _callbacks_for_adapter(adapter)
        results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

        experiment = (
            adapter.job_spec.experiment_name or ""
        ).strip() or adapter.job_spec.parameters.get("mlflow_experiment_name", "")
        if experiment:
            from evalhub.adapter.mlflow import MlflowArtifact

            artifacts = [
                MlflowArtifact(p, c, t) for p, c, t in adapter.mlflow_artifacts
            ]
            try:
                run_id = callbacks.mlflow.save(
                    results, adapter.job_spec, artifacts=artifacts
                )  # type: ignore[attr-defined]
                if run_id:
                    results.mlflow_run_id = run_id
            except Exception:
                logger.warning("MLflow save failed", exc_info=True)

        callbacks.report_results(results)
        logger.info(
            "Done %s score=%s %.2fs",
            results.id,
            results.overall_score,
            results.duration_seconds,
        )
        sys.exit(0)

    except FileNotFoundError as exc:
        logger.error("Job spec not found: %s (set EVALHUB_JOB_SPEC_PATH)", exc)
        sys.exit(1)
    except (
        ValueError,
        _skill_source.SkillSourceError,
        _runner.RunnerError,
        ScanIncompleteError,
        JudgeUnavailableError,
    ) as exc:
        logger.error("Job failed: %s", exc)
        sys.exit(1)
    except Exception:
        logger.exception("Job failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
