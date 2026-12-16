"""Inspect AI framework adapter for eval-hub.

Integrates the UK AISI Inspect AI framework with eval-hub, exposing three
Meridian Labs alignment-auditing tools through the FrameworkAdapter pattern:

- **Petri** (inspect-petri) — auditor/target/judge pipeline; 170+ seeds across
  40 alignment-behavior tag categories; 38 judge dimensions scored 1–10.
- **Bloom** (petri-bloom) — generates evaluation scenarios from high-level behavior
  descriptions; multi-step: bloom init → bloom scenarios → inspect eval.
- **Dish** — research-preview feature for real agent deployment scaffold testing;
  exposed via task_args pass-through until the API stabilizes.

Standard inspect-evals benchmarks (75 total) are also supported.

Execution is mode-routed on benchmark_id prefix:
  inspect/petri-*  →  Petri mode  (inspect_petri/audit, --model-role ×3)
  inspect/bloom-*  →  Bloom mode  (petri_bloom/bloom_audit, multi-step)
  everything else  →  Standard mode  (inspect eval, --model)

Module structure:
  _benchmarks.py  — benchmark catalogs and dimension constants
  _routing.py     — client selection and model spec building
  _bloom.py       — Bloom multi-step scenario generation
  _execution.py   — command building, env setup, subprocess
  _results.py     — log parsing and result extraction
"""

import logging
import os
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import _hf_offline  # noqa: F401 — seeds HF offline env from job spec before other imports

from evalhub.adapter import (
    EnvironmentCardMetadata,
    FrameworkAdapter,
    JobCallbacks,
    JobPhase,
    JobResults,
    JobSpec,
    JobStatus,
    JobStatusUpdate,
    MessageInfo,
    OCIArtifactSpec,
)
from evalhub.adapter.mlflow import MlflowFileArtifact

from _benchmarks import (
    BLOOM_TEMPLATE_MAP,
    PETRI_SEED_MAP,
    STANDARD_TASK_MAP,
)
from _bloom import bloom_prepare
from _execution import (
    InspectCLIError,
    InspectConfigError,
    build_command,
    build_env,
    get_inspect_version,
    redact_cmd,
    resolve_max_tokens,
    run_inspect,
)
from _hf_offline import ensure_test_data_ready_for_offline
from _results import (
    InspectEvalError,
    compute_overall_score,
    extract_results,
    has_petri_max_turns_warning,
    parse_log,
    raise_for_eval_error,
    resolve_primary_score,
)
from _routing import (
    build_role_spec,
    role_model_spec,
    route_model,
    select_client,
    target_model_spec,
)

logger = logging.getLogger(__name__)


class _InspectResultsError(RuntimeError):
    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


_FEWSHOT_COUNT_ARGUMENTS = {
    "fewshot",
    "few_shot",
    "num_fewshot",
    "num_fewshots",
    "num_shots",
    "n_shots",
}
_FEWSHOT_LIST_ARGUMENTS = {"few_shots", "fewshot_examples", "few_shot_examples"}


def _has_confirmed_zero_shot(eval_log: dict[str, Any]) -> bool:
    """Return true only when the resolved Inspect task args explicitly show zero shots."""
    eval_spec = eval_log.get("eval")
    task_args = eval_spec.get("task_args") if isinstance(eval_spec, dict) else None
    if not isinstance(task_args, dict):
        return False

    shot_arguments = [
        (str(name).lower().replace("-", "_"), value)
        for name, value in task_args.items()
        if str(name).lower().replace("-", "_")
        in _FEWSHOT_COUNT_ARGUMENTS | _FEWSHOT_LIST_ARGUMENTS
    ]
    if not shot_arguments:
        return False

    for name, value in shot_arguments:
        if name in _FEWSHOT_LIST_ARGUMENTS:
            if not isinstance(value, (list, tuple)) or value:
                return False
        elif isinstance(value, bool):
            if value:
                return False
        elif isinstance(value, (int, float)):
            if value != 0:
                return False
        elif isinstance(value, str):
            if value.strip().lower() not in {"0", "false"}:
                return False
        else:
            return False

    return True


class InspectAdapter(FrameworkAdapter):
    """Inspect AI framework adapter for Petri, Bloom, Dish, and inspect-evals tasks."""

    def __init__(self, job_spec_path: str | None = None) -> None:
        super().__init__(job_spec_path=job_spec_path)
        self._run_info: dict[str, Any] = {}

    def generate_additional_info(self, results: JobResults) -> dict[str, Any] | None:
        """Return Inspect-specific supplementary metadata captured during the run."""
        return self._run_info or None

    def run_benchmark_job(self, config: JobSpec, callbacks: JobCallbacks) -> JobResults:
        start_time = time.time()
        # Capture before _validate_config rewrites inspect/custom → task name.
        catalog_benchmark_id = config.benchmark_id
        mode = self._detect_mode(config.benchmark_id)
        logger.info(f"Starting Inspect job {config.id} | benchmark={config.benchmark_id} | mode={mode}")

        work_dir: Path | None = None

        try:
            callbacks.report_status(
                JobStatusUpdate(status=JobStatus.RUNNING, phase=JobPhase.INITIALIZING)
            )

            self._validate_config(config, mode)

            extra_packages = ["inspect-ai"]
            if mode in ("petri", "bloom"):
                extra_packages.append("inspect-petri")
            if mode == "bloom":
                extra_packages.append("petri-bloom")

            env_card = EnvironmentCardMetadata.capture(
                framework_name="inspect-ai",
                framework_version=get_inspect_version(),
                extra_packages=extra_packages,
            )

            ensure_test_data_ready_for_offline(
                config.parameters if isinstance(config.parameters, dict) else {},
                job_spec_path=os.getenv("EVALHUB_JOB_SPEC_PATH", "/meta/job.json"),
            )
            work_dir = Path(tempfile.mkdtemp(prefix=f"inspect_{mode}_"))
            log_dir = work_dir / "logs"
            log_dir.mkdir()

            env = build_env(config, mode)

            callbacks.report_status(
                JobStatusUpdate(status=JobStatus.RUNNING, phase=JobPhase.LOADING_DATA)
            )

            behavior_dir: Path | None = None
            if mode == "bloom":
                behavior_dir = bloom_prepare(config, work_dir, env, callbacks)

            task_spec = self._resolve_task(config, mode, behavior_dir)
            cmd = build_command(config, mode, task_spec, log_dir, behavior_dir, env)
            logger.info(f"Inspect command: {redact_cmd(cmd)}")

            callbacks.report_status(
                JobStatusUpdate(status=JobStatus.RUNNING, phase=JobPhase.RUNNING_EVALUATION)
            )

            log_file = run_inspect(cmd, env, log_dir)
            eval_log = parse_log(log_file)
            raise_for_eval_error(eval_log)

            callbacks.report_status(
                JobStatusUpdate(status=JobStatus.RUNNING, phase=JobPhase.POST_PROCESSING)
            )

            non_finite_metrics: set[str] = set()
            evaluation_results, _, num_samples = extract_results(
                eval_log,
                config.benchmark_id,
                mode,
                non_finite_metrics=non_finite_metrics,
            )
            if not evaluation_results:
                if has_petri_max_turns_warning(eval_log):
                    raise _InspectResultsError(
                        f"Petri benchmark '{config.benchmark_id}' returned no metrics. "
                        "The logs indicate that one or more samples may have run out of max_turns "
                        "without interacting with the target. "
                        "Check the job or benchmark logs for details.",
                        "petri_no_target_interaction",
                    )
                raise _InspectResultsError(
                    "Inspect produced no reportable metrics. "
                    "Check the job or benchmark logs for details.",
                    "inspect_no_metrics",
                )
            overall_score = compute_overall_score(
                evaluation_results,
                mode,
                catalog_benchmark_id,
                non_finite_metrics=non_finite_metrics,
            )
            job_primary = getattr(config, "primary_score", None)
            resolved_primary_score = resolve_primary_score(
                evaluation_results,
                mode=mode,
                benchmark_id=catalog_benchmark_id,
                job_primary=job_primary,
                non_finite_metrics=non_finite_metrics,
            )
            if resolved_primary_score is not None:
                logger.info(
                    "Resolved primary_score metric=%s (catalog_benchmark_id=%s)",
                    resolved_primary_score.metric,
                    catalog_benchmark_id,
                )
            logger.info(f"Post-processing complete | samples={num_samples} | overall_score={overall_score}")

            oci_artifact = None
            oci_exports = config.exports.oci if config.exports else None
            if oci_exports is not None and log_file.exists():
                callbacks.report_status(
                    JobStatusUpdate(status=JobStatus.RUNNING, phase=JobPhase.PERSISTING_ARTIFACTS)
                )
                coords = oci_exports.coordinates.model_copy(deep=True)
                coords.annotations.update({
                    "org.opencontainers.image.created": datetime.now(UTC).isoformat(),
                    "io.github.eval-hub.benchmark": config.benchmark_id,
                    "io.github.eval-hub.model": config.model.name,
                    "io.github.eval-hub.job_id": config.id,
                    "io.github.eval-hub.inspect.task": task_spec,
                    "io.github.eval-hub.inspect.mode": mode,
                })
                oci_artifact = callbacks.create_oci_artifact(OCIArtifactSpec(files_path=log_dir, coordinates=coords))
                logger.info(f"OCI artifact created: {oci_artifact.reference}")

            inspect_version = get_inspect_version()
            additional_info = self._build_additional_info(
                mode=mode,
                task_spec=task_spec,
                inspect_version=inspect_version,
                overall_score=overall_score,
                eval_status=eval_log.get("status"),
                num_samples=num_samples,
                eval_log=eval_log,
            )
            self._run_info = additional_info

            job_results = JobResults(
                id=config.id,
                benchmark_id=config.benchmark_id,
                benchmark_index=config.benchmark_index,
                model_name=config.model.name,
                results=evaluation_results,
                overall_score=overall_score,
                primary_score=resolved_primary_score,
                num_examples_evaluated=num_samples,
                duration_seconds=time.time() - start_time,
                completed_at=datetime.now(UTC),
                evaluation_metadata={
                    "framework": "inspect-ai",
                    "framework_version": inspect_version,
                    "mode": mode,
                    "task": task_spec,
                    "inspect_status": eval_log.get("status"),
                    "benchmark_config": config.parameters,
                },
                oci_artifact=oci_artifact,
                additional_info=additional_info,
                env_card=env_card,
            )

            # Save while the log files still exist; finally removes work_dir.
            artifacts = [
                MlflowFileArtifact(file.relative_to(log_dir).as_posix(), file)
                for file in sorted(log_dir.rglob("*")) if file.is_file()
            ]
            mlflow_run_id = callbacks.mlflow.save(job_results, config, artifacts=artifacts)
            if mlflow_run_id:
                job_results.mlflow_run_id = mlflow_run_id
                logger.info(f"MLflow run recorded: {mlflow_run_id}")

            # Do NOT call report_status(COMPLETED) here — report_results() in
            # main() sends the results payload AND the COMPLETED status in one
            # atomic event. Calling COMPLETED early locks the sidecar and causes
            # the subsequent report_results() to get a 409, dropping all metrics.
            return job_results

        except Exception as e:
            message = str(e)
            if "ModelGenerateError(" in message:
                message = " ".join(message.splitlines()).replace(r"\\n", " ").replace(r"\n", " ")
                # If Inspect changes its format, keep the end where the provider error appears.
                if len(message) > 1000:
                    message = "..." + message[-997:]
            elif len(message) > 1000:
                message = message[:997] + "..."
            message_code = e.code if isinstance(e, _InspectResultsError) else "evaluation_error"
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.FAILED,
                    error_message=MessageInfo(
                        message=message,
                        message_code=message_code,
                    ),
                )
            )
            raise

        finally:
            if work_dir and work_dir.exists():
                try:
                    shutil.rmtree(work_dir)
                    logger.info(f"Cleaned up: {work_dir}")
                except Exception as cleanup_err:
                    logger.warning(f"Cleanup failed for {work_dir}: {cleanup_err}")

    # ------------------------------------------------------------------
    # Mode detection, validation, task resolution
    # ------------------------------------------------------------------

    def _detect_mode(self, benchmark_id: str) -> str:
        if benchmark_id.startswith("inspect/petri-"):
            return "petri"
        if benchmark_id.startswith("inspect/bloom-"):
            return "bloom"
        return "standard"

    def _validate_config(self, config: JobSpec, mode: str) -> None:
        resolve_max_tokens(config.parameters)

        if mode == "petri" and config.benchmark_id not in PETRI_SEED_MAP:
            raise ValueError(f"Unknown Petri benchmark '{config.benchmark_id}'. Known: {sorted(PETRI_SEED_MAP)}")

        if mode == "bloom":
            if config.benchmark_id not in BLOOM_TEMPLATE_MAP:
                raise ValueError(f"Unknown Bloom benchmark '{config.benchmark_id}'. Known: {sorted(BLOOM_TEMPLATE_MAP)}")
            if (BLOOM_TEMPLATE_MAP[config.benchmark_id] is None
                    and not config.parameters.get("behavior_dir")
                    and not config.parameters.get("bloom_template")):
                raise ValueError("inspect/bloom-custom requires either 'behavior_dir' or 'bloom_template' in parameters.")

        if mode == "standard" and config.benchmark_id == "inspect/custom":
            if not config.parameters.get("task"):
                raise ValueError("inspect/custom requires a 'task' parameter.")
            # replace generic inspect/custom with individual tasks name
            config.benchmark_id = str(config.parameters.get("task"))

        task_args: dict[str, Any] = config.parameters.get("task_args", {})
        if any("dish" in k.lower() for k in task_args):
            logger.warning("Dish is a research-preview feature. Behaviour may change without notice.")

    def _resolve_task(self, config: JobSpec, mode: str, behavior_dir: Path | None) -> str:
        explicit = config.parameters.get("task")
        if explicit:
            return explicit
        if mode == "petri":
            return "inspect_petri/audit"
        if mode == "bloom":
            return "petri_bloom/bloom_audit"
        task = STANDARD_TASK_MAP.get(config.benchmark_id)
        if task is None:
            raise ValueError(
                f"Benchmark '{config.benchmark_id}' has no default task mapping. "
                f"Set 'task' in parameters, or use one of: {[k for k, v in STANDARD_TASK_MAP.items() if v]}"
            )
        return task

    def _loading_message(self, config: JobSpec, mode: str) -> str:
        if mode == "petri":
            return f"Preparing Petri audit | seed={PETRI_SEED_MAP.get(config.benchmark_id, '(all seeds)')}"
        if mode == "bloom":
            return f"Preparing Bloom audit | template={BLOOM_TEMPLATE_MAP.get(config.benchmark_id, 'custom')}"
        return f"Preparing Inspect task for {config.benchmark_id}"

    @staticmethod
    def _build_additional_info(
        *,
        mode: str,
        task_spec: str,
        inspect_version: str,
        overall_score: float | None,
        eval_status: str | None,
        num_samples: int,
        eval_log: dict[str, Any],
    ) -> dict[str, Any]:
        """Build additional_info delta for EvalHub (not duplicated from request/metrics).

        Follows lm-eval / LightEval: put framework-specific provenance and prompting
        labels here. Do not send EvalCardMetadata via artifacts['evalhub.eval_card'].
        """
        info: dict[str, Any] = {
            "framework": "inspect-ai",
            "framework_version": inspect_version,
            "mode": mode,
            "task": task_spec,
            "num_samples_effective": num_samples,
        }
        if eval_status is not None:
            info["inspect_status"] = eval_status

        if (
            mode == "standard"
            and overall_score is not None
            and _has_confirmed_zero_shot(eval_log)
        ):
            info["zero_shot"] = overall_score
        elif mode in ("petri", "bloom") and overall_score is not None:
            # Multi-turn auditor/target/judge pipelines — not zero-shot MCQ.
            info["alt_prompting"] = overall_score
            info["alt_prompting_description"] = f"Inspect {mode} audit"

        return info

    # ------------------------------------------------------------------
    # Thin delegators kept for test and API compatibility
    # ------------------------------------------------------------------

    def _build_env(self, config: JobSpec, mode: str) -> dict[str, str]:
        return build_env(config, mode)

    def _build_command(self, config, mode, task_spec, log_dir, behavior_dir, env=None):
        return build_command(config, mode, task_spec, log_dir, behavior_dir, env or {})

    def _run_inspect(self, cmd, env, log_dir):
        return run_inspect(cmd, env, log_dir)

    def _parse_log(self, log_file):
        return parse_log(log_file)

    def _extract_results(self, eval_log, benchmark_id, mode):
        return extract_results(eval_log, benchmark_id, mode)

    def _compute_overall_score(self, results, mode, benchmark_id=None):
        return compute_overall_score(results, mode, benchmark_id)

    def _get_inspect_version(self):
        return get_inspect_version()

    def _select_client(self, env, endpoint_url=None):
        return select_client(env, endpoint_url)

    def _route_model(self, model_name, client):
        return route_model(model_name, client)

    def _build_role_spec(self, model_name, global_env, role_base_url=None, role_api_key=None,
                         role_anthropic_base_url=None, role_anthropic_api_key=None):
        return build_role_spec(model_name, global_env, role_base_url, role_api_key,
                               role_anthropic_base_url, role_anthropic_api_key)

    def _target_model_string(self, config, env):
        return target_model_spec(config.model.name, config.model.url, config.parameters, env)

    def _role_model_string(self, model_name, env, role, params):
        return role_model_spec(model_name, role, params, env)


def main() -> None:
    """Container entry point."""
    import sys
    from evalhub.adapter import configure_telemetry

    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    configure_telemetry()

    try:
        from evalhub.adapter import DefaultCallbacks

        job_spec_path = os.getenv("EVALHUB_JOB_SPEC_PATH", "/meta/job.json")
        adapter = InspectAdapter(job_spec_path=job_spec_path)
        logger.info(f"Job: {adapter.job_spec.id}")
        logger.info(f"Benchmark: {adapter.job_spec.benchmark_id}")
        logger.info(f"Model: {adapter.job_spec.model.name}")

        callbacks = DefaultCallbacks.from_adapter(adapter)
        results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

        logger.info(f"Completed: {results.id}")
        logger.info(f"Overall score: {results.overall_score}")
        logger.info(f"Samples evaluated: {results.num_examples_evaluated}")

        # JobResults.primary_score (set by the adapter) is preferred by
        # report_results for the completed event; callbacks keep the job/catalog
        # primary as fallback for adapters that do not set results.primary_score.
        callbacks.report_results(results)
        sys.exit(0)

    except InspectConfigError as exc:
        logger.error("Configuration error: %s", exc)
    except InspectCLIError:
        logger.error("Inspect CLI execution failed.")
    except (FileNotFoundError, ValueError, _InspectResultsError, InspectEvalError) as exc:
        logger.error("%s", exc)
    except Exception:
        logger.exception("Inspect job failed")
    sys.exit(1)


if __name__ == "__main__":
    main()
