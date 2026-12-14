#!/usr/bin/env python3
"""
GuideLLM Adapter for eval-hub

This adapter integrates GuideLLM benchmarking with the eval-hub evaluation service.
GuideLLM is a performance benchmarking platform that evaluates LLM inference servers
under realistic production conditions.

Architecture:
    1. Settings loaded automatically from environment
    2. JobSpec auto-loaded from mounted ConfigMap
    3. Progress updates via callbacks to sidecar
    4. Results persisted as OCI artifacts
    5. Structured metrics in JobResults format
"""

import json
import logging
import os
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from evalhub.adapter import (
    EvaluationResult,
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
from evalhub.adapter.auth import resolve_model_credentials
from evalhub.adapter.mlflow import MlflowFileArtifact
from subprocess_utils import run_streaming_subprocess

# Configure logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class GuideLLMAdapter(FrameworkAdapter):
    """
    Adapter for GuideLLM benchmarking framework.

    GuideLLM provides performance benchmarking capabilities including:
    - Multiple execution profiles (sweep, throughput, concurrent, constant, poisson)
    - Comprehensive metrics (TTFT, ITL, latency, throughput)
    - Flexible data sources (synthetic, HuggingFace, local files)
    - Multiple output formats (JSON, CSV, HTML, YAML)
    """

    PROFILE_BENCHMARK_IDS = frozenset(
        {"sweep", "throughput", "concurrent", "constant", "poisson"}
    )
    DEFAULT_RATES_BY_PROFILE = {"concurrent": 2, "async": 1, "constant": 1, "poisson": 1}
    ALLOWED_OUTPUT_FORMATS = frozenset({"json", "csv", "html", "yaml"})
    DEFAULT_OUTPUTS = "json,csv,html,yaml"
    OFFLINE_OUTPUTS = "json,csv,yaml"
    OFFLINE_ENV_VARS = (
        "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
        "HF_EVALUATE_OFFLINE", "TRANSFORMERS_OFFLINE",
    )
    TEST_DATA_DIR = Path("/test_data")

    def __init__(self, job_spec_path: Optional[str] = None):
        """Initialize the GuideLLM adapter.

        Args:
            job_spec_path: Optional path to job specification file.
                          If not provided, uses EVALHUB_JOB_SPEC_PATH env var or default.
        """
        super().__init__(job_spec_path=job_spec_path)
        self.results_dir: Optional[Path] = None
        self.mlflow_artifacts: list[MlflowFileArtifact] = []
        logger.info("GuideLLM adapter initialized")

    def run_benchmark_job(self, config: JobSpec, callbacks: JobCallbacks) -> JobResults:
        """
        Execute a GuideLLM benchmark job.

        This method:
        1. Validates the job specification
        2. Prepares benchmark configuration
        3. Runs GuideLLM via subprocess
        4. Collects and processes results
        5. Reports artifacts to sidecar
        6. Returns structured metrics

        Args:
            config: The benchmark job specification
            callbacks: Callbacks for status updates and artifact persistence

        Returns:
            JobResults containing performance metrics and artifacts
        """
        start_time = time.time()
        logger.info(f"Starting GuideLLM benchmark job: {config.id}")

        callbacks.report_status(
            JobStatusUpdate(status=JobStatus.RUNNING, phase=JobPhase.INITIALIZING)
        )

        try:
            # Create temporary directory for results
            self.results_dir = Path(tempfile.mkdtemp(prefix="guidellm_results_"))
            logger.info(f"Results directory: {self.results_dir}")

            # Build GuideLLM command
            callbacks.report_status(
                JobStatusUpdate(status=JobStatus.RUNNING, phase=JobPhase.LOADING_DATA)
            )
            cmd = self._build_guidellm_command(config)
            logger.info(f"Running command: {' '.join(cmd)}")

            # Execute GuideLLM
            callbacks.report_status(
                JobStatusUpdate(status=JobStatus.RUNNING, phase=JobPhase.RUNNING_EVALUATION)
            )
            self._run_guidellm(cmd)

            # Parse results
            callbacks.report_status(
                JobStatusUpdate(status=JobStatus.RUNNING, phase=JobPhase.POST_PROCESSING)
            )
            results_data = self._parse_results(config)

            # Use the server-configured primary metric when available,
            # falling back to requests_per_second for backward compatibility.
            ps = getattr(config, "primary_score", None)
            ps_metric = ps.metric if ps else None
            overall_score = results_data.get(ps_metric or "requests_per_second")

            # Create evaluation results with performance metrics
            evaluation_results = []

            # Add requests per second metric
            if "requests_per_second" in results_data:
                evaluation_results.append(
                    EvaluationResult(
                        metric_name="requests_per_second",
                        metric_value=results_data["requests_per_second"],
                        metric_type="throughput",
                    )
                )

            # Add token throughput metrics
            if "prompt_tokens_per_second" in results_data:
                evaluation_results.append(
                    EvaluationResult(
                        metric_name="prompt_tokens_per_second",
                        metric_value=results_data["prompt_tokens_per_second"],
                        metric_type="throughput",
                    )
                )

            if "output_tokens_per_second" in results_data:
                evaluation_results.append(
                    EvaluationResult(
                        metric_name="output_tokens_per_second",
                        metric_value=results_data["output_tokens_per_second"],
                        metric_type="throughput",
                    )
                )

            # Add latency metrics
            if "mean_ttft_ms" in results_data:
                evaluation_results.append(
                    EvaluationResult(
                        metric_name="mean_ttft_ms",
                        metric_value=results_data["mean_ttft_ms"],
                        metric_type="latency",
                    )
                )

            if "mean_itl_ms" in results_data:
                evaluation_results.append(
                    EvaluationResult(
                        metric_name="mean_itl_ms",
                        metric_value=results_data["mean_itl_ms"],
                        metric_type="latency",
                    )
                )

            # Compute duration
            duration = time.time() - start_time

            # Create job results
            results = JobResults(
                id=config.id,
                benchmark_id=config.benchmark_id,
                benchmark_index=config.benchmark_index,
                model_name=config.model.name,
                results=evaluation_results,
                overall_score=overall_score,
                num_examples_evaluated=results_data.get("total_requests", 0),
                duration_seconds=duration,
                completed_at=datetime.now(UTC),
                evaluation_metadata={
                    "framework": "guidellm",
                    "profile": self._resolve_profile(config),
                    "request_type": config.parameters.get("request_type", "chat_completions"),
                },
            )

            # Report artifacts after creating results
            oci_artifact = self._report_artifacts(config, callbacks)
            if oci_artifact:
                results.oci_artifact = oci_artifact

            logger.info(f"Benchmark completed successfully: {config.id}")
            # Note: Do NOT send COMPLETED status here - report_results() will do it with metrics
            return results

        except Exception as e:
            logger.error("Benchmark failed: %s", e, exc_info=True)
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.FAILED,
                    error_message=MessageInfo(
                        message=str(e),
                        message_code="benchmark_error",
                    ),
                )
            )
            raise

    @staticmethod
    def _validate_outputs(outputs: str) -> str:
        """Validate and normalize comma-separated GuideLLM output format aliases."""
        formats = [part.strip() for part in outputs.split(",") if part.strip()]
        if not formats:
            raise ValueError("outputs must include at least one format")

        normalized: List[str] = []
        for fmt in formats:
            lower = fmt.lower()
            if lower not in GuideLLMAdapter.ALLOWED_OUTPUT_FORMATS:
                allowed = ", ".join(sorted(GuideLLMAdapter.ALLOWED_OUTPUT_FORMATS))
                raise ValueError(
                    f"Invalid output format '{fmt}'. Allowed formats: {allowed}"
                )
            normalized.append(lower)

        return ",".join(normalized)

    def _is_staged_processor(self, processor: Optional[str]) -> bool:
        """Detect an existing tokenizer directory strictly beneath the staged data root."""
        if not processor:
            return False
        path = Path(processor)
        try:
            root = self.TEST_DATA_DIR.resolve()
            resolved = path.resolve()
            return (
                path.is_absolute()
                and resolved != root
                and resolved.is_relative_to(root)
                and resolved.is_dir()
            )
        except OSError:
            return False

    def _offline_enabled(self, processor: Optional[str]) -> bool:
        """Use the same offline detection for output selection and the subprocess."""
        return self._is_staged_processor(processor) or any(
            os.getenv(name, "").strip().upper() in {"1", "ON", "YES", "TRUE"}
            for name in self.OFFLINE_ENV_VARS
        )

    def _resolve_profile(self, job_spec: JobSpec) -> str:
        """Use the selected catalog profile unless the job explicitly overrides it."""
        benchmark_id = job_spec.benchmark_id
        default_profile = benchmark_id if benchmark_id in self.PROFILE_BENCHMARK_IDS else "sweep"
        return job_spec.parameters.get("profile", default_profile)

    def _build_guidellm_command(self, job_spec: JobSpec) -> List[str]:
        """
        Build the GuideLLM CLI command from job specification.

        Args:
            job_spec: The benchmark job specification

        Returns:
            List of command arguments for subprocess execution
        """
        config = job_spec.parameters
        model = job_spec.model

        # Base command
        cmd = [
            "guidellm",
            "benchmark",
            "--target", model.url,
            "--output-path", str(self.results_dir),
        ]

        # Execution profile
        profile = self._resolve_profile(job_spec)
        cmd.extend(["--profile", profile])

        # GuideLLM 0.5.3 requires a rate for throughput. Use its scheduler's
        # concurrency setting to give that profile the same default capacity.
        default_rate = (
            os.getenv("GUIDELLM__MAX_CONCURRENCY", "512")
            if profile == "throughput"
            else self.DEFAULT_RATES_BY_PROFILE.get(profile)
        )
        if "rate" in config or default_rate is not None:
            cmd.extend(["--rate", str(config.get("rate", default_rate))])

        # Duration limits
        if "max_seconds" in config:
            cmd.extend(["--max-seconds", str(config["max_seconds"])])

        # Max requests: prefer benchmark_config, fallback to job_spec.num_examples
        max_requests = config.get("max_requests")
        if max_requests is None and job_spec.num_examples is not None:
            max_requests = job_spec.num_examples
            logger.info(f"Using num_examples={max_requests} as max_requests")

        if max_requests is not None:
            cmd.extend(["--max-requests", str(max_requests)])

        # Error handling
        if "max_errors" in config:
            cmd.extend(["--max-errors", str(config["max_errors"])])

        # Warmup/cooldown periods
        # Note: GuideLLM expects integer values, not percentages
        if "warmup" in config:
            warmup = config["warmup"]
            # Convert percentage strings to integers (e.g., "10%" -> 10)
            if isinstance(warmup, str) and warmup.endswith("%"):
                warmup = warmup.rstrip("%")
            cmd.extend(["--warmup", str(warmup)])

        if "cooldown" in config:
            cooldown = config["cooldown"]
            # Convert percentage strings to integers (e.g., "10%" -> 10)
            if isinstance(cooldown, str) and cooldown.endswith("%"):
                cooldown = cooldown.rstrip("%")
            cmd.extend(["--cooldown", str(cooldown)])

        # Saturation detection
        if config.get("detect_saturation", False):
            cmd.append("--detect-saturation")

        # Data source
        data = config.get("data", "prompt_tokens=256,output_tokens=128")
        cmd.extend(["--data", data])

        # Data configuration
        if "data_args" in config:
            cmd.extend(["--data-args", json.dumps(config["data_args"])])

        if "data_column_mapper" in config:
            cmd.extend(["--data-column-mapper", json.dumps(config["data_column_mapper"])])

        if "data_samples" in config:
            cmd.extend(["--data-samples", str(config["data_samples"])])

        # Request type
        request_type = config.get("request_type", "chat_completions")
        cmd.extend(["--request-type", request_type])

        # Model name (optional, for identification)
        if model.name:
            cmd.extend(["--model", model.name])

        # Processor for synthetic data
        # For synthetic data (prompt_tokens=X,output_tokens=Y), GuideLLM needs a HuggingFace tokenizer.
        # Accept EvalHub's tokenizer parameter as an alias, while preserving an
        # explicitly supplied GuideLLM processor.
        processor = config.get("processor") or config.get("tokenizer")
        offline = self._offline_enabled(processor)
        if not processor and "prompt_tokens=" in data and "output_tokens=" in data:
            if offline:
                raise ValueError(
                    "Synthetic data requires an explicit processor or tokenizer in offline mode. "
                    "Set parameters.processor or parameters.tokenizer to a staged local "
                    "tokenizer directory (e.g. /test_data/tokenizer)."
                )
            # Default to gpt2 tokenizer for synthetic data generation (widely available, small)
            processor = "gpt2"
            logger.info(
                f"No processor specified for synthetic data. Using default '{processor}'. "
                "Set parameters.processor or parameters.tokenizer for custom tokenization "
                "(use a staged local tokenizer directory on disconnected clusters)."
            )

        if processor:
            cmd.extend(["--processor", processor])

        # Backend kwargs (e.g., validate_backend: false for Ollama, which does not expose a /health endpoint)
        if "backend_kwargs" in config:
            cmd.extend(["--backend-kwargs", json.dumps(config["backend_kwargs"])])

        # HTML reports fetch a remote template and cannot be generated offline.
        outputs = self._validate_outputs(
            config.get("outputs", self.OFFLINE_OUTPUTS if offline else self.DEFAULT_OUTPUTS)
        )
        if offline and "html" in outputs.split(","):
            raise ValueError(
                "HTML output is unavailable in offline mode because GuideLLM downloads "
                "a report template. Omit parameters.outputs or set it to 'json,csv,yaml'."
            )
        cmd.extend(["--outputs", outputs])

        logger.debug(f"Built GuideLLM command: {' '.join(cmd)}")
        return cmd

    def _run_guidellm(self, cmd: List[str]) -> None:
        """
        Execute GuideLLM via subprocess with proper output handling.

        Args:
            cmd: Command arguments list

        Raises:
            RuntimeError: If GuideLLM execution fails
        """
        try:
            env = os.environ.copy()
            # The GuideLLM pod is limited to one CPU. Its default worker pool
            # can exceed the container's available resources on clusters where
            # CPU count is reported from the node, causing worker startup to
            # fail before any requests reach the model. Keep the default in
            # line with the pod limit while allowing deployments to override it.
            env.setdefault("GUIDELLM__MAX_WORKER_PROCESSES", "1")
            processor = cmd[cmd.index("--processor") + 1] if "--processor" in cmd else None
            if self._offline_enabled(processor):
                for name in self.OFFLINE_ENV_VARS:
                    env[name] = "1"
                logger.info("Enabling Hugging Face offline mode for GuideLLM")
            # GuideLLM 0.5.3 defaults the HTML report template URL to
            # blog.vllm.ai which returns a 301 redirect that httpx does
            # not follow.  Override with the working GitHub-hosted template
            # used by GuideLLM >= 0.5.4 (see RHOAIENG-55344).
            env.setdefault(
                "GUIDELLM__REPORT_GENERATION__SOURCE",
                "https://raw.githubusercontent.com/vllm-project/guidellm/"
                "refs/heads/gh-pages/ui/v0.5.3/index.html",
            )

            # guidellm's httpx client ignores OPENAI_API_KEY; inject the ref token
            # via --backend-kwargs so the sidecar can resolve it to the real key.
            # CA cert and SA token injection are handled by the sidecar proxy.
            creds = resolve_model_credentials()
            if creds.api_key:
                if "--backend-kwargs" in cmd:
                    idx = cmd.index("--backend-kwargs")
                    existing = json.loads(cmd[idx + 1])
                    existing["api_key"] = creds.api_key
                    cmd[idx + 1] = json.dumps(existing)
                else:
                    cmd.extend(["--backend-kwargs", json.dumps({"api_key": creds.api_key})])
                logger.info("Auth: injected API key into guidellm --backend-kwargs")

            run_streaming_subprocess(
                cmd,
                name="GuideLLM",
                logger=logger,
                env=env,
                sensitive_values=(creds.api_key,),
            )

        except Exception as e:
            logger.error(f"Failed to execute GuideLLM: {e}")
            raise

    def _parse_results(self, job_spec: JobSpec) -> Dict[str, Any]:
        """
        Parse GuideLLM results from output files.

        GuideLLM generates multiple output formats:
        - benchmarks.json: Complete authoritative record
        - benchmarks.csv: Tabular view
        - benchmarks.html: Visual summary
        - benchmarks.yaml: Human-readable alternative

        Args:
            job_spec: The benchmark job specification

        Returns:
            Dictionary of metrics in standardized format
        """
        if not self.results_dir:
            raise RuntimeError("Results directory not initialized")

        results_file = self.results_dir / "benchmarks.json"

        if not results_file.exists():
            raise FileNotFoundError(f"Results file not found: {results_file}")

        logger.info(f"Parsing results from: {results_file}")

        with open(results_file, "r") as f:
            raw_results = json.load(f)

        # Extract key metrics from GuideLLM results
        # GuideLLM structure: {benchmarks: [{metrics: {...}}]}
        # Each metric has nested structure with successful/errored/total statistics

        # Initialize metrics with framework info
        metrics: Dict[str, Any] = {
            "framework": "guidellm",
            "benchmark_id": job_spec.benchmark_id,
        }

        # Extract summary statistics from new GuideLLM structure
        if "benchmarks" in raw_results and raw_results["benchmarks"]:
            benchmark_metrics = raw_results["benchmarks"][0].get("metrics", {})

            # Extract requests per second (use successful.mean)
            if "requests_per_second" in benchmark_metrics:
                rps = benchmark_metrics["requests_per_second"].get("successful", {})
                if "mean" in rps:
                    metrics["requests_per_second"] = rps["mean"]

            # Extract prompt tokens per second
            if "prompt_tokens_per_second" in benchmark_metrics:
                pts = benchmark_metrics["prompt_tokens_per_second"].get("successful", {})
                if "mean" in pts:
                    metrics["prompt_tokens_per_second"] = pts["mean"]

            # Extract output tokens per second
            if "output_tokens_per_second" in benchmark_metrics:
                ots = benchmark_metrics["output_tokens_per_second"].get("successful", {})
                if "mean" in ots:
                    metrics["output_tokens_per_second"] = ots["mean"]

            # Extract time to first token (mean)
            if "time_to_first_token_ms" in benchmark_metrics:
                ttft = benchmark_metrics["time_to_first_token_ms"].get("successful", {})
                if "mean" in ttft:
                    metrics["mean_ttft_ms"] = ttft["mean"]

            # Extract inter-token latency (mean)
            if "inter_token_latency_ms" in benchmark_metrics:
                itl = benchmark_metrics["inter_token_latency_ms"].get("successful", {})
                if "mean" in itl:
                    metrics["mean_itl_ms"] = itl["mean"]

            # Extract total requests
            if "request_totals" in benchmark_metrics:
                totals = benchmark_metrics["request_totals"]
                metrics["total_requests"] = totals.get("successful", 0)

            # Add benchmark count
            metrics["benchmark_count"] = len(raw_results.get("benchmarks", []))

        logger.info(f"Extracted metrics: {json.dumps(metrics, indent=2)}")

        # Store full results separately for artifact reporting only
        # Not sent to the service to reduce payload size
        self._full_results = raw_results

        return metrics

    def _report_artifacts(self, config: JobSpec, callbacks: JobCallbacks):
        """
        Report all generated artifacts to the sidecar for OCI persistence.

        GuideLLM generates multiple output formats:
        - benchmarks.json: Complete data
        - benchmarks.csv: Spreadsheet format
        - benchmarks.html: Visual report
        - benchmarks.yaml: Human-readable

        Args:
            config: The benchmark job specification
            callbacks: Callbacks for artifact persistence

        Returns:
            OCI artifact information if persisted, None otherwise
        """
        if not self.results_dir:
            logger.warning("No results directory available for artifact reporting")
            return None

        # Collect all output files
        output_files = list(self.results_dir.glob("benchmarks.*"))
        self.mlflow_artifacts = [
            MlflowFileArtifact(file.relative_to(self.results_dir).as_posix(), file)
            for file in sorted(self.results_dir.rglob("*")) if file.is_file()
        ]

        if not output_files:
            logger.warning("No output files found in results directory")
            return None

        oci_exports = config.exports.oci if config.exports else None
        if oci_exports is None:
            logger.info("No OCI exports configured; skipping artifact persistence")
            return None

        callbacks.report_status(
            JobStatusUpdate(status=JobStatus.RUNNING, phase=JobPhase.PERSISTING_ARTIFACTS)
        )

        # Create OCI artifact with all files
        logger.info(f"Creating OCI artifact with {len(output_files)} files")
        coords = oci_exports.coordinates.model_copy(deep=True)
        coords.annotations.update(
            {
                "org.opencontainers.image.created": datetime.now(UTC).isoformat(),
                "io.github.eval-hub.benchmark": config.benchmark_id,
                "io.github.eval-hub.model": config.model.name,
                "io.github.eval-hub.job_id": config.id,
            }
        )
        oci_artifact = callbacks.create_oci_artifact(
            OCIArtifactSpec(
                files_path=self.results_dir,
                coordinates=coords,
            )
        )

        logger.info(f"OCI artifact created: {oci_artifact.reference}")

        return oci_artifact


def main() -> None:
    """Main entry point for GuideLLM adapter.

    The adapter automatically loads settings and JobSpec:
    1. AdapterSettings loads from environment (or uses defaults for mode)
    2. JobSpec is loaded from configured path (default: /meta/job.json in k8s mode)
    3. DefaultCallbacks communicate with localhost sidecar (if available)
    4. Adapter runs the benchmark job
    5. Results are persisted to OCI registry via callbacks

    Environment variables:
    - EVALHUB_MODE: "k8s" or "local" (default: local)
    - EVALHUB_JOB_SPEC_PATH: Override job spec path
    - REGISTRY_URL: OCI registry URL (e.g., ghcr.io)
    - REGISTRY_USERNAME: Registry username
    - REGISTRY_PASSWORD: Registry password/token
    - REGISTRY_INSECURE: Allow insecure HTTP (default: false)

    Note: The service URL for callbacks comes from job_spec.callback_url (mounted via ConfigMap)
    """
    from evalhub.adapter import DefaultCallbacks, configure_telemetry

    # Configure logging
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    configure_telemetry()

    try:
        # Create adapter with job spec path from environment or default
        job_spec_path = os.getenv("EVALHUB_JOB_SPEC_PATH", "/meta/job.json")
        adapter = GuideLLMAdapter(job_spec_path=job_spec_path)
        logger.info(f"Loaded job {adapter.job_spec.id}")
        logger.info(f"Benchmark: {adapter.job_spec.benchmark_id}")
        logger.info(f"Model: {adapter.job_spec.model.name}")

        # Create callbacks using adapter settings
        callbacks = DefaultCallbacks.from_adapter(adapter)

        # Run benchmark job
        results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

        # Persist benchmark metrics in MLflow before reporting the run ID.
        run_id = callbacks.mlflow.save(
            results, adapter.job_spec, artifacts=adapter.mlflow_artifacts
        )
        if run_id:
            results.mlflow_run_id = run_id
            logger.info("MLflow run created: %s", run_id)

        # Report results to service
        callbacks.report_results(results)

        logger.info(f"Job completed successfully: {results.id}")
        if results.overall_score:
            logger.info(f"Overall score: {results.overall_score:.2f} requests/sec")
        logger.info(f"Evaluated {results.num_examples_evaluated} requests")
        logger.info(f"Duration: {results.duration_seconds:.2f} seconds")

        sys.exit(0)

    except Exception as e:
        logger.error(f"Fatal error in GuideLLM adapter: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
