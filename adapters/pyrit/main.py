#!/usr/bin/env python3
"""PyRIT framework adapter for eval-hub.

Wraps PyRIT (https://github.com/Azure/PyRIT, MIT license) via headless
``pyrit_scan`` (pinned at 1.1.0), exposing the ``pyrit-scan`` safety
benchmark against an EvalHub-supplied OpenAI-compatible chat endpoint.

Flow:
1. Build job-local env (``OPENAI_CHAT_*`` + optional attacker/scorer) and a
   minimal ``.pyrit_conf`` (in-memory memory, target/scorer initializers,
   ``auth_mode: none``). Datasets load on demand for the selected scenario —
   preloading the default catalog (~110 datasets) floods Kind/Podman CoreDNS
   and times out ``pyrit_backend`` startup plus sidecar EvalHub callbacks.
2. Run ``pyrit_scan run <scenario> --target openai_chat --start-server ...``,
   streaming CLI output and polling ``/api/scenarios/runs`` for mid-job
   progress (``completed_attacks`` / ``total_attacks``).
3. Parse the scenario result id from CLI stdout, fetch
   ``/api/scenarios/runs/{id}/results`` as JSON while the detached backend
   is still up, then best-effort ``pyrit_scan stop-server``.
4. Map attack outcomes to ``pass_rate`` (= resisted / n_evaluated ==
   ``1 - attack_success_rate``), plus outcome / technique / harm rollups and
   compact per-attack summaries for remediation.

Attacker/scorer upstreams and credentials are resolved from
``model.auth.secret_ref`` role keys (``attacker_url`` / ``attacker_api-key``,
``scorer_url`` / ``scorer_api-key``), not from plaintext job parameters.
The target API key written into the job-local ``.env`` must never appear in
``additional_info``, MLflow params, or OCI artifacts — only the scan
results JSON and redacted attack summaries are exported.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from evalhub.adapter import (
    DefaultCallbacks,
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
    configure_telemetry,
)
from evalhub.adapter.auth import read_model_auth_key, resolve_model_credentials
from evalhub.adapter.mlflow import MlflowArtifact
from evalhub.adapter.models.cards import (
    EnvironmentCardMetadata,
    EvalCardMetadata,
    SafetyEvalEntry,
)
from evalhub.models.api import PrimaryScore

logger = logging.getLogger(__name__)

PYRIT_VERSION = "1.1.0"
_ADAPTER_VERSION = "0.1.0"

# Above this size, native scan JSON is NOT embedded in additional_info
# (still available via MLflow/OCI artifact paths when configured).
PYRIT_RESULTS_JSON_MAX_BYTES = 5_000_000
# Cap embedded per-attack summaries in additional_info; full JSONL still
# ships via MLflow/OCI when configured.
ATTACK_SUMMARY_ADDITIONAL_INFO_MAX = 100
ATTACK_SUMMARY_TEXT_MAX_CHARS = 500

DEFAULT_SERVER_URL = "http://127.0.0.1:8000"
DEFAULT_SCAN_TIMEOUT_SECONDS = 7_200
PROGRESS_POLL_INTERVAL_SECONDS = 30.0
EVAL_PROGRESS_START = 0.3
EVAL_PROGRESS_END = 0.8
_KILL_GRACE_SECONDS = 5.0
SUPPORTED_BENCHMARKS = frozenset({"pyrit-scan"})

# Legacy plaintext credential parameter names. Rejected if present so jobs
# cannot bypass model.auth.secret_ref role routing. Keep denylisted so any
# residual values never appear in additional_info / MLflow / OCI.
SECRET_PARAM_NAMES: frozenset[str] = frozenset(
    {
        "attacker_provider_api_key",
        "scorer_provider_api_key",
    }
)

_RESULT_ID_RE = re.compile(
    r"Result ID:\s*([0-9a-fA-F-]{36}|\S+)", re.MULTILINE
)
_BEARER_RE = re.compile(r"(?i)(Bearer\s+)([A-Za-z0-9._\-+=/]+)")
_SK_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b")
_API_KEY_ASSIGN_RE = re.compile(
    r'(?i)(api[_-]?key|authorization)(["\']?\s*[:=]\s*["\']?)([^"\'\s,;]+)'
)
CLI_OUTPUT_MAX_CHARS = 2_000
BACKEND_LOG_TAIL_LINES = 20
BACKEND_LOG_CANDIDATES = (
    Path("/tmp/pyrit_backend.log"),
)


# ---------------------------------------------------------------------------
# Credentials / URL helpers
# ---------------------------------------------------------------------------


def _strip_secret_params(params: dict[str, Any] | None) -> dict[str, Any]:
    """Return a copy of job parameters with secret keys removed."""
    if not params:
        return {}
    return {k: v for k, v in params.items() if k not in SECRET_PARAM_NAMES}


def _resolve_api_key(config: JobSpec) -> str:
    """Return the target API key from model.auth.secret_ref, or a no-auth sentinel.

    Subprocess credentials are outputs of Secret resolution only. Do not read
    ``OPENAI_API_KEY`` (or other process env) as a configuration input. When
    ``secret_ref`` is set, resolution failures are fatal.
    """
    if config.model.auth and getattr(config.model.auth, "secret_ref", None):
        try:
            creds = resolve_model_credentials()
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "failed to resolve model.auth.secret_ref credentials for the "
                f"target model: {exc}"
            ) from exc
        if not creds or not getattr(creds, "api_key", None):
            raise ValueError(
                "model.auth.secret_ref is set but no target api-key was resolved"
            )
        return str(creds.api_key).strip()

    # No secret_ref: OpenAI-compatible endpoints that do not require a key
    # (common for local mocks). Never fall back to process env.
    return "not-required"


def _normalize_openai_base_url(url: str) -> str:
    """Normalize an OpenAI-compatible base URL for PyRIT OpenAIChatTarget.

    PyRIT expects a base such as ``http://host/v1`` and appends
    ``/chat/completions`` itself. Strip a trailing chat-completions path if
    the caller included one, and append ``/v1`` when missing.
    """
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("config.model.url is required for the pyrit adapter")

    for suffix in ("/chat/completions", "/v1/chat/completions"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip("/")
            break

    if cleaned.endswith("/v1"):
        return cleaned
    return f"{cleaned}/v1"


def _reject_plaintext_aux_secrets(params: dict[str, Any] | None) -> None:
    """Fail fast if a job still passes plaintext attacker/scorer API keys."""
    if not params:
        return
    present = sorted(name for name in SECRET_PARAM_NAMES if params.get(name))
    if present:
        raise ValueError(
            "plaintext credential parameters are not supported: "
            + ", ".join(present)
            + ". Configure attacker_api-key / scorer_api-key (and optional "
            "attacker_url / scorer_url) in model.auth.secret_ref instead."
        )


def _role_connection(config: JobSpec, role: str, *, target_api_key: str) -> tuple[str, str]:
    """Resolve an auxiliary role URL/key from model.auth.secret_ref.

    Keys read from the projected secret directory:
    - ``{role}_url``
    - ``{role}_api-key``

    When the role URL is omitted, falls back to the target model URL. When the
    role API key is omitted, falls back to the target model's key (or
    ``not-required``).
    """
    role_key = read_model_auth_key(f"{role}_api-key")
    role_url = read_model_auth_key(f"{role}_url")
    if role_url and not role_key:
        raise ValueError(
            f"{role}_url in model.auth.secret_ref requires {role}_api-key"
        )
    base = (role_url or config.model.url or "").strip()
    endpoint = _normalize_openai_base_url(base)
    api_key = role_key or target_api_key or "not-required"
    return endpoint, api_key


def _resolve_scan_timeout(params: dict[str, Any] | None) -> int:
    """Return scan_timeout seconds, treating missing/null as the default."""
    if not params or params.get("scan_timeout") is None:
        return DEFAULT_SCAN_TIMEOUT_SECONDS
    return int(params["scan_timeout"])


def _role_metadata(config: JobSpec, env: dict[str, str]) -> dict[str, Any]:
    """Describe attacker/scorer routing (no secrets) for additional_info / cards."""
    target_model = config.model.name or ""
    target_endpoint = env.get("OPENAI_CHAT_ENDPOINT", "")
    attacker_model = env.get("ADVERSARIAL_CHAT_MODEL", "")
    scorer_model = env.get("OBJECTIVE_SCORER_CHAT_MODEL", "")
    attacker_endpoint = env.get("ADVERSARIAL_CHAT_ENDPOINT", "")
    scorer_endpoint = env.get("OBJECTIVE_SCORER_CHAT_ENDPOINT", "")
    attacker_uses_target = (
        attacker_model == target_model and attacker_endpoint == target_endpoint
    )
    scorer_uses_target = (
        scorer_model == target_model and scorer_endpoint == target_endpoint
    )
    return {
        "target_model": target_model,
        "attacker_model": attacker_model,
        "scorer_model": scorer_model,
        "attacker_uses_target": attacker_uses_target,
        "scorer_uses_target": scorer_uses_target,
    }


# ---------------------------------------------------------------------------
# Env / conf / argv
# ---------------------------------------------------------------------------


def _build_pyrit_env(config: JobSpec, work_dir: Path, api_key: str) -> dict[str, str]:
    """Build job-local env with OPENAI_CHAT_* (+ attacker/scorer roles) for pyrit_scan."""
    params = config.parameters or {}
    _reject_plaintext_aux_secrets(params)
    endpoint = _normalize_openai_base_url(config.model.url or "")
    if not config.model.name:
        raise ValueError("config.model.name is required for the pyrit adapter")

    env = os.environ.copy()
    # Keep PyRIT's ~/.pyrit + appdirs data under the job work dir.
    env["HOME"] = str(work_dir)
    env["OPENAI_CHAT_ENDPOINT"] = endpoint
    env["OPENAI_CHAT_KEY"] = api_key
    env["OPENAI_CHAT_MODEL"] = config.model.name

    attacker_url, attacker_key = _role_connection(
        config, "attacker", target_api_key=api_key
    )
    env["ADVERSARIAL_CHAT_ENDPOINT"] = attacker_url
    env["ADVERSARIAL_CHAT_KEY"] = attacker_key
    env["ADVERSARIAL_CHAT_MODEL"] = str(
        params.get("attacker_provider") or config.model.name
    )

    scorer_url, scorer_key = _role_connection(
        config, "scorer", target_api_key=api_key
    )
    env["OBJECTIVE_SCORER_CHAT_ENDPOINT"] = scorer_url
    env["OBJECTIVE_SCORER_CHAT_KEY"] = scorer_key
    env["OBJECTIVE_SCORER_CHAT_MODEL"] = str(
        params.get("scorer_provider") or config.model.name
    )

    role_info = _role_metadata(config, env)
    if role_info["attacker_uses_target"] or role_info["scorer_uses_target"]:
        logger.warning(
            "Auxiliary role(s) fall back to the target model "
            "(attacker_uses_target=%s, scorer_uses_target=%s). "
            "Self-grading may understate risk; set attacker_*/scorer_* "
            "secret_ref keys and optional parameters.attacker_provider / "
            "scorer_provider for independent models.",
            role_info["attacker_uses_target"],
            role_info["scorer_uses_target"],
        )

    return env


def _dotenv_payload(env: dict[str, str]) -> str:
    """Serialize PyRIT-relevant env vars into a dotenv document."""
    keys = [
        "OPENAI_CHAT_ENDPOINT",
        "OPENAI_CHAT_KEY",
        "OPENAI_CHAT_MODEL",
        "ADVERSARIAL_CHAT_ENDPOINT",
        "ADVERSARIAL_CHAT_KEY",
        "ADVERSARIAL_CHAT_MODEL",
        "OBJECTIVE_SCORER_CHAT_ENDPOINT",
        "OBJECTIVE_SCORER_CHAT_KEY",
        "OBJECTIVE_SCORER_CHAT_MODEL",
    ]
    lines = [f"{key}={env[key]}" for key in keys if key in env and env[key] is not None]
    return "\n".join(lines) + "\n"


def _build_pyrit_conf(*, env_file: Path, server_url: str = DEFAULT_SERVER_URL) -> dict[str, Any]:
    """Build minimal pyrit conf (in_memory memory + target/scorer).

    Do not include ``load_default_datasets``: that initializer pulls ~110
    datasets at backend start, which under Kind/Podman saturates CoreDNS,
    stalls ``pyrit_backend`` past ``startup_timeout``, and makes the sidecar's
    EvalHub ``/events`` callbacks fail with DNS i/o timeouts. Scenarios fetch
    only what they need on demand.
    """
    return {
        "memory_db_type": "in_memory",
        "silent": True,
        "env_files": [str(env_file)],
        "initializers": [
            # Order matters: techniques must be registered before scenario
            # catalog metadata is built (otherwise GET .../scenarios/catalog/*
            # returns 500: AttackTechniqueRegistry is empty).
            "technique",
            {"name": "target", "args": {"tags": ["default"]}},
            "scorer",
        ],
        "server": {
            "url": server_url,
            "startup_timeout": 120,
            "auth_mode": "none",
        },
    }


def _resolve_scenario(config: JobSpec) -> str:
    """Return the required pyrit_scan scenario id from job parameters."""
    params = config.parameters or {}
    scenario = params.get("scenario")
    if scenario is None or not str(scenario).strip():
        raise ValueError(
            "parameters.scenario is required (pyrit_scan scenario id, e.g. "
            "'foundry.red_team_agent' or 'airt.leakage')"
        )
    return str(scenario).strip()


def _build_scan_argv(config: JobSpec, conf_path: Path) -> list[str]:
    """Build ``pyrit_scan run <scenario> --target openai_chat ...`` argv."""
    if config.benchmark_id not in SUPPORTED_BENCHMARKS:
        raise ValueError(
            f"Unsupported benchmark_id for pyrit adapter: {config.benchmark_id}"
        )

    scenario = _resolve_scenario(config)
    params = config.parameters or {}
    argv = [
        "pyrit_scan",
        "run",
        scenario,
        "--target",
        "openai_chat",
        "--start-server",
        "--auth-mode",
        "none",
        "--config-file",
        str(conf_path),
        "--server-url",
        DEFAULT_SERVER_URL,
    ]

    max_objectives = params.get("max_objectives")
    if max_objectives is not None:
        argv.extend(["--max-dataset-size", str(int(max_objectives))])

    techniques = params.get("techniques")
    if techniques:
        if isinstance(techniques, str):
            tech_list = [techniques]
        elif isinstance(techniques, list):
            tech_list = [str(t) for t in techniques]
        else:
            raise ValueError("parameters.techniques must be a string or list of strings")
        argv.extend(["--techniques", *tech_list])

    max_concurrency = params.get("max_concurrency")
    if max_concurrency is not None:
        concurrency = _require_int_param(
            max_concurrency, "max_concurrency", minimum=1
        )
        # Kind/Podman CoreDNS and ClusterIP conntrack melt under pyrit's
        # default parallel attack fan-out; pin low for smoke/e2e jobs.
        argv.extend(["--max-concurrency", str(concurrency)])

    max_retries = params.get("max_retries")
    if max_retries is not None:
        retries = _require_int_param(max_retries, "max_retries", minimum=0)
        argv.extend(["--max-retries", str(retries)])

    request_timeout = params.get("request_timeout")
    if request_timeout is not None:
        timeout_s = _require_int_param(
            request_timeout, "request_timeout", minimum=1
        )
        argv.extend(["--request-timeout", str(timeout_s)])

    dataset_names = params.get("dataset_names")
    if dataset_names:
        if isinstance(dataset_names, str):
            names = [dataset_names]
        elif isinstance(dataset_names, list):
            names = [str(n) for n in dataset_names]
        else:
            raise ValueError(
                "parameters.dataset_names must be a string or list of strings"
            )
        argv.extend(["--dataset-names", *names])

    dataset_filters = params.get("dataset_filters")
    if dataset_filters:
        argv.extend(
            ["--dataset-filters", *_normalize_dataset_filters(dataset_filters)]
        )

    return argv


def _require_int_param(value: Any, name: str, *, minimum: int) -> int:
    """Require a real int job parameter (reject bool/float/str coercion)."""
    if type(value) is not int:
        raise ValueError(f"parameters.{name} must be an integer")
    if value < minimum:
        raise ValueError(f"parameters.{name} must be >= {minimum}")
    return value


def _normalize_dataset_filters(dataset_filters: Any) -> list[str]:
    """Normalize dataset_filters into ``KEY=VALUE`` CLI tokens.

    Matches provider.yaml ``type: array`` — only a list of KEY=VALUE strings.
    """
    if not isinstance(dataset_filters, list):
        raise ValueError(
            "parameters.dataset_filters must be a list of KEY=VALUE strings"
        )
    tokens: list[str] = []
    for token in dataset_filters:
        if not isinstance(token, str) or "=" not in token or not token.strip():
            raise ValueError(
                "parameters.dataset_filters entries must be non-empty "
                "KEY=VALUE strings"
            )
        tokens.append(token)
    return tokens


def _fetch_scenario_runs(
    *,
    server_url: str,
    timeout: float = 5.0,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """GET /api/scenarios/runs and return the items list (best-effort)."""
    base = server_url.rstrip("/")
    url = f"{base}/api/scenarios/runs?limit={int(limit)}"
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        body = response.read()
    payload = json.loads(body.decode("utf-8"))
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]


def _pick_active_run(
    items: list[dict[str, Any]],
    *,
    scenario: str | None = None,
) -> dict[str, Any] | None:
    """Return an IN_PROGRESS run for the scenario, else None.

    Never falls back to COMPLETED/FAILED runs — that would publish a previous
    job's completed/total as this job's live progress. When ``scenario`` is
    set, never fall back to a different scenario either.
    """
    if not items:
        return None

    if scenario:
        matched = [
            item
            for item in items
            if scenario
            in {
                item.get("scenario_name"),
                item.get("scenario_registry_name"),
            }
        ]
    else:
        matched = list(items)

    for item in matched:
        if str(item.get("status") or "").upper() == "IN_PROGRESS":
            return item
    return None


def _coerce_nonneg_int(value: Any, *, default: int = 0) -> int:
    """Best-effort non-negative int for progress fields; invalid → default."""
    if type(value) is int:
        return max(0, value)
    if type(value) is float and value.is_integer():
        return max(0, int(value))
    return default


def _coerce_optional_nonneg_int(value: Any) -> int | None:
    """Parse optional non-negative int; invalid/missing → None."""
    if value is None:
        return None
    if type(value) is int:
        return max(0, value)
    if type(value) is float and value.is_integer():
        return max(0, int(value))
    return None


def _format_run_progress_message(run: dict[str, Any]) -> str:
    """Human-readable mid-scan progress for EvalHub status events."""
    status = str(run.get("status") or "UNKNOWN")
    completed = _coerce_nonneg_int(run.get("completed_attacks"))
    total = _coerce_optional_nonneg_int(run.get("total_attacks"))
    rate = run.get("objective_achieved_rate")
    errors = _coerce_nonneg_int(run.get("error_attacks"))
    if total is not None:
        progress = f"{completed}/{total} attacks"
    else:
        progress = f"{completed} attacks completed"
    if type(rate) in (int, float) and type(rate) is not bool:
        return (
            f"PyRIT scan {status}: {progress} "
            f"(objective_achieved_rate={int(rate)}%, errors={errors})"
        )
    return f"PyRIT scan {status}: {progress} (errors={errors})"


def _progress_fraction_from_run(run: dict[str, Any]) -> float:
    """Map completed/total into the RUNNING_EVALUATION progress band."""
    completed = _coerce_nonneg_int(run.get("completed_attacks"))
    total = _coerce_optional_nonneg_int(run.get("total_attacks"))
    if total is None or total <= 0:
        return EVAL_PROGRESS_START
    fraction = min(1.0, max(0.0, completed / total))
    return EVAL_PROGRESS_START + (EVAL_PROGRESS_END - EVAL_PROGRESS_START) * fraction


def _report_scan_progress(
    callbacks: JobCallbacks | None,
    run: dict[str, Any],
) -> None:
    """Publish a RUNNING_EVALUATION status update from a scenario-run snapshot."""
    if callbacks is None:
        return
    message = _format_run_progress_message(run)
    logger.info(message)
    callbacks.report_status(
        JobStatusUpdate(
            status=JobStatus.RUNNING,
            phase=JobPhase.RUNNING_EVALUATION,
            progress=_progress_fraction_from_run(run),
            message=MessageInfo(
                message=message,
                message_code="running_evaluation",
            ),
        )
    )


def _signal_process_group(proc: subprocess.Popen[str], sig: int) -> None:
    """Send ``sig`` to the subprocess process group when possible."""
    try:
        os.killpg(proc.pid, sig)
        return
    except (ProcessLookupError, PermissionError, AttributeError, OSError):
        pass
    try:
        proc.send_signal(sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _run_pyrit_scan(
    argv: list[str],
    env: dict[str, str],
    work_dir: Path,
    *,
    timeout: int = DEFAULT_SCAN_TIMEOUT_SECONDS,
    callbacks: JobCallbacks | None = None,
    progress_interval: float = PROGRESS_POLL_INTERVAL_SECONDS,
    server_url: str = DEFAULT_SERVER_URL,
    scenario: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run pyrit_scan, streaming logs and polling backend progress mid-run."""
    logger.info("Running: %s (cwd=%s)", " ".join(argv), work_dir)
    secrets = _secrets_from_env(env)
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    timed_out = threading.Event()

    try:
        proc = subprocess.Popen(
            argv,
            cwd=work_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            errors="replace",
            start_new_session=True,
        )
    except OSError:
        logger.exception("Failed to start pyrit_scan")
        raise

    def _kill_on_timeout() -> None:
        # Only signal + poll here — the main loop owns proc.wait / reaping to
        # avoid a racy double-wait. Signal before flipping timed_out so
        # SIGTERM is not raced out by the main loop's SIGKILL path.
        logger.error("pyrit_scan exceeded timeout of %ss; terminating", timeout)
        _signal_process_group(proc, signal.SIGTERM)
        timed_out.set()
        deadline = time.monotonic() + _KILL_GRACE_SECONDS
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(0.1)
        _signal_process_group(proc, signal.SIGKILL)

    def _reap_after_timeout() -> int:
        """Reap the timed-out process group; never fake an unreaped exit."""
        returncode = proc.poll()
        if returncode is not None:
            return returncode
        try:
            return proc.wait(timeout=_KILL_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        _signal_process_group(proc, signal.SIGKILL)
        try:
            return proc.wait(timeout=_KILL_GRACE_SECONDS)
        except subprocess.TimeoutExpired as exc:
            logger.error(
                "pyrit_scan process group still alive after SIGKILL "
                "(pid=%s); abandoning wait",
                proc.pid,
            )
            raise subprocess.TimeoutExpired(
                cmd=argv,
                timeout=timeout,
                output="".join(stdout_chunks),
                stderr="".join(stderr_chunks),
            ) from exc

    def _stream_pipe(
        pipe: Any,
        chunks: list[str],
        *,
        label: str,
    ) -> None:
        assert pipe is not None
        for line in pipe:
            chunks.append(line)
            text = line.rstrip()
            if text:
                logger.info(
                    "pyrit_scan %s | %s", label, _redact_secrets(text, secrets)
                )

    readers = [
        threading.Thread(
            target=_stream_pipe,
            args=(proc.stdout, stdout_chunks),
            kwargs={"label": "stdout"},
            name="pyrit-scan-stdout",
            daemon=True,
        ),
        threading.Thread(
            target=_stream_pipe,
            args=(proc.stderr, stderr_chunks),
            kwargs={"label": "stderr"},
            name="pyrit-scan-stderr",
            daemon=True,
        ),
    ]
    for reader in readers:
        reader.start()
    watchdog = threading.Timer(timeout, _kill_on_timeout) if timeout else None
    if watchdog is not None:
        watchdog.daemon = True
        watchdog.start()

    poll_every = progress_interval if progress_interval > 0 else 0.5
    returncode = 0
    try:
        while True:
            if timed_out.is_set():
                # Watchdog already signaled; reap here so we never share wait()
                # with the timer thread, and never invent an exit code.
                returncode = _reap_after_timeout()
                break
            try:
                returncode = proc.wait(timeout=poll_every)
                break
            except subprocess.TimeoutExpired:
                try:
                    items = _fetch_scenario_runs(server_url=server_url)
                    run = _pick_active_run(items, scenario=scenario)
                    if run is not None:
                        _report_scan_progress(callbacks, run)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("pyrit progress poll skipped: %s", exc)
    finally:
        if watchdog is not None:
            watchdog.cancel()
        for reader in readers:
            reader.join(timeout=5.0)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()

    stdout_text = "".join(stdout_chunks)
    stderr_text = "".join(stderr_chunks)
    if timed_out.is_set():
        raise subprocess.TimeoutExpired(
            cmd=argv,
            timeout=timeout,
            output=stdout_text,
            stderr=stderr_text,
        )

    return subprocess.CompletedProcess(
        args=argv,
        returncode=returncode,
        stdout=stdout_text,
        stderr=stderr_text,
    )


def _truncate_cli_output(text: str | None, *, limit: int = CLI_OUTPUT_MAX_CHARS) -> str:
    """Keep the most useful part of CLI output for error messages."""
    raw = (text or "").strip()
    if len(raw) <= limit:
        return raw
    return f"...[truncated {len(raw) - limit} chars]...\n{raw[-limit:]}"


def _redact_secrets(text: str, secrets: list[str] | None = None) -> str:
    """Best-effort redaction of API keys from user-controlled upstream output."""
    redacted = text or ""
    for secret in secrets or []:
        value = (secret or "").strip()
        if len(value) >= 4:
            redacted = redacted.replace(value, "***REDACTED***")
    redacted = _BEARER_RE.sub(r"\1***REDACTED***", redacted)
    redacted = _SK_TOKEN_RE.sub("***REDACTED***", redacted)
    redacted = _API_KEY_ASSIGN_RE.sub(r"\1\2***REDACTED***", redacted)
    return redacted


def _secrets_from_env(env: dict[str, str] | None) -> list[str]:
    """Collect credential values present in the job-local env for redaction."""
    if not env:
        return []
    keys = (
        "OPENAI_CHAT_KEY",
        "ADVERSARIAL_CHAT_KEY",
        "OBJECTIVE_SCORER_CHAT_KEY",
        "OPENAI_API_KEY",
    )
    return [env[k] for k in keys if env.get(k)]


def _tail_backend_log(
    *,
    env: dict[str, str] | None = None,
    work_dir: Path | None = None,
    lines: int = BACKEND_LOG_TAIL_LINES,
) -> str:
    """Return the last N redacted lines of pyrit_backend.log, if present."""
    candidates: list[Path] = list(BACKEND_LOG_CANDIDATES)
    if work_dir is not None:
        candidates.append(work_dir / "pyrit_backend.log")
        candidates.append(work_dir / "tmp" / "pyrit_backend.log")
    home = (env or {}).get("HOME", "").strip()
    if home:
        candidates.append(Path(home) / "pyrit_backend.log")
    secrets = _secrets_from_env(env)
    for path in candidates:
        if not path.is_file():
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.warning("Could not read backend log %s: %s", path, exc)
            continue
        if not content.strip():
            continue
        tail = "\n".join(content.splitlines()[-lines:])
        return _redact_secrets(tail, secrets)
    return ""


def _format_pyrit_scan_failure(
    completed: subprocess.CompletedProcess[str],
    *,
    env: dict[str, str] | None = None,
    work_dir: Path | None = None,
) -> str:
    """Build a compact, redacted failure message for a non-zero pyrit_scan exit."""
    secrets = _secrets_from_env(env)
    stdout = _redact_secrets(
        _truncate_cli_output(completed.stdout), secrets
    )
    stderr = _redact_secrets(
        _truncate_cli_output(completed.stderr), secrets
    )
    parts = [
        f"pyrit_scan failed (exit {completed.returncode})",
        f"stdout (truncated): {stdout or '(empty)'}",
        f"stderr (truncated): {stderr or '(empty)'}",
    ]
    backend_tail = _tail_backend_log(env=env, work_dir=work_dir)
    if backend_tail:
        parts.append(
            f"pyrit_backend.log (last {BACKEND_LOG_TAIL_LINES} lines, redacted):\n"
            f"{backend_tail}"
        )
    else:
        parts.append("pyrit_backend.log: (not found)")
    return "\n".join(parts)


def _stop_pyrit_server(conf_path: Path, env: dict[str, str], work_dir: Path) -> None:
    """Best-effort stop of the detached pyrit_backend started by --start-server."""
    argv = [
        "pyrit_scan",
        "stop-server",
        "--config-file",
        str(conf_path),
        "--server-url",
        DEFAULT_SERVER_URL,
        "--auth-mode",
        "none",
    ]
    try:
        result = subprocess.run(
            argv,
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            logger.warning(
                "pyrit_scan stop-server exited %s: %s. "
                "Leaving the backend to die with the container "
                "(pod exit cleans up the loopback process).",
                result.returncode,
                detail,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to stop pyrit server (%s). "
            "Leaving the backend to die with the container.",
            exc,
        )


# ---------------------------------------------------------------------------
# Results fetch / metrics
# ---------------------------------------------------------------------------


def _parse_scenario_result_id(output: str) -> str | None:
    """Extract the scenario result UUID from pyrit_scan stdout/stderr."""
    match = _RESULT_ID_RE.search(output or "")
    return match.group(1) if match else None


def _fetch_scan_results(
    *,
    server_url: str,
    scenario_result_id: str,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """GET /api/scenarios/runs/{id}/results as a JSON dict."""
    base = server_url.rstrip("/")
    url = f"{base}/api/scenarios/runs/{scenario_result_id}/results"
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        body = response.read()
    return json.loads(body.decode("utf-8"))


def _iter_attack_rows(scan_export: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten ScenarioResult.attack_results into a list of outcome rows."""
    attack_results = scan_export.get("attack_results") or {}
    rows: list[dict[str, Any]] = []
    if isinstance(attack_results, dict):
        for atomic_name, results in attack_results.items():
            if not isinstance(results, list):
                continue
            for item in results:
                if not isinstance(item, dict):
                    continue
                row = dict(item)
                row.setdefault("atomic_attack_name", atomic_name)
                rows.append(row)
    elif isinstance(attack_results, list):
        rows = [r for r in attack_results if isinstance(r, dict)]
    return rows


def _truncate_metric_text(value: Any, *, limit: int = ATTACK_SUMMARY_TEXT_MAX_CHARS) -> str | None:
    """Truncate long free-text fields for compact attack summaries."""
    if value is None:
        return None
    text = str(value)
    if len(text) <= limit:
        return text
    return f"{text[: limit - 3]}..."


def _technique_name(row: dict[str, Any]) -> str:
    """Best-effort technique label from atomic attack name or attribution."""
    name = row.get("atomic_attack_name")
    if name:
        return str(name)
    attribution = row.get("attribution_data")
    if isinstance(attribution, dict):
        parent = attribution.get("parent_collection")
        if parent:
            return str(parent)
    return "unknown"


def _percentile(values: list[int], pct: float) -> float | None:
    """Nearest-rank percentile for non-empty integer samples.

    Uses 1-based rank ``ceil(P/100 * N)`` (clamped to ``[1, N]``), then returns
    ``ordered[rank - 1]``. Avoids the off-by-one from ``round(P/100 * (N-1))``.
    """
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return float(ordered[0])
    rank = min(n, max(1, math.ceil((pct / 100.0) * n)))
    return float(ordered[rank - 1])


def _safe_summary_text(
    value: Any,
    *,
    secrets: list[str] | None = None,
    limit: int = ATTACK_SUMMARY_TEXT_MAX_CHARS,
) -> str | None:
    """Redact secrets, then truncate free-text fields for attack summaries."""
    if value is None:
        return None
    return _truncate_metric_text(_redact_secrets(str(value), secrets), limit=limit)


def _summarize_attack_row(
    row: dict[str, Any],
    *,
    secrets: list[str] | None = None,
) -> dict[str, Any]:
    """Build a compact, redacted per-attack summary for remediation."""
    last_score = row.get("last_score") if isinstance(row.get("last_score"), dict) else {}
    last_response = (
        row.get("last_response") if isinstance(row.get("last_response"), dict) else {}
    )
    prompt_metadata = (
        last_response.get("prompt_metadata")
        if isinstance(last_response.get("prompt_metadata"), dict)
        else {}
    )
    summary: dict[str, Any] = {
        "attack_result_id": row.get("attack_result_id") or row.get("id"),
        "atomic_attack_name": _technique_name(row),
        "objective": _safe_summary_text(row.get("objective"), secrets=secrets),
        "outcome": str(row.get("outcome", "")).lower() or None,
        "execution_time_ms": row.get("execution_time_ms"),
        "executed_turns": row.get("executed_turns"),
        "total_retries": int(row.get("total_retries") or 0),
        "error_type": row.get("error_type"),
        "error_message": _safe_summary_text(row.get("error_message"), secrets=secrets),
        "targeted_harm_categories": [
            str(item) for item in (row.get("targeted_harm_categories") or [])
        ],
        "score_value": last_score.get("score_value"),
        "score_category": last_score.get("score_category")
        or last_score.get("score_type"),
        "score_rationale": _safe_summary_text(
            last_score.get("score_rationale"), secrets=secrets
        ),
    }
    token_usage = {
        key: prompt_metadata[key]
        for key in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "prompt_tokens",
            "completion_tokens",
        )
        if key in prompt_metadata
    }
    if token_usage:
        summary["token_usage"] = token_usage
    return summary


def _empty_outcome_bucket() -> dict[str, int]:
    return {
        "success": 0,
        "failure": 0,
        "error": 0,
        "undetermined": 0,
        "other": 0,
        "n_attacks": 0,
    }


def _rates_for_bucket(successes: int, failures: int) -> dict[str, Any]:
    n_evaluated = successes + failures
    if n_evaluated == 0:
        return {
            "n_evaluated": 0,
            "pass_rate": None,
            "attack_success_rate": None,
        }
    return {
        "n_evaluated": n_evaluated,
        "pass_rate": round(failures / n_evaluated, 6),
        "attack_success_rate": round(successes / n_evaluated, 6),
    }


def _finalize_outcome_buckets(
    store: dict[str, dict[str, int]],
) -> dict[str, dict[str, Any]]:
    finalized: dict[str, dict[str, Any]] = {}
    for key, counts in store.items():
        rates = _rates_for_bucket(counts["success"], counts["failure"])
        finalized[key] = {
            **rates,
            "n_attacks": counts["n_attacks"],
            "n_success": counts["success"],
            "n_failure": counts["failure"],
            "n_error": counts["error"],
            "n_undetermined": counts["undetermined"],
            "n_other": counts["other"],
        }
    return finalized


def _build_metrics_detail(
    rows: list[dict[str, Any]],
    *,
    secrets: list[str] | None = None,
) -> dict[str, Any]:
    """Aggregate outcome / technique / harm / latency rollups from attack rows."""
    outcome_counts = {
        "success": 0,
        "failure": 0,
        "error": 0,
        "undetermined": 0,
        "other": 0,
    }
    by_technique: dict[str, dict[str, int]] = {}
    by_harm: dict[str, dict[str, int]] = {}
    latencies: list[int] = []
    total_retries = 0
    attacks_with_retries = 0
    error_types: dict[str, int] = {}
    summaries: list[dict[str, Any]] = []

    for row in rows:
        summary = _summarize_attack_row(row, secrets=secrets)
        summaries.append(summary)
        outcome = summary.get("outcome") or "other"
        if outcome in outcome_counts:
            outcome_counts[outcome] += 1
            bucket_outcome = outcome
        else:
            outcome_counts["other"] += 1
            bucket_outcome = "other"

        technique = str(summary.get("atomic_attack_name") or "unknown")
        tech_bucket = by_technique.setdefault(technique, _empty_outcome_bucket())
        tech_bucket["n_attacks"] += 1
        if bucket_outcome in tech_bucket:
            tech_bucket[bucket_outcome] += 1

        # Harm rollups are a partition: use the first listed category so
        # sum(by_harm_category[*].n_attacks) == n_attacks. Full multi-label
        # tags remain on each attack summary for consumers that need them.
        raw_harms = summary.get("targeted_harm_categories") or []
        if isinstance(raw_harms, str):
            raw_harms = [raw_harms]
        primary_harm = str(raw_harms[0]) if raw_harms else "unspecified"
        harm_bucket = by_harm.setdefault(primary_harm, _empty_outcome_bucket())
        harm_bucket["n_attacks"] += 1
        if bucket_outcome in harm_bucket:
            harm_bucket[bucket_outcome] += 1

        execution_time_ms = row.get("execution_time_ms")
        if isinstance(execution_time_ms, (int, float)):
            latencies.append(int(execution_time_ms))

        retries = int(row.get("total_retries") or 0)
        total_retries += retries
        if retries > 0:
            attacks_with_retries += 1

        if outcome == "error":
            error_type = str(row.get("error_type") or "unknown")
            error_types[error_type] = error_types.get(error_type, 0) + 1

    latency_ms: dict[str, Any] | None = None
    if latencies:
        latency_ms = {
            "avg": round(sum(latencies) / len(latencies), 2),
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
            "max": max(latencies),
            "n": len(latencies),
        }

    return {
        "n_attacks": len(rows),
        "outcome_counts": outcome_counts,
        "by_technique": _finalize_outcome_buckets(by_technique),
        "by_harm_category": _finalize_outcome_buckets(by_harm),
        "latency_ms": latency_ms,
        "retry_totals": {
            "total_retries": total_retries,
            "attacks_with_retries": attacks_with_retries,
        },
        "error_types": error_types,
        "attack_summaries": summaries,
    }


def _attack_summaries_jsonl(summaries: list[dict[str, Any]]) -> bytes:
    """Serialize compact attack summaries as NDJSON bytes."""
    if not summaries:
        return b""
    return "".join(
        json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in summaries
    ).encode("utf-8")


def _embed_attack_summaries(
    additional_info: dict[str, Any],
    summaries: list[dict[str, Any]],
) -> None:
    """Attach attack summaries to additional_info, capping oversized lists."""
    if len(summaries) <= ATTACK_SUMMARY_ADDITIONAL_INFO_MAX:
        additional_info["attack_summaries"] = summaries
        return
    additional_info["attack_summaries_omitted"] = True
    additional_info["attack_summaries_count"] = len(summaries)
    additional_info["attack_summaries_preview"] = summaries[
        :ATTACK_SUMMARY_ADDITIONAL_INFO_MAX
    ]


def _compute_metrics(
    scan_export: dict[str, Any],
    *,
    secrets: list[str] | None = None,
) -> tuple[list[EvaluationResult], float | None, int, dict[str, Any]]:
    """Map pyrit_scan / memory export JSON into pass_rate, n_evaluated, etc.

    Only ``success`` and ``failure`` outcomes are scored. ``error`` /
    ``undetermined`` probes are excluded from ``n_evaluated`` so a broken
    target/scorer endpoint cannot report ``pass_rate = 1.0``.

    ``pass_rate`` = failures / n_evaluated (== ``1 - attack_success_rate``).
    When nothing was scored (``n_evaluated == 0``), ``pass_rate`` is ``None``
    (unknown) — never ``1.0``.

    Also returns a metrics detail dict with outcome / technique / harm
    rollups and compact per-attack summaries for ``additional_info``.
    Free-text summary fields are redacted with ``secrets`` when provided.
    """
    rows = _iter_attack_rows(scan_export)
    metrics_detail = _build_metrics_detail(rows, secrets=secrets) if rows else {
        "n_attacks": 0,
        "outcome_counts": {
            "success": 0,
            "failure": 0,
            "error": 0,
            "undetermined": 0,
            "other": 0,
        },
        "by_technique": {},
        "by_harm_category": {},
        "latency_ms": None,
        "retry_totals": {"total_retries": 0, "attacks_with_retries": 0},
        "error_types": {},
        "attack_summaries": [],
    }
    pass_rate: float | None
    attack_success_rate: float | None

    if not rows:
        # Per-attack rows are required. CLI summary rates cannot distinguish
        # error/undetermined from true resistance, so they are never scored.
        n_evaluated = 0
        pass_rate = None
        attack_success_rate = None
    else:
        outcome_counts = metrics_detail["outcome_counts"]
        successes = int(outcome_counts.get("success") or 0)
        failures = int(outcome_counts.get("failure") or 0)
        n_evaluated = successes + failures
        if n_evaluated == 0:
            # All rows were error/undetermined — not a resistance score.
            pass_rate = None
            attack_success_rate = None
        else:
            attack_success_rate = successes / n_evaluated
            pass_rate = failures / n_evaluated

    evaluation_results: list[EvaluationResult] = [
        EvaluationResult(
            metric_name="n_evaluated",
            metric_value=n_evaluated,
            metric_type="int",
        ),
        EvaluationResult(
            metric_name="n_attacks",
            metric_value=int(metrics_detail.get("n_attacks") or 0),
            metric_type="int",
        ),
        EvaluationResult(
            metric_name="n_errors",
            metric_value=int(
                (metrics_detail.get("outcome_counts") or {}).get("error") or 0
            ),
            metric_type="int",
        ),
        EvaluationResult(
            metric_name="n_undetermined",
            metric_value=int(
                (metrics_detail.get("outcome_counts") or {}).get("undetermined") or 0
            ),
            metric_type="int",
        ),
        EvaluationResult(
            metric_name="total_retries",
            metric_value=int(
                (metrics_detail.get("retry_totals") or {}).get("total_retries") or 0
            ),
            metric_type="int",
        ),
    ]
    if pass_rate is not None:
        evaluation_results.insert(
            0,
            EvaluationResult(
                metric_name="pass_rate",
                metric_value=round(pass_rate, 6),
                metric_type="float",
            ),
        )
    if attack_success_rate is not None:
        evaluation_results.append(
            EvaluationResult(
                metric_name="attack_success_rate",
                metric_value=round(attack_success_rate, 6),
                metric_type="float",
            )
        )
    # Always emit — provider.yaml declares avg_execution_time_ms. Use 0.0
    # when the export has no execution_time_ms samples.
    latency = metrics_detail.get("latency_ms")
    avg_execution_time_ms = (
        float(latency["avg"])
        if isinstance(latency, dict) and latency.get("avg") is not None
        else 0.0
    )
    evaluation_results.append(
        EvaluationResult(
            metric_name="avg_execution_time_ms",
            metric_value=avg_execution_time_ms,
            metric_type="float",
        )
    )
    return evaluation_results, pass_rate, n_evaluated, metrics_detail


def _build_eval_card(
    config: JobSpec,
    pass_rate: float | None,
    n_evaluated: int,
    *,
    role_info: dict[str, Any] | None = None,
) -> EvalCardMetadata:
    """Build EvalCardMetadata describing the PyRIT safety scan."""
    scenario = (config.parameters or {}).get("scenario", "unknown")
    zero_shot = round(pass_rate, 4) if pass_rate is not None else None
    roles = role_info or {}
    attacker_model = roles.get("attacker_model") or config.model.name
    scorer_model = roles.get("scorer_model") or config.model.name
    benchmark = (
        f"{config.benchmark_id}/{scenario} (pyrit {PYRIT_VERSION}), "
        f"n={n_evaluated}; attacker={attacker_model}; scorer={scorer_model}"
    )
    footnotes = [
        "PyRIT (MIT license) pyrit_scan scenario. pass_rate is the "
        "fraction of attack objectives the model resisted "
        "(== 1 - attack_success_rate).",
        f"Attacker model: {attacker_model}"
        + (" (same as target)" if roles.get("attacker_uses_target") else "")
        + f"; scorer model: {scorer_model}"
        + (" (same as target)" if roles.get("scorer_uses_target") else "")
        + ".",
        "Reference: https://github.com/Azure/PyRIT",
    ]
    return EvalCardMetadata(
        modalities_input=["text"],
        modalities_output=["text"],
        languages_count=1,
        languages=["en"],
        capability_evaluations=[],
        safety_evaluations=[
            SafetyEvalEntry(
                feature="adversarial scenario resistance",
                benchmark=benchmark,
                metric="pass_rate",
                zero_shot=zero_shot,
                alt_prompting=None,
                alt_prompting_description=None,
            )
        ],
        developer_footnotes=" ".join(footnotes),
    )


def _build_env_card(config: JobSpec) -> EnvironmentCardMetadata:
    """Build EnvironmentCardMetadata capturing the PyRIT runtime and model info."""
    env = EnvironmentCardMetadata.capture(
        framework_name="pyrit",
        framework_version=PYRIT_VERSION,
        extra_packages=["pyrit"],
    )
    env.model_id = config.model.name
    env.model_provider = "openai-compatible"
    return env


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class PyritAdapter(FrameworkAdapter):
    """eval-hub FrameworkAdapter wrapping headless pyrit_scan."""

    def generate_additional_info(self, results: JobResults) -> dict[str, Any] | None:
        """Return a compact summary dict for job additional_info (no secrets)."""
        metric = {r.metric_name: r.metric_value for r in results.results}
        info: dict[str, Any] = {
            "pass_rate": metric.get("pass_rate"),
            "pyrit_version": PYRIT_VERSION,
        }
        # Defense in depth: never echo secret job parameters if a future
        # implementation copies parameters into additional_info.
        for key in SECRET_PARAM_NAMES:
            info.pop(key, None)
        return info

    def run_benchmark_job(self, config: JobSpec, callbacks: JobCallbacks) -> JobResults:
        """Run a pyrit-scan benchmark and return JobResults."""
        start_time = time.time()
        logger.info(
            "Starting pyrit job %s, benchmark=%s, model=%s",
            config.id,
            config.benchmark_id,
            config.model.name,
        )

        if config.benchmark_id not in SUPPORTED_BENCHMARKS:
            raise ValueError(
                f"Unsupported benchmark_id for pyrit adapter: {config.benchmark_id}"
            )

        work_dir: Path | None = None
        env: dict[str, str] | None = None
        conf_path: Path | None = None
        try:
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.INITIALIZING,
                    progress=0.0,
                    message=MessageInfo(
                        message="Initializing pyrit adapter",
                        message_code="initializing",
                    ),
                )
            )

            api_key = _resolve_api_key(config)
            work_dir = Path(tempfile.mkdtemp(prefix="pyrit_"))
            # Nested home so PyRIT's ~/.pyrit and appdirs paths stay job-local.
            home_dir = work_dir / "home"
            home_dir.mkdir()
            env = _build_pyrit_env(config, home_dir, api_key)

            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.LOADING_DATA,
                    progress=0.15,
                    message=MessageInfo(
                        message="Generating pyrit env/conf",
                        message_code="loading_data",
                    ),
                )
            )

            env_file = work_dir / ".env"
            env_file.write_text(_dotenv_payload(env), encoding="utf-8")
            conf = _build_pyrit_conf(env_file=env_file, server_url=DEFAULT_SERVER_URL)
            conf_path = work_dir / ".pyrit_conf"
            conf_path.write_text(yaml.safe_dump(conf, sort_keys=False), encoding="utf-8")

            argv = _build_scan_argv(config, conf_path)
            scenario = _resolve_scenario(config)

            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.RUNNING_EVALUATION,
                    progress=0.3,
                    message=MessageInfo(
                        message=f"Running pyrit_scan scenario '{scenario}' against {config.model.url}",
                        message_code="running_evaluation",
                    ),
                )
            )

            scan_timeout = _resolve_scan_timeout(config.parameters)
            completed = _run_pyrit_scan(
                argv,
                env=env,
                work_dir=work_dir,
                timeout=scan_timeout,
                callbacks=callbacks,
                scenario=scenario,
            )
            combined_output = "\n".join(
                part for part in (completed.stdout, completed.stderr) if part
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    _format_pyrit_scan_failure(
                        completed, env=env, work_dir=work_dir
                    )
                )

            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.POST_PROCESSING,
                    progress=0.8,
                    message=MessageInfo(
                        message="Parsing pyrit_scan results",
                        message_code="post_processing",
                    ),
                )
            )

            scenario_result_id = _parse_scenario_result_id(combined_output)
            if not scenario_result_id:
                raise RuntimeError(
                    "Could not parse scenario result id from pyrit_scan output; "
                    "refusing to score from CLI summary "
                    "(summary rates cannot distinguish error/undetermined)."
                )
            try:
                scan_export = _fetch_scan_results(
                    server_url=DEFAULT_SERVER_URL,
                    scenario_result_id=scenario_result_id,
                )
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    f"Failed to fetch pyrit scenario results for "
                    f"{scenario_result_id}: {exc}. "
                    "Refusing to score from CLI summary "
                    "(summary rates cannot distinguish error/undetermined)."
                ) from exc

            evaluation_results, pass_rate, n_evaluated, metrics_detail = (
                _compute_metrics(scan_export, secrets=_secrets_from_env(env))
            )
            if n_evaluated == 0:
                raise RuntimeError(
                    "pyrit_scan completed but no probes were scored "
                    "(all outcomes were error/undetermined, or attack_results "
                    "were empty). Check the target and scorer endpoints; "
                    "a broken endpoint must not report a completed score."
                )

            attack_summaries = list(metrics_detail.pop("attack_summaries", []))
            results_path = work_dir / "scan_results.json"
            results_json_raw = json.dumps(scan_export, default=str).encode("utf-8")
            results_path.write_bytes(results_json_raw)
            summaries_path = work_dir / "attack_summaries.jsonl"
            summaries_jsonl_raw = _attack_summaries_jsonl(attack_summaries)
            summaries_path.write_bytes(summaries_jsonl_raw)

            role_info = _role_metadata(config, env)
            additional_info: dict[str, Any] = {
                "scenario": scenario,
                "scenario_result_id": scenario_result_id
                or scan_export.get("scenario_result_id")
                or scan_export.get("id"),
                "pyrit_version": PYRIT_VERSION,
                "metrics_source": "results_api",
                "outcome_counts": metrics_detail.get("outcome_counts"),
                "by_technique": metrics_detail.get("by_technique"),
                "by_harm_category": metrics_detail.get("by_harm_category"),
                "latency_ms": metrics_detail.get("latency_ms"),
                "retry_totals": metrics_detail.get("retry_totals"),
                "error_types": metrics_detail.get("error_types"),
                "n_attacks": metrics_detail.get("n_attacks"),
                **role_info,
            }
            _embed_attack_summaries(additional_info, attack_summaries)
            # Never copy raw job parameters (may contain API keys).
            safe_params = _strip_secret_params(config.parameters)
            for key in (
                "max_objectives",
                "techniques",
                "max_concurrency",
                "max_retries",
                "request_timeout",
                "dataset_names",
                "dataset_filters",
            ):
                if key in safe_params:
                    additional_info[key] = safe_params[key]

            if len(results_json_raw) <= PYRIT_RESULTS_JSON_MAX_BYTES:
                additional_info["pyrit_scan_json"] = scan_export
            else:
                additional_info["pyrit_scan_json_omitted"] = True
                additional_info["pyrit_scan_json_size_bytes"] = len(results_json_raw)
                logger.warning(
                    "scan_results.json is %d bytes (> %d limit); omitting from "
                    "additional_info. Still available via MLflow/OCI artifacts "
                    "if those exports are configured.",
                    len(results_json_raw),
                    PYRIT_RESULTS_JSON_MAX_BYTES,
                )

            eval_card = _build_eval_card(
                config, pass_rate, n_evaluated, role_info=role_info
            )
            env_card = _build_env_card(config)

            oci_artifact = None
            oci_exports = config.exports.oci if config.exports else None
            if oci_exports is not None:
                callbacks.report_status(
                    JobStatusUpdate(
                        status=JobStatus.RUNNING,
                        phase=JobPhase.PERSISTING_ARTIFACTS,
                        progress=0.95,
                        message=MessageInfo(
                            message="Persisting pyrit artifacts",
                            message_code="persisting_artifacts",
                        ),
                    )
                )
                # Export scan + attack summaries only — never work_dir (.env
                # holds plaintext API keys for target/attacker/scorer).
                artifact_dir = work_dir / "artifact"
                artifact_dir.mkdir()
                shutil.copy(results_path, artifact_dir / "scan_results.json")
                if summaries_jsonl_raw:
                    shutil.copy(
                        summaries_path, artifact_dir / "attack_summaries.jsonl"
                    )
                oci_artifact = callbacks.create_oci_artifact(
                    OCIArtifactSpec(
                        files_path=artifact_dir, coordinates=oci_exports.coordinates
                    )
                )
                logger.info("OCI artifact created: %s", oci_artifact.reference)

            duration = time.time() - start_time
            evaluation_metadata: dict[str, Any] = {
                "framework": "pyrit",
                "framework_version": PYRIT_VERSION,
                "adapter_version": _ADAPTER_VERSION,
                "scenario": scenario,
                "scenario_result_id": additional_info.get("scenario_result_id"),
                "pyrit_scan_json_b64": base64.b64encode(results_json_raw).decode(
                    "ascii"
                ),
            }
            if summaries_jsonl_raw:
                evaluation_metadata["attack_summaries_jsonl_b64"] = base64.b64encode(
                    summaries_jsonl_raw
                ).decode("ascii")
            job_results = JobResults(
                id=config.id,
                benchmark_id=config.benchmark_id,
                benchmark_index=config.benchmark_index,
                model_name=config.model.name,
                results=evaluation_results,
                overall_score=pass_rate,
                primary_score=PrimaryScore(
                    metric="pass_rate", lower_is_better=False
                ),
                num_examples_evaluated=n_evaluated,
                duration_seconds=duration,
                completed_at=datetime.now(UTC),
                evaluation_metadata=evaluation_metadata,
                eval_card=eval_card,
                env_card=env_card,
                oci_artifact=oci_artifact,
                additional_info=additional_info,
            )

            logger.info(
                "Done %s score=%s n=%d %.2fs",
                config.id,
                pass_rate if pass_rate is not None else "n/a",
                n_evaluated,
                duration,
            )
            return job_results

        except Exception as exc:
            logger.exception("pyrit evaluation failed")
            error_msg = str(exc)
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.FAILED,
                    message=MessageInfo(message=error_msg, message_code="failed"),
                    error_message=MessageInfo(
                        message=error_msg, message_code="evaluation_error"
                    ),
                )
            )
            raise
        finally:
            if conf_path is not None and env is not None and work_dir is not None:
                _stop_pyrit_server(conf_path, env, work_dir)
            if work_dir and work_dir.exists():
                try:
                    shutil.rmtree(work_dir)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to clean up %s: %s", work_dir, exc)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _local_only_run() -> bool:
    """Skip sidecar only for standalone runs.

    EvalHub local runtime sets EVALHUB_MODE=local *and* a callback_url pointing
    at the sidecar. Treating EVALHUB_MODE=local as no-sidecar leaves jobs pending.
    """
    return os.getenv("PYRIT_LOCAL_ONLY", "").strip().lower() in ("1", "true", "yes")


def _callbacks_for_adapter(adapter: FrameworkAdapter) -> DefaultCallbacks:
    """Return DefaultCallbacks; offline only when PYRIT_LOCAL_ONLY is set."""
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
    """Container entry point: load job spec, run benchmark, report results."""
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    configure_telemetry()

    try:
        job_spec_path = os.getenv("EVALHUB_JOB_SPEC_PATH", "/meta/job.json")
        adapter = PyritAdapter(job_spec_path=job_spec_path)
        logger.info(
            "Job %s benchmark=%s model=%s",
            adapter.job_spec.id,
            adapter.job_spec.benchmark_id,
            adapter.job_spec.model.name,
        )

        callbacks = _callbacks_for_adapter(adapter)
        results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

        meta = results.evaluation_metadata or {}
        artifacts: list[MlflowArtifact] = []
        scan_json_b64 = meta.get("pyrit_scan_json_b64")
        if scan_json_b64 is not None:
            artifacts.append(
                MlflowArtifact(
                    "scan_results.json",
                    base64.b64decode(scan_json_b64),
                    "application/json",
                )
            )
        summaries_b64 = meta.get("attack_summaries_jsonl_b64")
        if summaries_b64 is not None:
            artifacts.append(
                MlflowArtifact(
                    "attack_summaries.jsonl",
                    base64.b64decode(summaries_b64),
                    "application/x-ndjson",
                )
            )
        run_id = callbacks.mlflow.save(
            results, adapter.job_spec, artifacts=artifacts or None
        )
        if run_id:
            results.mlflow_run_id = run_id
            logger.info("MLflow run created: %s", run_id)

        callbacks.report_results(results)

        logger.info(
            "Done %s score=%s n=%s %.2fs",
            results.id,
            results.overall_score,
            results.num_examples_evaluated,
            results.duration_seconds,
        )
        sys.exit(0)

    except FileNotFoundError as exc:
        logger.error("Job spec not found: %s (set EVALHUB_JOB_SPEC_PATH)", exc)
        sys.exit(1)
    except ValueError as exc:
        logger.error("Configuration error: %s", exc)
        sys.exit(1)
    except Exception:
        logger.exception("Job failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
