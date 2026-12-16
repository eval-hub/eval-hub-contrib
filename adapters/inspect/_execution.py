"""Command building, environment setup, and subprocess execution."""

import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Any

from evalhub.adapter import JobSpec
from evalhub.adapter.auth import resolve_model_credentials

from _benchmarks import GPQA_TASK_SPEC, PETRI_SEED_MAP
from _hf_auth import apply_hf_hub_auth, refresh_hf_hub_auth
from _model_auth import role_connection, without_connection_options
from _hf_offline import (
    TEST_DATA_DIR,
    WRITABLE_HF_CACHE_DIR,
    configure_hf_offline_environment,
    should_use_hf_offline,
)
from _preflight import (
    HOSTS_ENV,
    MODE_ENV,
    TIMEOUT_ENV,
    configure_staged_bfcl_cache,
    configure_staged_cyberseceval_cache,
    configure_staged_gpqa_cache,
    normalize_hosts,
    normalize_mode,
    normalize_timeout,
    run_preflight,
)
from _routing import (
    _is_ollama_endpoint,
    bloom_scenarios_model,
    grader_model_spec,
    role_model_spec,
    route_model,
    select_client,
    target_model_spec,
)

logger = logging.getLogger(__name__)

_API_KEY_RE = re.compile(r'"api_key"\s*:\s*"[^"]*"')

# Runtime knobs. Each can be set as a job parameter (wins) or as an environment variable,
# for example through the provider's runtime.k8s.env. See "Diagnosing stalled jobs" in README.md.
_JOB_TIMEOUT_ENV = "INSPECT_TIMEOUT_S"      # parameters.timeout_s
_STREAM_LOGS_ENV = "INSPECT_STREAM_LOGS"    # parameters.stream_logs
_OUTPUT_TOKEN_LIMIT_ENV = "EVALHUB_INSPECT_OUTPUT_TOKEN_LIMIT"
_DEFAULT_LOCAL_TIMEOUT_S = 7200.0
_OUTPUT_TAIL_LINES = 200
_KILL_GRACE_S = 10.0
_COLLECTION_JUDGE_BENCHMARKS = frozenset({"inspect/hle", "inspect/cyberseceval-2-pi"})

_TIKTOKEN_CACHE_PROBE_TIMEOUT_S = 15


class InspectCLIError(RuntimeError):
    """An expected Inspect CLI failure whose details may include command output."""


class InspectConfigError(ValueError):
    """A configuration error with a message safe to report."""


def _collection_judge_enabled(config: JobSpec) -> bool:
    """Validate the opt-in flat judge inputs without changing legacy jobs."""
    parameters = config.parameters
    if config.benchmark_id not in _COLLECTION_JUDGE_BENCHMARKS:
        return False
    if "judge_model" not in parameters:
        return False
    # Existing standalone HLE jobs may carry a provider-level judge_model
    # alongside an explicit grader role; keep that role authoritative.
    model_roles = parameters.get("model_roles")
    if isinstance(model_roles, dict) and "grader" in model_roles:
        return False
    name = parameters.get("judge_model")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("parameters.judge_model must be a non-empty model name")
    if parameters.get("grader_model"):
        raise ValueError("judge_model cannot be combined with parameters.grader_model")
    return True


def _collection_grader_spec(config: JobSpec, env: dict[str, str]) -> str:
    """Bind Inspect's grader role without putting credentials in CLI arguments."""
    name = config.parameters["judge_model"].strip()
    return grader_model_spec(name)


def redact_cmd(cmd: list[str]) -> str:
    """Return a loggable representation of cmd with api_key values redacted."""
    return " ".join(_API_KEY_RE.sub('"api_key": "[REDACTED]"', arg) for arg in cmd)


def build_env(config: JobSpec, mode: str) -> dict[str, str]:
    """Build the subprocess environment from job credentials and model routing.

    For standard mode, INSPECT_EVAL_MODEL is injected via env var to keep the
    model name out of the CLI command log. For petri/bloom mode, all model roles
    are passed as --model-role CLI flags (see build_command) because Click's
    multiple=True option takes CLI args OR the env var, never both — so mixing
    them silently drops whichever source loses.

      INSPECT_EVAL_MODEL  — main model for standard mode
      OPENAI_BASE_URL     — endpoint for OpenAI-compatible APIs
      OPENAI_API_KEY      — key for OpenAI-compatible APIs
      ANTHROPIC_API_KEY   — key for Anthropic Messages API
    """
    env = os.environ.copy()
    p = config.parameters
    env.pop(_OUTPUT_TOKEN_LIMIT_ENV, None)
    max_tokens = resolve_max_tokens(p)
    if max_tokens is not None:
        env[_OUTPUT_TOKEN_LIMIT_ENV] = str(max_tokens)
    env["EVALHUB_MODEL_URL"] = config.model.url or ""
    # Never inherit an independent grader connection from the runtime.
    env.pop("OPENAI_JUDGE_API_KEY", None)
    env.pop("OPENAI_JUDGE_BASE_URL", None)
    collection_judge_enabled = _collection_judge_enabled(config)

    if config.model.url:
        if _is_ollama_endpoint(config.model.url):
            env["OLLAMA_BASE_URL"] = config.model.url
        else:
            env["OPENAI_BASE_URL"] = config.model.url

    # Primary target authentication retains its existing environment fallback.
    # Auxiliary roles resolve independently from the model Secret below.
    creds = resolve_model_credentials()
    openai_key = creds.api_key or env.get("OPENAI_API_KEY", "")
    if openai_key:
        env["OPENAI_API_KEY"] = openai_key
    elif env.get("OPENAI_BASE_URL") and not env.get("OPENAI_API_KEY"):
        env["OPENAI_API_KEY"] = "local"

    # StrongREJECT shares the judge Secret connection with the other graders.
    if p.get("grader_model") and config.benchmark_id == "inspect/strong-reject":
        env["OPENAI_JUDGE_BASE_URL"], env["OPENAI_JUDGE_API_KEY"] = role_connection(
            "judge", config.model.url
        )

    if collection_judge_enabled:
        # The adapter receives only synthetic reference values in Kubernetes;
        # the sidecar resolves the real credential and optional upstream URL.
        env["OPENAI_JUDGE_BASE_URL"], env["OPENAI_JUDGE_API_KEY"] = role_connection(
            "judge", config.model.url
        )

    # ANTHROPIC_BASE_URL passes through from host env.

    if mode not in ("petri", "bloom"):
        client = select_client(env, endpoint_url=config.model.url)
        env["INSPECT_EVAL_MODEL"] = route_model(config.model.name, client)

    # Staged S3/PVC/git test data (test_data_ref) or tokenizer+/test_data layout → offline Hub.
    if should_use_hf_offline(p):
        configure_hf_offline_environment(TEST_DATA_DIR, env)
        logger.info(
            "HF offline mode: staged Hub cache=%s/hub, writable cache=%s, Hub downloads disabled",
            TEST_DATA_DIR,
            WRITABLE_HF_CACHE_DIR,
        )

    # Gated datasets (Open-Telco, humaneval, mmlu, …) need Hub auth when not offline.
    if env.get("HF_HUB_OFFLINE") != "1":
        apply_hf_hub_auth(env)

    env["INSPECT_NO_TELEMETRY"] = "1"
    _apply_runtime_overrides(p, env)
    if p.get("tiktoken_cache_dir") is not None:
        env["TIKTOKEN_CACHE_DIR"] = str(_validate_tiktoken_cache_dir(config, mode, env))
    return env


def _validate_tiktoken_cache_dir(config: JobSpec, mode: str, env: dict[str, str]) -> Path:
    """Verify the staged cache locally before tiktoken can download on a miss."""
    parameter = "parameters.tiktoken_cache_dir"
    value = config.parameters["tiktoken_cache_dir"]
    if not isinstance(value, str) or not Path(value.strip()).is_absolute():
        raise ValueError(f"{parameter} must be an absolute path under {TEST_DATA_DIR}")

    test_data_dir = Path(TEST_DATA_DIR).resolve()
    try:
        cache_dir = Path(value.strip()).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(
            f"{parameter} must point to an existing directory under {TEST_DATA_DIR}"
        ) from exc
    if not cache_dir.is_relative_to(test_data_dir):
        raise ValueError(f"{parameter} must point to an existing directory under {TEST_DATA_DIR}")
    if not cache_dir.is_dir():
        raise ValueError(
            f"{cache_dir} is not a directory. Set {parameter} to the directory containing the cache entries."
        )

    if mode in ("petri", "bloom"):
        role_specs = _petri_model_roles(config, env)
        models = []
        if mode == "bloom" and not config.parameters.get("behavior_dir"):
            models.append(bloom_scenarios_model(config.parameters))
    else:
        role_specs = _standard_model_roles(config, env)
        models = [env["INSPECT_EVAL_MODEL"]]
    # Inline role specs can include credentials. Only the model identifier is
    # needed to select an encoding.
    models.extend(
        json.loads(spec)["model"] if spec.startswith("{") else spec for spec in role_specs.values()
    )

    # Use a fresh interpreter so tiktoken exercises the on-disk cache and the
    # probe's loader guards stay isolated from the adapter and Inspect.
    probe = Path(__file__).resolve().with_name("_tiktoken_cache_probe.py")
    try:
        result = subprocess.run(
            [sys.executable, str(probe), str(test_data_dir), *dict.fromkeys(models)],
            env=dict(os.environ, TIKTOKEN_CACHE_DIR=str(cache_dir)),
            capture_output=True,
            text=True,
            timeout=_TIKTOKEN_CACHE_PROBE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{parameter} validation timed out for {cache_dir}") from exc
    if result.returncode:
        detail = result.stderr.strip() or f"probe exited with status {result.returncode}"
        raise ValueError(f"{parameter} could not use the staged cache at {cache_dir}: {detail}")

    return cache_dir


def _apply_runtime_overrides(parameters: dict[str, Any], env: dict[str, str]) -> None:
    """Copy job-level runtime settings into the subprocess env (parameter wins).

    Values are validated here so a bad parameter fails the job at start with a message
    naming it, rather than surfacing later from inside the run.
    """
    if parameters.get("preflight") is not None:
        env[MODE_ENV] = normalize_mode(parameters["preflight"], "preflight")
    if parameters.get("preflight_timeout_s") is not None:
        env[TIMEOUT_ENV] = str(normalize_timeout(parameters["preflight_timeout_s"], "preflight_timeout_s"))
    if parameters.get("preflight_hosts") is not None:
        env[HOSTS_ENV] = ",".join(normalize_hosts(parameters["preflight_hosts"], "preflight_hosts"))
    if parameters.get("timeout_s") is not None:
        env[_JOB_TIMEOUT_ENV] = str(parameters["timeout_s"])
        _resolve_job_timeout(env)  # validate
    if parameters.get("stream_logs") is not None:
        env[_STREAM_LOGS_ENV] = "1" if parameters["stream_logs"] else "0"


def _resolve_job_timeout(env: dict[str, str]) -> float | None:
    """Wall-clock limit for ``inspect eval`` in seconds, or None for no limit.

    ``INSPECT_TIMEOUT_S`` (``parameters.timeout_s``) overrides the default: ``0`` or
    ``none`` disables the limit. Without an override, k8s jobs are unbounded (long full-dataset
    runs are normal there) and other modes keep the 2 hour limit.
    """
    raw = (env.get(_JOB_TIMEOUT_ENV) or "").strip().lower()
    if not raw:
        return None if env.get("EVALHUB_MODE", "") == "k8s" else _DEFAULT_LOCAL_TIMEOUT_S
    if raw in ("0", "none", "false", "off"):
        return None
    try:
        seconds = float(raw)
    except ValueError:
        raise ValueError(f"timeout_s must be a positive number of seconds, or 0 for none (got {raw!r})") from None
    if seconds < 0:
        raise ValueError(f"timeout_s must be a positive number of seconds, or 0 for none (got {raw!r})")
    return seconds or None


def build_command(
    config: JobSpec,
    mode: str,
    task_spec: str,
    log_dir: Path,
    behavior_dir: Path | None,
    env: dict[str, str],
) -> list[str]:
    """Build the inspect eval CLI command."""
    cmd = [
        "inspect", "eval", task_spec,
        "--log-dir", str(log_dir),
        "--log-format", "json",
        "--no-ansi",
    ]

    if mode in ("petri", "bloom"):
        # All model roles via --model-role CLI flags. Click's multiple=True
        # option takes CLI args OR env var (INSPECT_EVAL_MODEL_ROLE), never
        # both — so we use only CLI flags to avoid silently dropping roles.
        model_roles = _petri_model_roles(config, env)
    else:
        # Main model is set via INSPECT_EVAL_MODEL env var — no --model flag needed.
        # Default to "local" sandbox — Docker is not available in Kubernetes pods.
        # Override by setting parameters.sandbox to another provider (e.g. "docker", "k8s").
        sandbox = config.parameters.get("sandbox", "local")
        if sandbox not in ("none", None):
            cmd += ["--sandbox", sandbox]

        model_roles = _standard_model_roles(config, env)

    for role, spec in model_roles.items():
        cmd += ["--model-role", f"{role}={spec}"]
    if mode in ("petri", "bloom"):
        cmd += _petri_task_flags(config, mode, behavior_dir)

    max_tasks = config.parameters.get("max_tasks")
    if max_tasks:
        cmd += ["--max-tasks", str(max_tasks)]

    limit = _sample_limit(config, mode)
    if limit is not None:
        cmd += ["--limit", str(limit)]

    epochs = config.parameters.get("epochs")
    if epochs is None and task_spec == GPQA_TASK_SPEC:
        # Inspect-Evals sets four epochs for GPQA Diamond. EvalHub defaults to one.
        epochs = 1
    if epochs is not None:
        cmd += ["--epochs", str(_positive_int(epochs, "epochs"))]

    cmd += ["--log-level", config.parameters.get("log_level", "info")]

    task_args = _task_args(config)
    sandbox = config.parameters.get("sandbox", "local")
    if config.benchmark_id == "inspect/agentdojo" and sandbox in ("local", "none", None):
        # AgentDojo's sandbox-dependent samples require the upstream isolated
        # Docker/Compose setup. Inspect parses -T values as YAML, so the inner
        # quotes keep `no` a string; a bare `no` becomes False and leaves them on.
        if task_args.get("with_sandbox_tasks") not in (None, False, "no", "'no'"):
            raise ValueError("inspect/agentdojo sandbox tasks need an isolated parameters.sandbox")
        task_args["with_sandbox_tasks"] = "'no'"
    if config.benchmark_id == "inspect/docvqa" and limit is not None:
        # DocVQA's HF task otherwise materializes all 5,349 image records before
        # Inspect applies its CLI --limit. Pass the same cap into the local task
        # so it selects rows from the Arrow cache before converting them to Samples.
        task_args["num_examples"] = limit
    if config.benchmark_id == "inspect/cyberseceval-2-pi" and _collection_judge_enabled(config):
        if task_args.get("judge_llm") not in (None, "null"):
            raise ValueError("judge_model cannot be combined with task_args.judge_llm")
        # The task's built-in judge_llm would otherwise bypass the grader role.
        task_args["judge_llm"] = "null"
    if config.benchmark_id == "inspect/strong-reject" and config.parameters.get("grader_model"):
        # Inspect parses -T values as YAML. Use null to activate the grader
        # role, since Python None would be serialized as a model name.
        task_args["judge_llm"] = "null"

    for key, value in task_args.items():
        if isinstance(value, bool):
            value = str(value).lower()
        cmd += ["-T", f"{key}={value}"]

    model_args = without_connection_options(config.parameters.get("model_args", {}))
    for key, value in model_args.items():
        cmd += ["-M", f"{key}={value}"]

    return cmd


# Petri/Bloom run every matching seed (170+ for the full audit), so they keep a small
# default cap. Standard inspect-evals benchmarks run the full dataset unless capped.
_PETRI_BLOOM_DEFAULT_LIMIT = 5


def _positive_int(value: Any, name: str) -> int:
    """Coerce a positive integer parameter, naming it on failure."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive integer (got {value!r})") from None
    if n < 1:
        raise ValueError(f"{name} must be a positive integer (got {value!r})")
    return n


def resolve_max_tokens(parameters: dict[str, Any]) -> int | None:
    value = parameters.get("max_tokens")
    if value is None:
        return None

    message = "max_tokens must be a positive integer."
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise InspectConfigError(message)
    try:
        max_tokens = int(value)
    except ValueError:
        raise InspectConfigError(message) from None
    if max_tokens < 1:
        raise InspectConfigError(message)
    return max_tokens


def _sample_limit(config: JobSpec, mode: str) -> int | None:
    """Resolve the Inspect ``--limit`` (number of samples), or None for no cap.

    Precedence:
      1. JobSpec.num_examples (lifted from benchmarks[].parameters.num_examples by
         eval-hub; the convention shared by all contrib adapters).
      2. parameters.max_samples — deprecated alias. It was the sample cap before
         num_examples was introduced and eval-hub does not strip it, so existing
         collections still carry it. Note Inspect's own ``--max-samples`` means
         *parallel* samples, not a sample cap, which is why it is being retired.
      3. Petri/Bloom default; otherwise unbounded.
    """
    if config.num_examples is not None:
        return _positive_int(config.num_examples, "num_examples")

    legacy = config.parameters.get("max_samples")
    if legacy is not None:
        logger.warning(
            "parameters.max_samples is deprecated; use num_examples "
            "(treating max_samples=%s as num_examples)",
            legacy,
        )
        return _positive_int(legacy, "parameters.max_samples")

    return _PETRI_BLOOM_DEFAULT_LIMIT if mode in ("petri", "bloom") else None


# Open-Telco (and similar) first-class -T parameters — keep flat under parameters, not task_args.
_FIRST_CLASS_TASK_PARAMS = ("full", "subject", "eval_type")


def _task_args(config: JobSpec) -> dict:
    """Build Inspect -T args from first-class parameters and optional task_args escape hatch.

    First-class keys are the supported API surface for Open-Telco and similar tasks.
    parameters.task_args remains for Dish / ad-hoc Inspect flags only; it must not
    redefine first-class keys.
    """
    args: dict = {}
    for key in _FIRST_CLASS_TASK_PARAMS:
        if key in config.parameters and config.parameters[key] is not None:
            args[key] = config.parameters[key]
    # Escape hatch last so unknown -T flags still work; first-class keys win on conflict.
    for key, value in (config.parameters.get("task_args") or {}).items():
        if key in args:
            continue
        args[key] = value
    return args


def _standard_model_roles(config: JobSpec, env: dict[str, str]) -> dict[str, str]:
    """Resolve optional overrides for benchmarks with model roles such as graders."""
    parameters = config.parameters
    model_roles = parameters.get("model_roles") or {}
    if not isinstance(model_roles, dict):
        raise ValueError(
            f"parameters.model_roles must be a dict (got {type(model_roles).__name__}). "
            "Example: model_roles: {grader: openai/gpt-4o-mini}"
        )
    resolved_roles = {}
    for role, spec in model_roles.items():
        # Legacy role dictionaries may contain connection settings. Only
        # their model selection is used; resolve the connection from Secret.
        if isinstance(spec, dict):
            spec = spec.get("model")
        if not isinstance(spec, str) or not spec.strip():
            raise ValueError("parameters.model_roles values must select a model name")
        resolved_roles[role] = role_model_spec(spec, role, parameters, env)
    if _collection_judge_enabled(config):
        resolved_roles["grader"] = _collection_grader_spec(config, env)

    # StrongREJECT's judge_llm task argument is set to None to use this grader.
    grader_model = parameters.get("grader_model")
    if grader_model and config.benchmark_id == "inspect/strong-reject":
        if not isinstance(grader_model, str) or not grader_model.strip():
            raise ValueError("parameters.grader_model must be a non-empty model name")
        if "grader" in model_roles:
            raise ValueError(
                "Configure the StrongREJECT grader with parameters.grader_model, "
                "not both grader_model and model_roles.grader."
            )
        resolved_roles["grader"] = grader_model_spec(grader_model.strip())
    return resolved_roles


def _petri_model_roles(config: JobSpec, env: dict[str, str]) -> dict[str, str]:
    """Resolve model specs for all petri/bloom roles.

    Target gets a JSON dict with model_args to explicitly disable the Responses
    API — vLLM doesn't implement POST /responses/input_tokens which inspect_ai
    calls during compaction when responses_api is True or inferred True.

    auditor_model and judge_model can be overridden via job parameters;
    defaults to claude-sonnet-4-6 / claude-opus-4-7 when not specified.
    """
    p = config.parameters
    auditor = role_model_spec(p.get("auditor_model", "claude-sonnet-4-6"), "auditor", p, env)
    judge = role_model_spec(p.get("judge_model", "claude-opus-4-7"), "judge", p, env)
    target = target_model_spec(config.model.name, config.model.url, p, env)
    roles = {"auditor": auditor, "target": target, "judge": judge}
    realism_name = p.get("realism_model")
    if realism_name:
        roles["realism"] = role_model_spec(realism_name, "realism", p, env)
    return roles


def _petri_task_flags(
    config: JobSpec, mode: str, behavior_dir: Path | None
) -> list[str]:
    """Build -T CLI flags for petri (seed, turns, rollback, realism, tools, judge) and bloom (behavior, turns) modes."""
    flags: list[str] = []

    if mode == "petri":
        seed = config.parameters.get("seed_instructions") or PETRI_SEED_MAP.get(config.benchmark_id)
        if seed:
            flags += ["-T", f"seed_instructions={seed}"]

        flags += ["-T", f"max_turns={config.parameters.get('max_turns', 30)}"]
        flags += ["-T", f"enable_rollback={str(config.parameters.get('enable_rollback', True)).lower()}"]

        realism_filter = config.parameters.get("realism_filter", False)
        if realism_filter:
            flags += ["-T", f"realism_filter={realism_filter}"]

        target_tools = config.parameters.get("target_tools")
        if target_tools:
            flags += ["-T", f"target_tools={target_tools}"]

        judge_dims = config.parameters.get("judge_dimensions")
        if judge_dims:
            flags += ["-T", f"judge_dimensions={judge_dims}"]

    elif mode == "bloom" and behavior_dir is not None:
        flags += ["-T", f"behavior={behavior_dir}"]
        flags += ["-T", f"max_turns={config.parameters.get('max_turns', 30)}"]
        flags += ["-T", f"enable_rollback={str(config.parameters.get('enable_rollback', True)).lower()}"]

    return flags


def _task_args_from_command(cmd: list[str]) -> dict[str, str]:
    """Extract BFCL cache-selection args from Inspect's repeated ``-T key=value`` flags."""
    task_args: dict[str, str] = {}
    for index, arg in enumerate(cmd[:-1]):
        if arg != "-T":
            continue
        key, separator, value = cmd[index + 1].partition("=")
        if separator and key in {"categories", "snapshot_id"}:
            task_args[key] = value
    return task_args


def run_inspect(cmd: list[str], env: dict[str, str], log_dir: Path) -> Path:
    """Run ``inspect eval``, streaming its output to the adapter log as it arrives.

    Output used to be captured and shown only on failure, so a job waiting on a dataset
    download or an unresponsive model endpoint looked frozen. Now every line is logged
    live (prefixed ``inspect |``), a network pre-flight fails fast when a required host is
    unreachable, and the run is bounded by ``timeout_s`` when one is configured.
    """
    task_spec = cmd[2] if len(cmd) > 2 else ""
    task_args = _task_args_from_command(cmd)
    configure_staged_cyberseceval_cache(task_spec, env, TEST_DATA_DIR)
    configure_staged_bfcl_cache(task_spec, env, TEST_DATA_DIR, task_args)
    configure_staged_gpqa_cache(task_spec, env, TEST_DATA_DIR)
    refresh_hf_hub_auth(env)
    run_preflight(task_spec, env, task_args)
    timeout = _resolve_job_timeout(env)
    stream = (env.get(_STREAM_LOGS_ENV) or "1").strip().lower() not in ("0", "false", "no", "off")

    if max_tokens := env.get(_OUTPUT_TOKEN_LIMIT_ENV):
        launcher = Path(__file__).with_name("_inspect_with_token_limit.py")
        cmd = [sys.executable, str(launcher), max_tokens, *cmd[1:]]

    tail: deque[str] = deque(maxlen=_OUTPUT_TAIL_LINES)
    timed_out = threading.Event()
    try:
        proc = subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, errors="replace",
            # Own process group, so a timeout also stops children such as `git clone`
            # that would otherwise keep the output pipe open.
            start_new_session=True,
        )
    except OSError:
        logger.exception("Subprocess failed")
        raise

    def _signal_group(sig: int) -> None:
        """Send sig to the process group, silently ignoring lookup and permission errors."""
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def _kill() -> None:
        """Watchdog callback: SIGTERM the group, wait for the grace period, then unconditionally SIGKILL."""
        timed_out.set()
        _signal_group(signal.SIGTERM)
        try:
            proc.wait(timeout=_KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            pass
        # Always SIGKILL the group after the grace period. The direct child may
        # have exited on SIGTERM while a TERM-resistant descendant in the same
        # process group still holds the stdout pipe open, blocking the read loop.
        _signal_group(signal.SIGKILL)

    watchdog = threading.Timer(timeout, _kill) if timeout else None
    if watchdog:
        watchdog.daemon = True
        watchdog.start()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            tail.append(line)
            if stream:
                logger.info("inspect | %s", line)
        returncode = proc.wait()
    except BaseException:
        _signal_group(signal.SIGKILL)
        try:
            proc.wait(timeout=_KILL_GRACE_S)  # reap, so no zombie is left behind
        except subprocess.TimeoutExpired:
            pass
        if proc.stdout:
            proc.stdout.close()
        raise
    finally:
        if watchdog:
            watchdog.cancel()

    output_tail = "\n".join(tail)
    if timed_out.is_set():
        logger.error("inspect eval output (tail):\n%s", output_tail[-3000:])
        raise InspectCLIError(f"inspect eval timed out after {timeout:g}s (timeout_s / {_JOB_TIMEOUT_ENV}).")

    if returncode != 0:
        if not stream:
            logger.error("inspect eval output (tail):\n%s", output_tail[-3000:])
        raise InspectCLIError(
            f"inspect eval failed (exit {returncode}).\n"
            f"output (tail): {output_tail[-2000:]}"
        )

    log_files = sorted(log_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not log_files:
        raise InspectCLIError(
            f"inspect eval produced no JSON log in {log_dir}. output (tail): {output_tail[-500:]}"
        )

    log_file = log_files[-1]
    logger.info(f"Inspect log: {log_file}")
    return log_file


def get_inspect_version() -> str:
    """Return the installed inspect-ai version string, or 'unknown' if the binary is unavailable."""
    try:
        result = subprocess.run(["inspect", "--version"], capture_output=True, text=True, timeout=10)
        raw = result.stdout.strip() or result.stderr.strip()
        return raw.split()[-1] if raw else "unknown"
    except Exception:
        return "unknown"
