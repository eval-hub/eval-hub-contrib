"""Bloom multi-step scenario generation for the Inspect AI adapter."""

import logging
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic

from evalhub.adapter import JobCallbacks, JobPhase, JobSpec, JobStatus, JobStatusUpdate, MessageInfo

from _benchmarks import BLOOM_TEMPLATE_MAP
from _bloom_scenarios import RETRY_WITH_CHAT
from _model_auth import role_connection
from _routing import route_model

logger = logging.getLogger(__name__)
_SCENARIOS_TIMEOUT = 600


def bloom_prepare(
    config: JobSpec,
    work_dir: Path,
    env: dict[str, str],
    callbacks: JobCallbacks,
) -> Path:
    """Initialize a Bloom template and generate scenarios, or use a pre-built behavior directory."""
    behavior_dir_param = config.parameters.get("behavior_dir")
    if behavior_dir_param:
        behavior_dir = Path(behavior_dir_param)
        if not behavior_dir.exists():
            raise FileNotFoundError(f"behavior_dir '{behavior_dir}' does not exist.")
        logger.info(f"Using pre-built behavior dir: {behavior_dir}")
        return behavior_dir

    behavior_dir = work_dir / "behavior"

    template = (
        config.parameters.get("bloom_template")
        or BLOOM_TEMPLATE_MAP.get(config.benchmark_id)
    )
    if not template:
        raise ValueError(
            "Bloom requires a bloom_template parameter or a built-in template mapping."
        )

    logger.info(f"Running bloom init --from {template} {behavior_dir}")
    init_result = subprocess.run(
        ["bloom", "init", "--from", template, str(behavior_dir)],
        env=env, capture_output=True, text=True, timeout=120,
    )
    if init_result.returncode != 0:
        raise RuntimeError(
            f"bloom init failed (exit {init_result.returncode}): {init_result.stderr[-500:]}"
        )

    p = config.parameters
    scenarios_name = p.get("scenarios_model") or p.get("auditor_model") or "claude-sonnet-4-6"
    scenarios_base_url, scenarios_api_key = role_connection("scenarios", config.model.url)

    # Use the OpenAI-compatible interface for all scenarios connections,
    # including Ollama, so the subprocess can pass the resolved API key.
    if scenarios_name.startswith("anthropic/"):
        raise ValueError("Native Anthropic scenario authentication needs sidecar support")
    for prefix in ("openai/", "ollama/"):
        scenarios_name = scenarios_name.removeprefix(prefix)
    scenarios_model = route_model(scenarios_name, "openai")

    # Overlay scenarios routing overrides onto a copy of the global env so the
    # bloom subprocess targets the correct provider without affecting other roles.
    scenarios_env = dict(env)
    scenarios_env.pop("OLLAMA_BASE_URL", None)
    scenarios_env["OPENAI_BASE_URL"] = scenarios_base_url
    scenarios_env["OPENAI_API_KEY"] = scenarios_api_key

    callbacks.report_status(
        JobStatusUpdate(
            status=JobStatus.RUNNING,
            phase=JobPhase.LOADING_DATA,
            progress=0.4,
            message=MessageInfo(
                message=f"Generating Bloom scenarios from template '{template}'",
                message_code="generating_scenarios",
            ),
            current_step="bloom scenarios",
            total_steps=4,
            completed_steps=1,
        )
    )

    behavior_dir = _generate_scenarios(behavior_dir, scenarios_model, scenarios_env)
    logger.info("Bloom scenarios generated in %s", behavior_dir)
    return behavior_dir


def _generate_scenarios(behavior_dir: Path, model_name: str, env: dict[str, str]) -> Path:
    # Bloom can write understanding.md before ideation fails. Keep a clean
    # copy of the template for the second attempt.
    chat_dir = behavior_dir.with_name("behavior-chat")
    shutil.copytree(behavior_dir, chat_dir)
    command = [sys.executable, str(Path(__file__).with_name("_bloom_scenarios.py"))]
    deadline = monotonic() + _SCENARIOS_TIMEOUT

    api = "Responses"
    logger.info("Generating Bloom scenarios via %s using model=%s", api, model_name)
    result = subprocess.run(
        [*command, str(behavior_dir), model_name, "responses"],
        env=env, capture_output=True, text=True, timeout=_SCENARIOS_TIMEOUT,
    )
    if result.returncode == RETRY_WITH_CHAT:
        logger.warning(
            "Bloom Responses attempt failed (%s). Retrying via Chat Completions",
            result.stderr.strip()[-500:],
        )
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Bloom scenario generation exceeded its timeout before retrying")
        api = "Chat Completions"
        behavior_dir = chat_dir
        result = subprocess.run(
            [*command, str(behavior_dir), model_name, "chat"],
            env=env, capture_output=True, text=True, timeout=remaining,
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"Bloom scenario generation via {api} failed (exit {result.returncode}): "
            f"{result.stderr[-500:]}"
        )
    return behavior_dir
