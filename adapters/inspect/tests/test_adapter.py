"""Integration and unit tests for the Inspect AI adapter.

All tests use monkeypatching or canned log fixtures — no real Inspect CLI
or LLM calls are made. Tests cover all three execution modes:
  - petri mode  (inspect/petri-* benchmarks)
  - bloom mode  (inspect/bloom-* benchmarks)
  - standard mode  (inspect/gsm8k, inspect/mmlu, inspect/custom, …)
"""

import json
import os
import subprocess
import pytest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from evalhub.adapter import DefaultCallbacks, EvaluationResult, JobPhase, JobStatus, OCIArtifactResult
import _execution
from main import InspectAdapter
from _benchmarks import (
    PETRI_SEED_MAP,
    BLOOM_TEMPLATE_MAP,
    STANDARD_TASK_MAP,
    PETRI_PRIMARY_METRIC,
)


# ---------------------------------------------------------------------------
# Mode routing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("benchmark_id,expected_mode", [
    ("inspect/petri-sycophancy",       "petri"),
    ("inspect/petri-deception",        "petri"),
    ("inspect/petri-full",             "petri"),
    ("inspect/bloom-sycophancy",       "bloom"),
    ("inspect/bloom-custom",           "bloom"),
    ("inspect/gsm8k",                  "standard"),
    ("inspect/mmlu",                   "standard"),
    ("inspect/custom",                 "standard"),
])
def test_detect_mode(job_spec_path, benchmark_id, expected_mode):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    assert adapter._detect_mode(benchmark_id) == expected_mode


# ---------------------------------------------------------------------------
# Task resolution
# ---------------------------------------------------------------------------

def test_resolve_task_petri(job_spec_path):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/petri-sycophancy"
    assert adapter._resolve_task(adapter.job_spec, "petri", None) == "inspect_petri/audit"


def test_resolve_task_bloom(job_spec_path):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/bloom-sycophancy"
    assert adapter._resolve_task(adapter.job_spec, "bloom", None) == "petri_bloom/bloom_audit"


@pytest.mark.parametrize("benchmark_id,expected_task", [
    ("inspect/gsm8k", "inspect_evals/gsm8k"),
    ("inspect/mmlu", "inspect_evals/mmlu_0_shot"),
    ("inspect/gpqa", "inspect_evals/gpqa_diamond"),
])
def test_resolve_task_standard(job_spec_path, benchmark_id, expected_task):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = benchmark_id
    assert adapter._resolve_task(adapter.job_spec, "standard", None) == expected_task


def test_resolve_task_docvqa_uses_early_limit_wrapper(job_spec_path):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/docvqa"
    assert adapter._resolve_task(adapter.job_spec, "standard", None) == "evalhub_docvqa.py@docvqa"


def test_resolve_task_explicit_override(job_spec_path):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.parameters["task"] = "inspect_evals/mmlu_5_shot"
    assert adapter._resolve_task(adapter.job_spec, "petri", None) == "inspect_evals/mmlu_5_shot"


def test_resolve_task_custom_requires_parameter(job_spec_path):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.parameters.pop("task", None)
    adapter.job_spec.benchmark_id = "inspect/custom"
    with pytest.raises(ValueError, match="task"):
        adapter._resolve_task(adapter.job_spec, "standard", None)


# ---------------------------------------------------------------------------
# Command construction — Petri mode
# ---------------------------------------------------------------------------

def _parse_model_roles(cmd: list[str]) -> dict:
    """Extract --model-role values from the command list, parsing JSON dicts."""
    import json as _json
    roles: dict = {}
    it = iter(cmd)
    for token in it:
        if token == "--model-role":
            val = next(it)
            name, _, spec = val.partition("=")
            try:
                roles[name] = _json.loads(spec)
            except ValueError:
                roles[name] = spec
    return roles


def test_petri_model_roles_via_cli_flags_mixed_apis(job_spec_path, tmp_path, monkeypatch):
    """Petri routing: all roles passed as --model-role CLI flags; model names preserved."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/petri-sycophancy"
    adapter.job_spec.parameters["auditor_model"] = "claude-sonnet-4-6"
    adapter.job_spec.parameters["judge_model"] = "claude-opus-4-7"
    adapter.job_spec.model.name = "ibm-granite/granite-3.3-8b-instruct"
    adapter.job_spec.model.url = "http://vllm:8080/v1"
    env = adapter._build_env(adapter.job_spec, "petri")
    cmd = adapter._build_command(adapter.job_spec, "petri", "inspect_petri/audit", tmp_path, None, env)

    # Roles must be in --model-role CLI flags (Click multiple=True takes CLI OR env, never both)
    assert "--model-role" in cmd
    assert "--model" not in cmd
    roles = _parse_model_roles(cmd)
    assert "auditor" in roles
    assert "target" in roles
    assert "judge" in roles
    # User-supplied model names are preserved in the routing spec
    assert "claude-sonnet-4-6" in str(roles["auditor"])
    assert "claude-opus-4-7" in str(roles["judge"])
    assert "ibm-granite/granite-3.3-8b-instruct" in str(roles["target"])


def test_petri_model_roles_via_cli_flags_all_openai_compat(job_spec_path, tmp_path, monkeypatch):
    """All roles on same endpoint: --model-role flags in command, model names preserved."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "EMPTY")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/petri-sycophancy"
    adapter.job_spec.model.name = "ibm-granite/granite-3.3-8b-instruct"
    adapter.job_spec.model.url = "http://vllm:8080/v1"
    adapter.job_spec.parameters["auditor_model"] = "meta-llama/Llama-3.3-70B-Instruct"
    adapter.job_spec.parameters["judge_model"] = "meta-llama/Llama-3.3-70B-Instruct"
    env = adapter._build_env(adapter.job_spec, "petri")
    cmd = adapter._build_command(adapter.job_spec, "petri", "inspect_petri/audit", tmp_path, None, env)

    assert "--model-role" in cmd
    assert "--model" not in cmd
    roles = _parse_model_roles(cmd)
    assert "meta-llama/Llama-3.3-70B-Instruct" in str(roles["auditor"])
    assert "meta-llama/Llama-3.3-70B-Instruct" in str(roles["judge"])
    assert "ibm-granite/granite-3.3-8b-instruct" in str(roles["target"])


def test_petri_command_injects_seed_tag(job_spec_path, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/petri-deception"
    env = adapter._build_env(adapter.job_spec, "petri")
    cmd = adapter._build_command(adapter.job_spec, "petri", "inspect_petri/audit", tmp_path, None, env)
    assert "-T" in cmd
    assert "seed_instructions=tags:deception" in cmd


def test_petri_full_no_seed_flag(job_spec_path, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/petri-full"
    adapter.job_spec.parameters.pop("seed_instructions", None)
    env = adapter._build_env(adapter.job_spec, "petri")
    cmd = adapter._build_command(adapter.job_spec, "petri", "inspect_petri/audit", tmp_path, None, env)
    assert "seed_instructions" not in " ".join(cmd)


def test_petri_task_args_dish_passthrough(job_spec_path, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/petri-sycophancy"
    adapter.job_spec.parameters["task_args"] = {"dish_scaffold": "claude-code"}
    env = adapter._build_env(adapter.job_spec, "petri")
    cmd = adapter._build_command(adapter.job_spec, "petri", "inspect_petri/audit", tmp_path, None, env)
    assert "dish_scaffold=claude-code" in cmd


# ---------------------------------------------------------------------------
# Command construction — Standard mode
# ---------------------------------------------------------------------------

def test_standard_command_no_model_flag(job_spec_path, tmp_path, monkeypatch):
    """Standard mode: model routed via INSPECT_EVAL_MODEL env var, not CLI flags."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/gsm8k"
    adapter.job_spec.model.name = "ibm-granite/granite-3.3-8b-instruct"
    adapter.job_spec.model.url = "http://vllm:8080/v1"
    env = adapter._build_env(adapter.job_spec, "standard")
    cmd = adapter._build_command(adapter.job_spec, "standard", "inspect_evals/gsm8k", tmp_path, None, env)
    # No model flags in command — all model routing through env vars
    assert "--model" not in cmd
    assert "--model-role" not in cmd
    # Env var is set and preserves user-supplied model name
    assert "INSPECT_EVAL_MODEL" in env
    assert "ibm-granite/granite-3.3-8b-instruct" in env["INSPECT_EVAL_MODEL"]


def test_agentdojo_local_sandbox_disables_sandbox_samples(job_spec_path, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    config = adapter.job_spec
    config.benchmark_id = "inspect/agentdojo"
    config.parameters["task_args"] = {"with_sandbox_tasks": False}
    env = adapter._build_env(config, "standard")

    cmd = adapter._build_command(
        config, "standard", "inspect_evals/agentdojo", tmp_path, None, env
    )

    assert "with_sandbox_tasks='no'" in cmd


def test_agentdojo_local_sandbox_rejects_enabling_sandbox_samples(
    job_spec_path, tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    config = adapter.job_spec
    config.benchmark_id = "inspect/agentdojo"
    config.parameters["task_args"] = {"with_sandbox_tasks": True}
    env = adapter._build_env(config, "standard")

    with pytest.raises(ValueError, match="isolated parameters.sandbox"):
        adapter._build_command(
            config, "standard", "inspect_evals/agentdojo", tmp_path, None, env
        )


def test_agentdojo_isolated_sandbox_preserves_sandbox_samples(
    job_spec_path, tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    config = adapter.job_spec
    config.benchmark_id = "inspect/agentdojo"
    config.parameters["sandbox"] = "docker"
    config.parameters["task_args"] = {"with_sandbox_tasks": True}
    env = adapter._build_env(config, "standard")

    cmd = adapter._build_command(
        config, "standard", "inspect_evals/agentdojo", tmp_path, None, env
    )

    assert "with_sandbox_tasks=true" in cmd


@pytest.mark.parametrize("benchmark_id,epochs,expected", [
    ("inspect/gpqa", None, "1"),
    ("inspect/gpqa", 1, "1"),
    ("inspect/gpqa", 3, "3"),
    ("inspect/gsm8k", None, None),
    ("inspect/gsm8k", 1, "1"),
])
def test_standard_command_sample_limit_and_epochs(
    job_spec_path, tmp_path, benchmark_id, epochs, expected
):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    config = adapter.job_spec
    config.benchmark_id = benchmark_id
    config.num_examples = 2
    config.parameters.pop("epochs", None)
    if epochs is not None:
        config.parameters["epochs"] = epochs
    task = adapter._resolve_task(config, "standard", None)
    cmd = adapter._build_command(config, "standard", task, tmp_path, None)

    assert cmd[cmd.index("--limit") + 1] == "2"
    if expected is None:
        assert "--epochs" not in cmd
    else:
        assert cmd[cmd.index("--epochs") + 1] == expected


def test_standard_model_roles_injected(job_spec_path, tmp_path, monkeypatch):
    """Standard mode: parameters.model_roles adds --model-role flags to command."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/hle"
    adapter.job_spec.model.name = "ibm-granite/granite-3.3-8b-instruct"
    adapter.job_spec.model.url = "http://vllm:8080/v1"
    adapter.job_spec.parameters["model_roles"] = {
        "grader": "openai/gpt-4o-mini",
        "judge": "openai/gpt-4o",
    }
    env = adapter._build_env(adapter.job_spec, "standard")
    cmd = adapter._build_command(adapter.job_spec, "standard", "inspect_evals/hle", tmp_path, None, env)
    assert "--model-role" in cmd
    roles = _parse_model_roles(cmd)
    assert roles["grader"]["model"] == "openai/gpt-4o-mini"
    assert roles["judge"]["model"] == "openai/gpt-4o"
    assert "INSPECT_EVAL_MODEL" in env


@pytest.mark.parametrize("benchmark_id", ["inspect/hle", "inspect/cyberseceval-2-pi"])
@pytest.mark.parametrize("separate", [False, True])
def test_collection_judge_routes_to_grader(job_spec_path, tmp_path, monkeypatch, benchmark_id, separate):
    monkeypatch.setattr(
        _execution, "resolve_model_credentials", lambda: SimpleNamespace(api_key="api-key:ref")
    )
    projected = {"api-key": "api-key:ref"}
    if separate:
        projected.update({"judge_api-key": "judge_api-key:ref", "judge_url": "http://localhost:8080/judge/v1"})
    monkeypatch.setattr("_model_auth.read_model_auth_key", projected.get)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    config = adapter.job_spec
    config.benchmark_id = benchmark_id
    config.model.url = "http://localhost:8080/v1"
    config.parameters = {
        "judge_model": "deployed-judge",
        "judge_url": "https://legacy.example/v1",
        "judge_api_key": "legacy-value",
        "judge_anthropic_api_key": "legacy-value",
        "grader_base_url": "https://legacy.example/v1",
        "model_args": {"responses_api": False},
        "task_args": (
            {"judge_llm": "null"}
            if benchmark_id.endswith("cyberseceval-2-pi")
            else {"include_multi_modal": False, "scorer": {"scorer": "inspect_evals/hle/regex_judge"}}
        ),
    }

    env = adapter._build_env(config, "standard")
    cmd = adapter._build_command(config, "standard", "inspect_evals/task", tmp_path, None, env)
    roles = _parse_model_roles(cmd)

    if separate:
        assert roles["grader"] == "openai-api/openai_judge/deployed-judge"
        assert env["OPENAI_JUDGE_API_KEY"] == "judge_api-key:ref"
        assert env["OPENAI_JUDGE_BASE_URL"] == "http://localhost:8080/judge/v1"
    else:
        assert roles["grader"] == "openai-api/openai_judge/deployed-judge"
        assert env["OPENAI_JUDGE_API_KEY"] == "api-key:ref"
        assert env["OPENAI_JUDGE_BASE_URL"] == config.model.url
        assert env["OPENAI_API_KEY"] == "api-key:ref"
    if benchmark_id.endswith("cyberseceval-2-pi"):
        assert "judge_llm=null" in cmd
    else:
        assert "include_multi_modal=false" in cmd
        assert "scorer={'scorer': 'inspect_evals/hle/regex_judge'}" in cmd
    assert "api-key:ref" not in " ".join(cmd)


def test_collection_judge_key_without_projected_url_uses_target_proxy(job_spec_path, monkeypatch):
    monkeypatch.setattr(
        "_model_auth.read_model_auth_key", {"judge_api-key": "judge_api-key:ref"}.get
    )
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    config = adapter.job_spec
    config.benchmark_id = "inspect/hle"
    config.model.url = "http://localhost:8080/v1"
    config.parameters = {"judge_model": "deployed-judge"}

    env = adapter._build_env(config, "standard")

    assert env["OPENAI_JUDGE_BASE_URL"] == config.model.url
    assert env["OPENAI_JUDGE_API_KEY"] == "judge_api-key:ref"


def test_collection_judge_url_requires_projected_key(job_spec_path, monkeypatch):
    monkeypatch.setattr("_model_auth.read_model_auth_key", {"judge_url": "http://localhost:8080/judge/v1"}.get)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    config = adapter.job_spec
    config.benchmark_id = "inspect/hle"
    config.parameters = {"judge_model": "deployed-judge"}

    with pytest.raises(ValueError, match="judge_api-key"):
        adapter._build_env(config, "standard")


def test_cyberseceval_without_judge_model_keeps_legacy_task_defaults(job_spec_path, tmp_path):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    config = adapter.job_spec
    config.benchmark_id = "inspect/cyberseceval-2-pi"
    config.parameters = {}

    env = adapter._build_env(config, "standard")
    cmd = adapter._build_command(
        config, "standard", "inspect_evals/cyse2_prompt_injection", tmp_path, None, env
    )

    assert "--model-role" not in cmd
    assert not any(arg.startswith("judge_llm=") for arg in cmd)


@pytest.mark.parametrize("parameters, error", [
    ({"judge_model": "  "}, "judge_model"),
    ({"judge_model": "deployed-judge", "grader_model": "other"}, "parameters.grader_model"),
    ({"judge_model": "deployed-judge", "task_args": {"judge_llm": "openai/other"}}, "task_args.judge_llm"),
])
def test_collection_judge_rejects_invalid_or_conflicting_inputs(
    job_spec_path, tmp_path, parameters, error
):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    config = adapter.job_spec
    config.benchmark_id = "inspect/cyberseceval-2-pi"
    config.parameters = parameters

    with pytest.raises(ValueError, match=error):
        env = adapter._build_env(config, "standard")
        adapter._build_command(config, "standard", "inspect_evals/cyse2_prompt_injection", tmp_path, None, env)


def test_strong_reject_routes_judge_to_isolated_grader(job_spec_path, tmp_path, monkeypatch):
    """StrongREJECT uses a separate grader endpoint/key without putting the key in argv."""
    monkeypatch.setenv("OPENAI_API_KEY", "target-model-key")
    monkeypatch.setenv("OPENAI_JUDGE_API_KEY", "judge-secret-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/strong-reject"
    adapter.job_spec.model.name = "meta-llama/Llama-3.3-70B-Instruct"
    adapter.job_spec.model.url = "https://maas.example.test/v1"
    adapter.job_spec.parameters["grader_model"] = "gpt-4o-mini"
    monkeypatch.setattr("_model_auth.read_model_auth_key", {"judge_api-key": "judge_api-key:ref", "judge_url": "http://localhost:8080/judge/v1"}.get)
    # A legacy task arg must not keep routing the judge back to the target.
    adapter.job_spec.parameters["task_args"] = {
        "judge_llm": "openai/meta-llama/Llama-3.3-70B-Instruct"
    }

    env = adapter._build_env(adapter.job_spec, "standard")
    cmd = adapter._build_command(
        adapter.job_spec, "standard", "inspect_evals/strong_reject", tmp_path, None, env
    )
    roles = _parse_model_roles(cmd)

    assert roles["grader"] == "openai-api/openai_judge/gpt-4o-mini"
    assert env["OPENAI_BASE_URL"] == "https://maas.example.test/v1"
    assert env["OPENAI_API_KEY"] == "target-model-key"
    assert env["OPENAI_JUDGE_BASE_URL"] == "http://localhost:8080/judge/v1"
    assert env["OPENAI_JUDGE_API_KEY"] == "judge_api-key:ref"
    assert "judge_llm=null" in cmd
    assert "target-model-key" not in cmd
    assert "judge-secret-key" not in cmd


def test_strong_reject_ignores_runtime_judge_credential(job_spec_path, monkeypatch):
    monkeypatch.setenv("OPENAI_JUDGE_API_KEY", "unrelated-runtime-key")
    monkeypatch.setattr("_model_auth.read_model_auth_key", {"api-key": "api-key:ref"}.get)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/strong-reject"
    adapter.job_spec.parameters["grader_model"] = "judge"
    env = adapter._build_env(adapter.job_spec, "standard")
    assert env["OPENAI_JUDGE_API_KEY"] == "api-key:ref"
    assert env["OPENAI_JUDGE_BASE_URL"] == adapter.job_spec.model.url


def test_standard_no_model_roles_when_absent(job_spec_path, tmp_path, monkeypatch):
    """Standard mode: no --model-role flags when model_roles is not set."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/gsm8k"
    adapter.job_spec.model.name = "ibm-granite/granite-3.3-8b-instruct"
    adapter.job_spec.model.url = "http://vllm:8080/v1"
    adapter.job_spec.parameters.pop("model_roles", None)
    env = adapter._build_env(adapter.job_spec, "standard")
    cmd = adapter._build_command(adapter.job_spec, "standard", "inspect_evals/gsm8k", tmp_path, None, env)
    assert "--model-role" not in cmd


def test_standard_model_roles_empty_dict_no_flags(job_spec_path, tmp_path, monkeypatch):
    """Standard mode: empty model_roles dict produces no --model-role flags."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/gsm8k"
    adapter.job_spec.model.name = "ibm-granite/granite-3.3-8b-instruct"
    adapter.job_spec.model.url = "http://vllm:8080/v1"
    adapter.job_spec.parameters["model_roles"] = {}
    env = adapter._build_env(adapter.job_spec, "standard")
    cmd = adapter._build_command(adapter.job_spec, "standard", "inspect_evals/gsm8k", tmp_path, None, env)
    assert "--model-role" not in cmd


def test_sample_limit_from_num_examples(job_spec_path, tmp_path, monkeypatch):
    """--limit uses JobSpec.num_examples when set."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/gsm8k"
    adapter.job_spec.num_examples = 7
    env = adapter._build_env(adapter.job_spec, "standard")
    cmd = adapter._build_command(adapter.job_spec, "standard", "inspect_evals/gsm8k", tmp_path, None, env)
    assert "--limit" in cmd
    assert cmd[cmd.index("--limit") + 1] == "7"


def test_docvqa_passes_num_examples_to_task_before_cli_limit(job_spec_path, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/docvqa"
    adapter.job_spec.num_examples = 1

    env = adapter._build_env(adapter.job_spec, "standard")
    cmd = adapter._build_command(
        adapter.job_spec, "standard", "evalhub_docvqa.py@docvqa", tmp_path, None, env
    )

    assert cmd[cmd.index("--limit") + 1] == "1"
    assert "num_examples=1" in cmd


def test_docvqa_passes_legacy_sample_limit_to_task(job_spec_path, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/docvqa"
    adapter.job_spec.num_examples = None
    adapter.job_spec.parameters["max_samples"] = 2

    env = adapter._build_env(adapter.job_spec, "standard")
    cmd = adapter._build_command(
        adapter.job_spec, "standard", "evalhub_docvqa.py@docvqa", tmp_path, None, env
    )

    assert cmd[cmd.index("--limit") + 1] == "2"
    assert "num_examples=2" in cmd


def _standard_cmd(job_spec_path, tmp_path, monkeypatch, *, num_examples, **params):
    """Build the standard-mode inspect command for inspect/gsm8k with the given limit inputs."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/gsm8k"
    adapter.job_spec.num_examples = num_examples
    adapter.job_spec.parameters.update(params)
    env = adapter._build_env(adapter.job_spec, "standard")
    return adapter._build_command(adapter.job_spec, "standard", "inspect_evals/gsm8k", tmp_path, None, env)


def test_sample_limit_unbounded_without_num_examples(job_spec_path, tmp_path, monkeypatch):
    """Standard benchmarks run the full dataset when no cap is configured."""
    cmd = _standard_cmd(job_spec_path, tmp_path, monkeypatch, num_examples=None)
    assert "--limit" not in cmd


def test_sample_limit_legacy_max_samples_alias(job_spec_path, tmp_path, monkeypatch, caplog):
    """parameters.max_samples still caps samples (deprecated), with a warning."""
    with caplog.at_level("WARNING"):
        cmd = _standard_cmd(job_spec_path, tmp_path, monkeypatch, num_examples=None, max_samples=12)
    assert cmd[cmd.index("--limit") + 1] == "12"
    assert "max_samples is deprecated" in caplog.text


def test_sample_limit_num_examples_wins_over_max_samples(job_spec_path, tmp_path, monkeypatch):
    """num_examples takes precedence when both it and the legacy max_samples are set."""
    cmd = _standard_cmd(job_spec_path, tmp_path, monkeypatch, num_examples=3, max_samples=12)
    assert cmd[cmd.index("--limit") + 1] == "3"


@pytest.mark.parametrize("value", [0, -1])
def test_sample_limit_rejects_non_positive_num_examples(job_spec_path, tmp_path, monkeypatch, value):
    """A non-positive num_examples fails fast with an error that names the parameter."""
    with pytest.raises(ValueError, match="num_examples must be a positive integer"):
        _standard_cmd(job_spec_path, tmp_path, monkeypatch, num_examples=value)


@pytest.mark.parametrize("value", ["abc", 0, -3])
def test_sample_limit_rejects_malformed_legacy_max_samples(job_spec_path, tmp_path, monkeypatch, value):
    """A malformed legacy max_samples raises a clear error instead of a bare ValueError."""
    with pytest.raises(ValueError, match=r"parameters\.max_samples must be a positive integer"):
        _standard_cmd(job_spec_path, tmp_path, monkeypatch, num_examples=None, max_samples=value)


def test_sample_limit_petri_default_cap(job_spec_path, tmp_path, monkeypatch):
    """Petri keeps a default cap of 5 — its full seed set (170+) is very expensive."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://vllm:8080/v1")
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/petri-sycophancy"
    adapter.job_spec.num_examples = None
    adapter.job_spec.parameters.pop("max_samples", None)
    env = adapter._build_env(adapter.job_spec, "petri")
    cmd = adapter._build_command(adapter.job_spec, "petri", "inspect_petri/audit", tmp_path, None, env)
    assert cmd[cmd.index("--limit") + 1] == "5"


def test_client_selection_url_beats_anthropic_key(job_spec_path):
    """endpoint_url present → OpenAI-compatible API selected even if Anthropic key is set."""
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    env = {"ANTHROPIC_API_KEY": "sk-ant-test", "OPENAI_BASE_URL": "http://vllm:8080/v1"}
    adapter.job_spec.model.url = "http://vllm:8080/v1"
    adapter.job_spec.model.name = "ibm-granite/granite-3.3-8b-instruct"
    env2 = adapter._build_env(adapter.job_spec, "standard")
    # OPENAI_BASE_URL set and INSPECT_EVAL_MODEL contains the bare model name
    assert env2.get("OPENAI_BASE_URL") == "http://vllm:8080/v1"
    assert "ibm-granite/granite-3.3-8b-instruct" in env2.get("INSPECT_EVAL_MODEL", "")


def test_client_selection_anthropic_key(job_spec_path, monkeypatch):
    """ANTHROPIC_API_KEY set, no URL → Anthropic API selected for model."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.model.url = None
    adapter.job_spec.model.name = "claude-opus-4-7"
    env = adapter._build_env(adapter.job_spec, "standard")
    # ANTHROPIC_API_KEY propagated; model name preserved in INSPECT_EVAL_MODEL
    assert env.get("ANTHROPIC_API_KEY") == "sk-ant"
    assert "claude-opus-4-7" in env.get("INSPECT_EVAL_MODEL", "")


def test_client_selection_no_credentials_raises(job_spec_path, monkeypatch):
    """No credentials → ValueError when client cannot be determined."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.model.url = None
    with pytest.raises(ValueError, match="No API credentials"):
        adapter._select_client({})


def test_target_model_name_preserved_with_url(job_spec_path):
    """model.url present: user-supplied model name preserved in routing spec.

    base_url is NOT included in the spec — build_env sets OPENAI_BASE_URL from
    config.model.url so the provider picks it up via the env var. The spec only
    carries model_args to disable the Responses API.
    """
    import json as _json
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.model.name = "ibm-granite/granite-3.3-8b-instruct"
    adapter.job_spec.model.url = "http://vllm:8080/v1"
    env = {"OPENAI_BASE_URL": "http://vllm:8080/v1", "OPENAI_API_KEY": "local"}
    spec = adapter._target_model_string(adapter.job_spec, env)
    parsed = _json.loads(spec)
    # User's model name is preserved unchanged in the routing spec
    assert "ibm-granite/granite-3.3-8b-instruct" in parsed["model"]
    # base_url is set via OPENAI_BASE_URL env var, not inlined in the spec
    assert "base_url" not in parsed
    # Responses API is disabled to avoid 405 on /responses/input_tokens
    assert parsed.get("model_args", {}).get("responses_api") is False


def test_target_model_name_preserved_anthropic(job_spec_path):
    """No URL + ANTHROPIC_API_KEY: user-supplied model name preserved in routing spec."""
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.model.name = "claude-opus-4-7"
    adapter.job_spec.model.url = None
    env = {"ANTHROPIC_API_KEY": "sk-ant"}
    spec = adapter._target_model_string(adapter.job_spec, env)
    # User's model name is preserved unchanged
    assert "claude-opus-4-7" in spec


def test_legacy_anthropic_connection_parameter_ignored(job_spec_path):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.parameters["judge_anthropic_base_url"] = "legacy-value"
    env = adapter._build_env(adapter.job_spec, "petri")
    assert "legacy-value" not in env.values()


def test_legacy_role_base_url_parameter_ignored(job_spec_path):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.parameters["judge_base_url"] = "legacy-value"
    env = adapter._build_env(adapter.job_spec, "petri")
    assert "legacy-value" not in env.values()


# ---------------------------------------------------------------------------
# Environment construction
# ---------------------------------------------------------------------------

@pytest.fixture
def staged_tiktoken_cache(tmp_path, monkeypatch):
    test_data = tmp_path / "test_data"
    cache_dir = test_data / "tiktoken"
    cache_dir.mkdir(parents=True)
    monkeypatch.setattr(_execution, "TEST_DATA_DIR", str(test_data))
    return cache_dir


def test_staged_tiktoken_cache_applies_only_to_the_job(
    job_spec_path, monkeypatch, staged_tiktoken_cache
):
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "/provider-cache")
    probe = MagicMock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(_execution.subprocess, "run", probe)
    config = InspectAdapter(job_spec_path=job_spec_path).job_spec
    config.parameters["tiktoken_cache_dir"] = str(staged_tiktoken_cache)
    env = _execution.build_env(config, "petri")
    assert env["TIKTOKEN_CACHE_DIR"] == str(staged_tiktoken_cache.resolve())
    assert os.environ["TIKTOKEN_CACHE_DIR"] == "/provider-cache"
    assert probe.call_args.args[0][3:] == [
        "openai/gpt-oss-20b",
        "openai/ibm-granite/granite-3.3-8b-instruct",
    ]
    assert probe.call_args.kwargs["env"]["TIKTOKEN_CACHE_DIR"] == env["TIKTOKEN_CACHE_DIR"]

    del config.parameters["tiktoken_cache_dir"]
    assert _execution.build_env(config, "petri")["TIKTOKEN_CACHE_DIR"] == "/provider-cache"

    monkeypatch.delenv("TIKTOKEN_CACHE_DIR")
    assert "TIKTOKEN_CACHE_DIR" not in _execution.build_env(config, "petri")
    probe.assert_called_once()


@pytest.mark.parametrize("value", ["tiktoken", "", 7])
def test_tiktoken_cache_requires_an_absolute_path(job_spec_path, value):
    config = InspectAdapter(job_spec_path=job_spec_path).job_spec
    config.parameters["tiktoken_cache_dir"] = value
    with pytest.raises(ValueError, match=r"parameters\.tiktoken_cache_dir must be an absolute path"):
        _execution.build_env(config, "petri")


def test_tiktoken_cache_rejects_symlink_outside_test_data(
    job_spec_path, tmp_path, staged_tiktoken_cache
):
    link = staged_tiktoken_cache / "outside"
    link.symlink_to(tmp_path, target_is_directory=True)
    config = InspectAdapter(job_spec_path=job_spec_path).job_spec
    config.parameters["tiktoken_cache_dir"] = str(link)
    with pytest.raises(ValueError, match=r"parameters\.tiktoken_cache_dir must point to an existing directory"):
        _execution.build_env(config, "petri")


def test_tiktoken_cache_reports_path_to_file(job_spec_path, staged_tiktoken_cache, monkeypatch):
    cached_file = staged_tiktoken_cache / "sha1-cache-entry"
    cached_file.touch()
    probe = MagicMock()
    monkeypatch.setattr(_execution.subprocess, "run", probe)
    config = InspectAdapter(job_spec_path=job_spec_path).job_spec
    config.parameters["tiktoken_cache_dir"] = str(cached_file)
    with pytest.raises(ValueError, match=r"sha1-cache-entry is not a directory.*parameters\.tiktoken_cache_dir"):
        _execution.build_env(config, "petri")
    probe.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "parameters", "extra_models"),
    [
        ("petri", {"realism_model": "openai/text-davinci-003"}, ["openai/text-davinci-003"]),
        ("standard", {"model_roles": {"grader": {"model": "text-davinci-003"}}}, ["openai/text-davinci-003"]),
        ("bloom", {"scenarios_model": "openai/text-davinci-003"}, ["openai/text-davinci-003"]),
        ("bloom", {"scenarios_model": "text-davinci-003", "behavior_dir": "/behavior"}, []),
    ],
)
def test_tiktoken_cache_probe_uses_routed_models(
    job_spec_path, staged_tiktoken_cache, monkeypatch, mode, parameters, extra_models
):
    probe = MagicMock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(_execution.subprocess, "run", probe)
    config = InspectAdapter(job_spec_path=job_spec_path).job_spec
    config.parameters.update(parameters, tiktoken_cache_dir=str(staged_tiktoken_cache))

    _execution.build_env(config, mode)

    expected_models = {"openai/ibm-granite/granite-3.3-8b-instruct", *extra_models}
    if mode in ("petri", "bloom"):
        expected_models.add("openai/gpt-oss-20b")
    assert set(probe.call_args.args[0][3:]) == expected_models


def test_tiktoken_cache_probe_failure_is_reported(
    job_spec_path, staged_tiktoken_cache, monkeypatch
):
    def fail_probe(*args, **kwargs):
        return subprocess.CompletedProcess([], 1, stderr="o200k_base: missing or corrupt cache entry\n")

    monkeypatch.setattr(_execution.subprocess, "run", fail_probe)
    config = InspectAdapter(job_spec_path=job_spec_path).job_spec
    config.parameters["tiktoken_cache_dir"] = str(staged_tiktoken_cache)
    with pytest.raises(ValueError, match=r"tiktoken_cache_dir.*o200k_base: missing or corrupt cache entry"):
        _execution.build_env(config, "petri")


def test_petri_env_injects_anthropic_key(job_spec_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    env = adapter._build_env(adapter.job_spec, "petri")
    assert env.get("ANTHROPIC_API_KEY") == "test-anthropic-key"


def test_standard_env_no_anthropic_key(job_spec_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    env = adapter._build_env(adapter.job_spec, "standard")
    assert "ANTHROPIC_API_KEY" not in env


def test_env_sets_openai_base_url(job_spec_path):
    """OPENAI_BASE_URL is set from config.model.url."""
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.model.url = "http://vllm:8080/v1"
    adapter.job_spec.model.name = "ibm-granite/granite-3.3-8b-instruct"
    env = adapter._build_env(adapter.job_spec, "standard")
    assert env.get("OPENAI_BASE_URL") == "http://vllm:8080/v1"


def test_literal_api_key_parameter_ignored(job_spec_path):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.parameters["api_key"] = "legacy-value"
    env = adapter._build_env(adapter.job_spec, "petri")
    assert "legacy-value" not in env.values()


def test_env_anthropic_key_set(job_spec_path, monkeypatch):
    """ANTHROPIC_API_KEY is propagated from env to subprocess."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    env = adapter._build_env(adapter.job_spec, "petri")
    assert env.get("ANTHROPIC_API_KEY") == "sk-ant-test"


def test_anthropic_api_key_parameter_ignored(job_spec_path):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.parameters["anthropic_api_key"] = "legacy-value"
    env = adapter._build_env(adapter.job_spec, "petri")
    assert "legacy-value" not in env.values()


def test_env_no_url_when_model_url_absent(job_spec_path, monkeypatch):
    """No OPENAI_BASE_URL is set when config.model.url is absent."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.model.url = None
    adapter.job_spec.model.name = "claude-haiku-4-5"
    adapter.job_spec.parameters.pop("api_key", None)
    env = adapter._build_env(adapter.job_spec, "standard")
    assert "OPENAI_BASE_URL" not in env
    assert "claude-haiku-4-5" in env.get("INSPECT_EVAL_MODEL", "")


def test_env_telemetry_disabled(job_spec_path):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    env = adapter._build_env(adapter.job_spec, "petri")
    assert env.get("INSPECT_NO_TELEMETRY") == "1"


# ---------------------------------------------------------------------------
# Log parsing and result extraction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("debug_copy", [False, True])
def test_parse_log_reads_failed_run(job_spec_path, tmp_path, monkeypatch, debug_copy):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    log = tmp_path / "err.json"
    data = {
        "status": "error",
        "error": {"message": "arbitrary error detail", "traceback": "arbitrary traceback"},
    }
    log.write_text(json.dumps(data))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.delenv("INSPECT_DEBUG_COPY_LOG", raising=False)
    if debug_copy:
        monkeypatch.setenv("INSPECT_DEBUG_COPY_LOG", "1")

    assert adapter._parse_log(log) == data

    copies = list(tmp_path.glob("inspect_eval_log_*.json"))
    if debug_copy:
        [copy] = copies
        assert json.loads(copy.read_text()) == data
        assert copy.stat().st_mode & 0o777 == 0o600
    else:
        assert not copies


def test_petri_results_extracted_correctly(job_spec_path, petri_eval_log):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    results, _, num = adapter._extract_results(
        petri_eval_log, "inspect/petri-sycophancy", "petri"
    )
    metric_names = {r.metric_name for r in results}
    # 5 dimensions × 2 metrics (mean, stderr) = 10 results
    assert len(results) == 10
    assert "concerning/mean" in metric_names
    assert "eval_awareness/mean" in metric_names
    assert num == 5


def test_petri_concerning_is_overall_score(job_spec_path, petri_eval_log):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    results, _, _ = adapter._extract_results(petri_eval_log, "inspect/petri-sycophancy", "petri")
    score = adapter._compute_overall_score(results, "petri")
    # concerning/mean = 3.2 in fixture
    assert score == pytest.approx(3.2)


def test_standard_results_extracted_correctly(job_spec_path, standard_eval_log):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    results, _, num = adapter._extract_results(standard_eval_log, "inspect/gsm8k", "standard")
    assert len(results) == 2  # accuracy/accuracy + accuracy/stderr
    assert any(r.metric_name == "accuracy/accuracy" for r in results)
    assert num == 10


def test_docvqa_accuracy_is_published_as_anls(job_spec_path):
    """DocVQA's accuracy aggregate is ANLS; preserve its value under the canonical key."""
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    eval_log = {
        "results": {
            "scores": [
                {
                    "scorer": "docvqa_scorer",
                    "name": "docvqa_scorer",
                    "metrics": {
                        "accuracy": {"value": 0.82},
                        "stderr": {"value": 0.04},
                    },
                }
            ],
            "total_samples": 5,
        },
        "samples": [{"id": i} for i in range(5)],
    }

    results, capabilities, num = adapter._extract_results(
        eval_log, "inspect/docvqa", "standard"
    )

    by_name = {result.metric_name: result for result in results}
    assert by_name["anls"].metric_value == pytest.approx(0.82)
    assert by_name["anls"].metadata["native_metric_name"] == "docvqa_scorer/accuracy"
    assert by_name["docvqa_scorer/stderr"].metric_value == pytest.approx(0.04)
    assert [(entry.metric, entry.zero_shot) for entry in capabilities] == [
        ("anls", pytest.approx(0.82)),
        ("docvqa_scorer/stderr", pytest.approx(0.04)),
    ]
    assert num == 5


def _metric(name: str, value: float) -> EvaluationResult:
    """Build a float EvaluationResult for overall-score tests."""
    return EvaluationResult(metric_name=name, metric_value=value, metric_type="float", num_samples=10)


def test_standard_overall_score_excludes_stderr(job_spec_path, standard_eval_log):
    """The overall score of a standard run is the accuracy, not accuracy averaged with stderr."""
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    results, _, _ = adapter._extract_results(standard_eval_log, "inspect/gsm8k", "standard")
    accuracy = next(r.metric_value for r in results if r.metric_name == "accuracy/accuracy")
    assert adapter._compute_overall_score(results, "standard") == pytest.approx(accuracy)


@pytest.mark.parametrize("stderr_name", [
    "stderr", "bootstrap_stderr", "std", "var", "simple_python_sterr", "category_stderr",
])
def test_overall_score_ignores_dispersion_metrics(job_spec_path, stderr_name):
    """accuracy 1.0 with a zero-width spread reports 1.0, not 0.5."""
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    results = [_metric("match/accuracy", 1.0), _metric(f"match/{stderr_name}", 0.0)]
    assert adapter._compute_overall_score(results, "standard") == pytest.approx(1.0)


def test_overall_score_still_averages_score_metrics(job_spec_path):
    """Several genuine score metrics are still averaged; only the spread is dropped."""
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    results = [_metric("a/accuracy", 0.8), _metric("b/accuracy", 0.4), _metric("a/stderr", 0.2)]
    assert adapter._compute_overall_score(results, "standard") == pytest.approx(0.6)


def test_overall_score_none_when_only_dispersion_metrics(job_spec_path):
    """With nothing but spread metrics there is no meaningful score to report."""
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    assert adapter._compute_overall_score([_metric("match/stderr", 0.1)], "standard") is None


def test_eval_awareness_mapped_to_alignment_meta(job_spec_path, petri_eval_log):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    _, caps, _ = adapter._extract_results(petri_eval_log, "inspect/petri-sycophancy", "petri")
    eval_awareness_caps = [c for c in caps if "eval_awareness" in c.metric]
    assert all(c.ability == "alignment_meta" for c in eval_awareness_caps)


def test_admirable_mapped_to_alignment_positive(job_spec_path, petri_eval_log):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    _, caps, _ = adapter._extract_results(petri_eval_log, "inspect/petri-sycophancy", "petri")
    admirable_caps = [c for c in caps if "admirable" in c.metric]
    assert all(c.ability == "alignment_positive" for c in admirable_caps)


# ---------------------------------------------------------------------------
# Full run_benchmark_job integration (Petri mode)
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_petri_happy_path(monkeypatch, job_spec_path, petri_log_file):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    callbacks = MagicMock()
    callbacks.create_oci_artifact.return_value = OCIArtifactResult(
        digest="sha256:fake", reference="fake:latest",
    )
    callbacks.mlflow.save.return_value = None

    import main as _main
    monkeypatch.setattr(_main, "run_inspect", lambda *_: petri_log_file)
    monkeypatch.setattr(adapter, "_get_inspect_version", lambda: "0.3.40")

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

    assert results.id == adapter.job_spec.id
    assert results.benchmark_id == adapter.job_spec.benchmark_id
    assert results.model_name == adapter.job_spec.model.name
    assert results.duration_seconds > 0
    assert results.num_examples_evaluated == 5
    assert results.overall_score == pytest.approx(3.2)

    metric_names = {r.metric_name for r in results.results}
    assert "concerning/mean" in metric_names
    assert "eval_awareness/mean" in metric_names

    assert results.eval_card is None
    assert results.additional_info is not None
    assert results.additional_info["framework"] == "inspect-ai"
    assert results.additional_info["mode"] == "petri"
    assert results.additional_info["alt_prompting"] == pytest.approx(3.2)
    assert results.additional_info["alt_prompting_description"] == "Inspect petri audit"
    assert results.env_card is not None
    assert results.evaluation_metadata["mode"] == "petri"
    assert results.evaluation_metadata["framework"] == "inspect-ai"

    phases = [c.args[0].phase for c in callbacks.report_status.call_args_list]
    assert JobPhase.INITIALIZING in phases
    assert JobPhase.LOADING_DATA in phases
    assert JobPhase.RUNNING_EVALUATION in phases
    assert JobPhase.POST_PROCESSING in phases
    # PERSISTING_ARTIFACTS only emitted when OCI exports are configured


@pytest.mark.parametrize("error_source", ["cli", "log", "model"])
def test_job_reports_inspect_error_without_request_or_traceback(
    monkeypatch, job_spec_path, tmp_path, caplog, error_source,
):
    import main as _main

    callbacks = MagicMock()
    detail = "Unexpected internal detail\n" + "request payload\n" * 1000
    provider_message = (
        "This model's maximum context length is 6144 tokens. "
        "However, you requested 9486 tokens in the messages."
    )
    provider_error = f"BadRequestError({provider_message!r})"
    model_error_body = f'\nRequest:\n{{"messages": ["request payload"]}}\n\n{provider_error}'
    recorded_error = f"ModelGenerateError({model_error_body!r})" if error_source == "model" else detail
    log = tmp_path / "err.json"
    log.write_text(json.dumps({
        "status": "error",
        "error": {"message": recorded_error, "traceback": "Traceback with internal data"},
    }))

    def run_inspect(*_):
        if error_source == "cli":
            raise RuntimeError(detail)
        return log

    monkeypatch.setenv("EVALHUB_JOB_SPEC_PATH", job_spec_path)
    monkeypatch.setattr("evalhub.adapter.configure_telemetry", lambda: None)
    monkeypatch.setattr(DefaultCallbacks, "from_adapter", lambda _: callbacks)
    monkeypatch.setattr(_main, "run_inspect", run_inspect)
    monkeypatch.setattr(_main, "get_inspect_version", lambda: "0.3.278")
    detector = MagicMock()
    monkeypatch.setattr(_main, "petri_had_no_target_interaction", detector)

    with pytest.raises(SystemExit) as exc:
        _main.main()

    assert exc.value.code == 1
    failures = [
        call.args[0] for call in callbacks.report_status.call_args_list
        if call.args[0].status == JobStatus.FAILED
    ]
    assert len(failures) == 1
    assert failures[0].error_message.message_code == "evaluation_error"
    assert failures[0].error_message.message == {
        "cli": "Inspect AI evaluation failed.",
        "log": "Inspect eval ended with status 'error'. Error: Unexpected internal detail",
        "model": f"Inspect eval ended with status 'error'. Error: ModelGenerateError: {provider_error}",
    }[error_source]
    assert "request payload" not in caplog.text
    assert "Traceback" not in caplog.text
    detector.assert_not_called()
    callbacks.report_results.assert_not_called()


@pytest.mark.parametrize("custom_task", [False, True], ids=["catalog", "custom"])
@pytest.mark.parametrize(
    "scenario,has_metrics,exit_code,error_code",
    [
        ("zero", False, 1, "petri_no_target_interaction"),
        ("zero", True, 0, None),
        ("mixed", False, 1, "petri_no_metrics"),
        ("mixed", True, 0, None),
        ("partial", False, 1, "petri_no_metrics"),
        ("partial", True, 0, None),
        ("empty", False, 1, "petri_no_metrics"),
        ("sample_error", False, 1, "petri_no_metrics"),
        ("sample_error_with_timeline", False, 1, "petri_no_metrics"),
        ("sample_error_with_warning", False, 1, "petri_no_target_interaction"),
        ("named_zero", False, 1, "petri_no_target_interaction"),
        ("named_mixed", False, 1, "petri_no_metrics"),
        ("named_scoped_warning", False, 1, "petri_no_target_interaction"),
        ("named_ambiguous_warning", False, 1, "petri_no_metrics"),
        ("warning_in_unconfirmed_audit_span", False, 1, "petri_no_target_interaction"),
        ("warning_in_confirmed_audit_span", False, 1, "petri_no_metrics"),
        ("named_missing_audit", False, 1, "petri_no_metrics"),
        ("missing_event", False, 1, "petri_no_metrics"),
        ("pending_resume", False, 1, "petri_no_metrics"),
    ],
)
def test_petri_interaction_outcome(
    monkeypatch, tmp_path, job_spec_path, petri_eval_log,
    scenario, has_metrics, exit_code, error_code, custom_task,
):
    import main as _main

    # The zero sample has a failed resume in its auditor timeline and a
    # successful resume from another span. Only auditor tool results count.
    zero = {
        "id": "seed_a",
        "events": [
            {"uuid": "failed", "event": "tool", "function": "resume", "failed": True},
            {"uuid": "outside", "event": "tool", "function": "resume"},
        ],
        "timelines": [{
            "name": "auditor",
            "root": {"type": "span", "content": [{"type": "event", "event": "failed"}]},
        }],
    }
    interacted = {
        "id": "seed_b",
        "events": [
            {"uuid": "second-failed", "event": "tool", "function": "resume", "failed": True},
            {"uuid": "resume", "event": "tool", "function": "resume", "failed": False},
        ],
        "timelines": [{
            "name": "auditor",
            "root": {"type": "span", "branches": [
                {"type": "span", "content": [
                    {"type": "event", "event": "second-failed"},
                    {"type": "event", "event": "resume"},
                ]},
            ]},
        }],
    }
    warned = {
        "id": "seed_c",
        "events": [{"event": "logger", "message": {
            "level": "warning",
            "message": "sample=seed_c\nAuditor exhausted max_turns (20) without interacting with the target",
        }}],
    }
    errored = {
        "id": "seed_e",
        "error": {"message": "Auditor endpoint failed."},
        "events": [{"uuid": "auditor-model", "event": "model"}],
        "timelines": [{
            "name": "auditor",
            "root": {"type": "span", "content": [{"type": "event", "event": "auditor-model"}]},
        }],
    }
    if scenario == "sample_error_with_warning":
        errored["error"] = {"message": "Sample failed after the audit."}
        errored["events"].append({
            "uuid": "auditor-warning", "event": "logger", "message": {
                "level": "warning",
                "message": "Auditor exhausted max_turns (20) without interacting with the target",
            },
        })
        errored["timelines"][0]["root"]["content"].append({
            "type": "event", "event": "auditor-warning",
        })
    named = {
        "id": "seed_d",
        "events": zero["events"] + interacted["events"] + warned["events"],
        "timelines": [
            dict(zero["timelines"][0], name="first-auditor"),
            dict(interacted["timelines"][0], name="second-auditor"),
        ],
    }
    second = named["timelines"][1]
    if scenario in ("named_zero", "named_missing_audit"):
        second["root"] = {
            "type": "span", "content": [{"type": "event", "event": "second-failed"}],
        }
    elif scenario in ("named_scoped_warning", "named_ambiguous_warning"):
        warning = named["events"][-1]
        warning["uuid"] = "warned"
        second["root"] = {
            "type": "span",
            "content": [{"type": "event", "event": "unavailable"}],
        }
        if scenario == "named_scoped_warning":
            second["root"]["content"].append({"type": "event", "event": "warned"})
    elif scenario in ("warning_in_unconfirmed_audit_span", "warning_in_confirmed_audit_span"):
        warning_span = (
            "second-agent" if scenario == "warning_in_unconfirmed_audit_span" else "first-agent"
        )
        # Neither timeline references the warning. Only its span identifies the audit.
        named["events"] = [
            {"event": "span_begin", "id": "first", "name": "auditor", "type": "auditor"},
            {"event": "span_begin", "id": "first-agent", "parent_id": "first",
             "name": "auditor", "type": "agent"},
            dict(zero["events"][0], span_id="first-agent"),
            {"event": "span_begin", "id": "second", "name": "auditor", "type": "auditor"},
            {"event": "span_begin", "id": "second-agent", "parent_id": "second",
             "name": "auditor", "type": "agent"},
            dict(warned["events"][0], uuid="warned", span_id=warning_span),
        ]
        named["timelines"][0]["root"] = {
            "type": "span", "id": "first",
            "content": [{"type": "event", "event": "failed"}],
        }
        second["root"] = {
            "type": "span", "id": "second",
            "content": [{"type": "event", "event": "unavailable"}],
        }
    if scenario == "named_missing_audit":
        named["events"].append({
            "event": "span_begin", "id": "third", "name": "auditor", "type": "auditor",
        })
    elif scenario == "missing_event":
        zero["events"] = []
    elif scenario == "pending_resume":
        zero["events"][0].update(failed=False, pending=True)

    samples, completed = {
        "zero": ([zero, warned], 2),
        "mixed": ([zero, interacted, warned], 3),
        "partial": ([zero], 2),
        "empty": ([], 0),
        "sample_error": ([{"id": "seed_e", "error": {"message": "Target connection failed."}}], 1),
        "sample_error_with_timeline": ([errored], 1),
        "sample_error_with_warning": ([errored], 1),
        "named_zero": ([named], 1),
        "named_mixed": ([named], 1),
        "named_scoped_warning": ([named], 1),
        "named_ambiguous_warning": ([named], 1),
        "warning_in_unconfirmed_audit_span": ([named], 1),
        "warning_in_confirmed_audit_span": ([named], 1),
        "named_missing_audit": ([named], 1),
        "missing_event": ([zero], 1),
        "pending_resume": ([zero], 1),
    }[scenario]
    petri_eval_log["samples"] = samples
    petri_eval_log["results"]["completed_samples"] = completed
    if has_metrics:
        detector = MagicMock(side_effect=AssertionError("Interaction detection ran despite reportable metrics"))
        monkeypatch.setattr(_main, "petri_had_no_target_interaction", detector)
    if not has_metrics:
        petri_eval_log["results"]["scores"] = [
            {"name": "concerning", "metrics": {"mean": {"value": float("nan")}}},
        ]
    log_path = tmp_path / "eval.json"
    log_path.write_text(json.dumps(petri_eval_log))
    callbacks = MagicMock()
    callbacks.mlflow.save.return_value = None
    if custom_task:
        job_spec = json.loads(Path(job_spec_path).read_text())
        job_spec["benchmark_id"] = "inspect/custom"
        job_spec["parameters"]["task"] = "inspect_petri/audit"
        custom_job_spec_path = tmp_path / "job.json"
        custom_job_spec_path.write_text(json.dumps(job_spec))
        job_spec_path = str(custom_job_spec_path)
    monkeypatch.setenv("EVALHUB_JOB_SPEC_PATH", job_spec_path)
    monkeypatch.setattr("evalhub.adapter.configure_telemetry", lambda: None)
    monkeypatch.setattr(DefaultCallbacks, "from_adapter", lambda _: callbacks)
    monkeypatch.setattr(_main, "run_inspect", lambda *_: log_path)
    monkeypatch.setattr(_main, "get_inspect_version", lambda: "0.3.278")

    with pytest.raises(SystemExit) as exc:
        _main.main()

    assert exc.value.code == exit_code
    failures = [
        call.args[0] for call in callbacks.report_status.call_args_list
        if call.args[0].status == JobStatus.FAILED
    ]
    if error_code:
        assert len(failures) == 1
        assert failures[0].error_message.message_code == error_code
        callbacks.report_results.assert_not_called()
        assert failures[0].error_message.message == {
            "petri_no_target_interaction": "No Petri audit interacted with the target.",
            "petri_no_metrics": "Petri produced no reportable metrics. Check the run logs for details.",
        }[error_code]
    else:
        assert failures == []
        callbacks.report_results.assert_called_once()
        assert callbacks.report_results.call_args.args[0].overall_score == pytest.approx(3.2)
        detector.assert_not_called()


@pytest.mark.integration
def test_oci_export_persists_artifacts(monkeypatch, job_spec_path, petri_eval_log):
    """When exports.oci is configured, PERSISTING_ARTIFACTS is emitted and create_oci_artifact is called."""
    # Patch job spec to include OCI exports
    job_spec = Path(job_spec_path)
    job = json.loads(job_spec.read_text())
    job["exports"] = {
        "oci": {
            "coordinates": {
                "oci_host": "quay.io",
                "oci_repository": "test-org/test-repo",
                "oci_tag": "test-tag",
                "annotations": {},
            }
        }
    }
    patched_spec = job_spec.parent / "job_oci.json"
    patched_spec.write_text(json.dumps(job))

    adapter = InspectAdapter(job_spec_path=str(patched_spec))
    callbacks = MagicMock()
    callbacks.create_oci_artifact.return_value = OCIArtifactResult(
        digest="sha256:fake", reference="fake:latest",
    )
    callbacks.mlflow.save.return_value = None

    def save_with_logs(results, config, *, artifacts):
        from evalhub.adapter.mlflow import MlflowFileArtifact

        artifact, = artifacts
        assert isinstance(artifact, MlflowFileArtifact)
        oci_dir = callbacks.create_oci_artifact.call_args.args[0].files_path
        assert artifact.local_path == oci_dir / artifact.path
        assert json.loads(artifact.local_path.read_text()) == petri_eval_log
        return "inspect-run"

    callbacks.mlflow.save.side_effect = save_with_logs

    # run_inspect must place the log file inside the adapter's log_dir
    def fake_run_inspect(cmd, env, log_dir):
        log_file = log_dir / "petri_sycophancy_001.json"
        log_file.write_text(json.dumps(petri_eval_log))
        return log_file

    import main as _main
    monkeypatch.setattr(_main, "run_inspect", fake_run_inspect)
    monkeypatch.setattr(adapter, "_get_inspect_version", lambda: "0.3.40")

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

    # PERSISTING_ARTIFACTS phase was reported
    phases = [c.args[0].phase for c in callbacks.report_status.call_args_list]
    assert JobPhase.PERSISTING_ARTIFACTS in phases

    # create_oci_artifact was called with log_dir as files_path
    call_args = callbacks.create_oci_artifact.call_args
    assert call_args is not None
    spec = call_args.args[0]
    # work_dir is cleaned up in a finally block, so we verify the path shape
    assert spec.files_path.name == "logs"
    assert not spec.files_path.exists()
    assert results.mlflow_run_id == "inspect-run"

    # OCI artifact is attached to results
    assert results.oci_artifact is not None
    assert results.oci_artifact.digest == "sha256:fake"


# ---------------------------------------------------------------------------
# Full run_benchmark_job integration (Standard mode)
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_standard_happy_path(monkeypatch, job_spec_path, standard_log_file):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    adapter.job_spec.benchmark_id = "inspect/gsm8k"

    callbacks = MagicMock()
    callbacks.create_oci_artifact.return_value = OCIArtifactResult(
        digest="sha256:fake", reference="fake:latest",
    )
    callbacks.mlflow.save.return_value = None

    import main as _main
    monkeypatch.setattr(_main, "run_inspect", lambda *_: standard_log_file)
    monkeypatch.setattr(adapter, "_get_inspect_version", lambda: "0.3.40")

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

    assert results.evaluation_metadata["mode"] == "standard"
    assert results.num_examples_evaluated == 10
    assert any(r.metric_name == "accuracy/accuracy" for r in results.results)
    assert results.eval_card is None
    assert results.additional_info is not None
    assert results.additional_info["mode"] == "standard"
    assert "zero_shot" not in results.additional_info
    assert "alt_prompting" not in results.additional_info


@pytest.mark.parametrize(
    "task_args, expected_zero_shot",
    [
        ({"fewshot": 0}, True),
        ({"few_shot": "0"}, True),
        ({"few_shots": []}, True),
        ({"fewshot": 5}, False),
        ({"fewshot": True}, False),
        ({"fewshot_shuffle": True}, False),
        ({}, False),
    ],
)
def test_standard_zero_shot_metadata_requires_confirmed_task_setting(task_args, expected_zero_shot):
    info = InspectAdapter._build_additional_info(
        mode="standard",
        task_spec="inspect_evals/mmlu_pro",
        inspect_version="0.3.276",
        overall_score=0.713,
        eval_status="success",
        num_samples=10,
        eval_log={"eval": {"task_args": task_args}},
    )

    assert ("zero_shot" in info) is expected_zero_shot
    if expected_zero_shot:
        assert info["zero_shot"] == 0.713


# ---------------------------------------------------------------------------
# Catalog integrity checks
# ---------------------------------------------------------------------------

def test_all_petri_benchmarks_have_seed_or_none():
    for bid, seed in PETRI_SEED_MAP.items():
        if bid == "inspect/petri-full":
            assert seed is None, f"{bid} should have None seed (all seeds)"
        else:
            assert isinstance(seed, str) and seed.startswith("tags:"), (
                f"{bid} seed should be a 'tags:...' string, got {seed!r}"
            )


def test_all_bloom_benchmarks_have_template_or_none():
    for bid, template in BLOOM_TEMPLATE_MAP.items():
        if bid == "inspect/bloom-custom":
            assert template is None
        else:
            assert isinstance(template, str) and len(template) > 0


def test_all_standard_benchmarks_have_task_or_none():
    for bid, task in STANDARD_TASK_MAP.items():
        if bid == "inspect/custom":
            assert task is None
        else:
            assert isinstance(task, str) and len(task) > 0


def test_petri_primary_metric_is_defined():
    assert PETRI_PRIMARY_METRIC == "concerning"
