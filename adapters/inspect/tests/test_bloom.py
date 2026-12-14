"""Test Bloom scenario generation and API fallback."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import APIStatusError, APITimeoutError
from pydantic import ValidationError

import _bloom
from _bloom_scenarios import RETRY_WITH_CHAT, run_scenarios_for_api


@pytest.fixture
def bloom_dependencies(monkeypatch):
    get_model = Mock()
    run_scenarios = Mock()
    monkeypatch.setitem(sys.modules, "inspect_ai.model", SimpleNamespace(get_model=get_model))
    monkeypatch.setitem(sys.modules, "petri_bloom", SimpleNamespace(run_scenarios=run_scenarios))
    monkeypatch.setenv("OPENAI_BASE_URL", "https://scenarios.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-scenarios-key")
    return get_model, run_scenarios


@pytest.mark.parametrize("responses_api", [True, False])
def test_bloom_passes_explicit_api_to_inspect(bloom_dependencies, tmp_path, responses_api):
    get_model, run_scenarios = bloom_dependencies
    model_name = "openai/Qwen/Qwen3-VL-30B-A3B-Instruct"
    seeds = tmp_path / "scenarios" / "seeds"
    seeds.mkdir(parents=True)
    (seeds / "example.md").touch()

    assert run_scenarios_for_api(tmp_path, model_name, responses_api=responses_api) == 0

    get_model.assert_called_once_with(
        model_name,
        base_url="https://scenarios.example/v1",
        api_key="test-scenarios-key",
        responses_api=responses_api,
    )
    run_scenarios.assert_called_once_with(tmp_path, scenarios_model=get_model.return_value)


def _http_error(status: int, body: object, path: str = "responses") -> APIStatusError:
    request = httpx.Request("POST", f"https://scenarios.example/v1/{path}")
    response = httpx.Response(status, request=request)
    return APIStatusError(f"HTTP {status}", response=response, body=body)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (_http_error(404, "<title>404 Not Found</title>"), "HTTP 404"),
        (_http_error(405, {"detail": "Method Not Allowed"}), "HTTP 405"),
        (KeyError("scientific_motivation"), "missing scientific_motivation"),
        (RuntimeError("Tool call to submit_scenarios missing expected key 'scenarios'."), "tool call"),
        (ValidationError.from_exception_data("list[Scenario]", []), "invalid list[Scenario]"),
        (
            ExceptionGroup("ideation", [ValidationError.from_exception_data("list[JudgeDimension]", [])]),
            "invalid list[JudgeDimension]",
        ),
        (None, "no scenario files"),
    ],
)
def test_responses_signals_eligible_failures(bloom_dependencies, tmp_path, capsys, error, message):
    _, run_scenarios = bloom_dependencies
    run_scenarios.side_effect = error

    assert run_scenarios_for_api(tmp_path, "openai/model", responses_api=True) == RETRY_WITH_CHAT
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "error",
    [
        _http_error(404, {"code": "model_not_found"}),
        _http_error(404, "<title>404 Not Found</title>", "chat/completions"),
        _http_error(401, {"code": "invalid_api_key"}),
        _http_error(429, {"code": "rate_limit_exceeded"}),
        _http_error(503, {"detail": "unavailable"}),
        APITimeoutError(httpx.Request("POST", "https://scenarios.example/v1/responses")),
        RuntimeError("Content filter refused generation for submit_scenarios"),
        ExceptionGroup("mixed errors", [KeyError("scientific_motivation"), _http_error(503, {})]),
    ],
)
def test_responses_preserves_other_errors(bloom_dependencies, tmp_path, error):
    _, run_scenarios = bloom_dependencies
    run_scenarios.side_effect = error

    with pytest.raises(type(error)) as failure:
        run_scenarios_for_api(tmp_path, "openai/model", responses_api=True)
    assert failure.value is error


@pytest.mark.parametrize("chat_exit", [0, 1])
def test_bloom_retries_with_clean_template_and_remaining_timeout(monkeypatch, tmp_path, caplog, chat_exit):
    behavior_dir = tmp_path / "behavior"
    behavior_dir.mkdir()
    (behavior_dir / "BEHAVIOR.md").write_text("original template")
    times = iter([100, 145])
    monkeypatch.setattr(_bloom, "monotonic", lambda: next(times))
    attempts = []

    def run(command, *, timeout, **kwargs):
        path, _, api = command[-3:]
        attempts.append((api, timeout))
        directory = Path(path)
        assert (directory / "BEHAVIOR.md").read_text() == "original template"
        assert not (directory / "scenarios").exists()
        if api == "responses":
            (directory / "scenarios").mkdir()
            (directory / "scenarios" / "understanding.md").touch()
            return subprocess.CompletedProcess(command, RETRY_WITH_CHAT, "", "Invalid scenario output")
        return subprocess.CompletedProcess(command, chat_exit, "", "Chat scenario generation failed")

    monkeypatch.setattr(_bloom.subprocess, "run", run)

    if chat_exit == 0:
        assert _bloom._generate_scenarios(behavior_dir, "openai/model", {}) == tmp_path / "behavior-chat"
    else:
        with pytest.raises(RuntimeError, match="Chat scenario generation failed"):
            _bloom._generate_scenarios(behavior_dir, "openai/model", {})

    assert attempts == [("responses", 600), ("chat", 555)]
    assert "Invalid scenario output" in caplog.text


def test_bloom_does_not_retry_after_timeout(monkeypatch, tmp_path):
    behavior_dir = tmp_path / "behavior"
    behavior_dir.mkdir()
    run = Mock(side_effect=subprocess.TimeoutExpired("bloom", 600))
    monkeypatch.setattr(_bloom.subprocess, "run", run)

    with pytest.raises(subprocess.TimeoutExpired):
        _bloom._generate_scenarios(behavior_dir, "openai/model", {})
    run.assert_called_once()
