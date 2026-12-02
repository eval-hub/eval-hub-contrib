"""Test the Bloom Chat Completions API and connection."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

from _bloom_chat import run_chat_scenarios


def test_chat_scenarios_passes_model_with_responses_api_disabled(monkeypatch, tmp_path):
    get_model = Mock()
    run_scenarios = Mock()
    monkeypatch.setitem(sys.modules, "inspect_ai.model", SimpleNamespace(get_model=get_model))
    monkeypatch.setitem(sys.modules, "petri_bloom", SimpleNamespace(run_scenarios=run_scenarios))
    monkeypatch.setenv("OPENAI_BASE_URL", "https://scenarios.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-scenarios-key")
    model_name = "openai/Qwen/Qwen3-VL-30B-A3B-Instruct"

    run_chat_scenarios(tmp_path, model_name)

    get_model.assert_called_once_with(
        model_name,
        base_url="https://scenarios.example/v1",
        api_key="test-scenarios-key",
        responses_api=False,
    )
    run_scenarios.assert_called_once_with(tmp_path, scenarios_model=get_model.return_value)
