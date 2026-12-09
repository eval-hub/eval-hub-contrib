"""Generation limits must apply to primary and auxiliary Inspect models."""

from unittest.mock import Mock

import pytest

from _execution import build_env
from main import InspectAdapter


@pytest.mark.parametrize("max_tokens", [None, 1024, "2048"])
def test_generation_limit_comes_from_the_job(max_tokens, job_spec_path, monkeypatch):
    monkeypatch.setenv("EVALHUB_INSPECT_OUTPUT_TOKEN_LIMIT", "999")
    config = InspectAdapter(job_spec_path=job_spec_path).job_spec
    config.parameters["max_tokens"] = max_tokens
    env = build_env(config, "standard")

    assert env.get("EVALHUB_INSPECT_OUTPUT_TOKEN_LIMIT") == (
        None if max_tokens is None else str(max_tokens)
    )


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "", "1.5", "unlimited", {}, []])
def test_invalid_generation_limit_is_rejected_before_bloom_preparation(value, job_spec_path, monkeypatch):
    adapter = InspectAdapter(job_spec_path=job_spec_path)
    config = adapter.job_spec
    config.benchmark_id = "inspect/bloom-sycophancy"
    config.parameters["max_tokens"] = value
    prepare = Mock()
    monkeypatch.setattr("main.bloom_prepare", prepare)

    with pytest.raises(ValueError, match="max_tokens must be a positive integer"):
        adapter.run_benchmark_job(config, Mock())

    prepare.assert_not_called()
