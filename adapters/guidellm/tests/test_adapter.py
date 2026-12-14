"""Integration tests for the GuideLLM adapter.

Verifies the adapter plumbing (instantiation, lifecycle callbacks, metric
extraction, result structure) WITHOUT invoking the real GuideLLM CLI.
The subprocess method is monkeypatched and results are seeded on disk.
"""

import json
from types import SimpleNamespace

import pytest
from unittest.mock import create_autospec

from evalhub.adapter import JobCallbacks, JobPhase, OCIArtifactResult
from main import GuideLLMAdapter

# Minimal canned output matching GuideLLM's benchmarks.json structure.
# Based loosely on: https://github.com/vllm-project/guidellm/blob/main/tests/unit/entrypoints/assets/benchmarks_stripped.yaml
CANNED_BENCHMARKS = {
    "benchmarks": [{
        "metrics": {
            "requests_per_second": {"successful": {"mean": 12.5}},
            "prompt_tokens_per_second": {"successful": {"mean": 850.0}},
            "output_tokens_per_second": {"successful": {"mean": 420.0}},
            "time_to_first_token_ms": {"successful": {"mean": 45.2}},
            "inter_token_latency_ms": {"successful": {"mean": 8.1}},
            "request_totals": {"successful": 20},
        }
    }]
}


@pytest.mark.integration
def test_guidellm_happy_path(monkeypatch):
    """Full run_benchmark_job with mocked subprocess and canned results."""
    adapter = GuideLLMAdapter(job_spec_path="meta/job.json")

    callbacks = create_autospec(JobCallbacks)
    callbacks.create_oci_artifact.return_value = OCIArtifactResult(
        digest="sha256:fake", reference="fake:latest",
    )

    # Patch _run_guidellm to write canned data into adapter.results_dir.
    # At call time, run_benchmark_job has already set self.results_dir
    # before calling _run_guidellm.
    def fake_run_guidellm(cmd):
        (adapter.results_dir / "benchmarks.json").write_text(
            json.dumps(CANNED_BENCHMARKS)
        )

    monkeypatch.setattr(adapter, "_run_guidellm", fake_run_guidellm)

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)
    from evalhub.adapter.mlflow import MlflowFileArtifact

    artifact, = adapter.mlflow_artifacts
    assert isinstance(artifact, MlflowFileArtifact)
    assert artifact.path == "benchmarks.json"
    assert json.loads(artifact.local_path.read_text()) == CANNED_BENCHMARKS

    # FrameworkAdapter contract
    assert results.id == adapter.job_spec.id
    assert results.benchmark_id == adapter.job_spec.benchmark_id
    assert results.benchmark_index == adapter.job_spec.benchmark_index
    assert results.model_name == adapter.job_spec.model.name
    assert results.duration_seconds > 0

    # Metrics extracted from canned data
    assert len(results.results) > 0
    metric_names = {r.metric_name for r in results.results}
    assert "requests_per_second" in metric_names
    assert "prompt_tokens_per_second" in metric_names
    assert "output_tokens_per_second" in metric_names
    assert "mean_ttft_ms" in metric_names
    assert "mean_itl_ms" in metric_names

    # Overall score and example count
    assert results.overall_score == 12.5
    assert results.num_examples_evaluated == 20

    # Callback lifecycle phases
    phases = [c.args[0].phase for c in callbacks.report_status.call_args_list]
    assert phases[0] == JobPhase.INITIALIZING
    assert JobPhase.RUNNING_EVALUATION in phases
    assert JobPhase.POST_PROCESSING in phases


@pytest.mark.parametrize(
    ("benchmark_id", "parameters", "expected_profile", "expected_rate"),
    [
        ("sweep", {"rate": 2}, "sweep", "2"),
        ("throughput", {"rate": 1}, "throughput", "1"),
        ("concurrent", {"rate": "1,4"}, "concurrent", "1,4"),
        ("constant", {"rate": 0.5}, "constant", "0.5"),
        ("poisson", {"rate": 0.5}, "poisson", "0.5"),
        ("sweep", {}, "sweep", None),
        ("throughput", {}, "throughput", "512"),
        ("concurrent", {}, "concurrent", "2"),
        ("constant", {}, "constant", "1"),
        ("poisson", {}, "poisson", "1"),
        ("quick_perf_test", {}, "sweep", None),
        ("comprehensive_perf_test", {}, "sweep", None),
        ("performance_quick", {}, "sweep", None),
        ("async", {}, "sweep", None),
        ("quick_perf_test", {"profile": "constant"}, "constant", "1"),
        ("quick_perf_test", {"profile": "async"}, "async", "1"),
        ("quick_perf_test", {"profile": "async", "rate": 0.5}, "async", "0.5"),
        ("throughput", {"profile": "synchronous"}, "synchronous", None),
    ],
)
def test_guidellm_uses_effective_profile(
    monkeypatch, benchmark_id, parameters, expected_profile, expected_rate,
):
    monkeypatch.delenv("GUIDELLM__MAX_CONCURRENCY", raising=False)
    adapter = GuideLLMAdapter(job_spec_path="meta/job.json")
    job_spec = adapter.job_spec.model_copy(
        update={"benchmark_id": benchmark_id, "parameters": parameters},
    )
    callbacks = create_autospec(JobCallbacks)
    callbacks.create_oci_artifact.return_value = OCIArtifactResult(
        digest="sha256:fake", reference="fake:latest",
    )

    def fake_run_guidellm(cmd):
        assert cmd[cmd.index("--profile") + 1] == expected_profile
        if expected_rate is None:
            assert "--rate" not in cmd
        else:
            assert cmd[cmd.index("--rate") + 1] == expected_rate
        (adapter.results_dir / "benchmarks.json").write_text(
            json.dumps(CANNED_BENCHMARKS)
        )

    monkeypatch.setattr(adapter, "_run_guidellm", fake_run_guidellm)

    results = adapter.run_benchmark_job(job_spec, callbacks)

    assert results.evaluation_metadata["profile"] == expected_profile


@pytest.mark.integration
def test_guidellm_primary_score_override(monkeypatch):
    """overall_score uses primary_score.metric when the server provides one."""
    adapter = GuideLLMAdapter(job_spec_path="meta/job.json")

    callbacks = create_autospec(JobCallbacks)
    callbacks.create_oci_artifact.return_value = OCIArtifactResult(
        digest="sha256:fake", reference="fake:latest",
    )

    def fake_run_guidellm(cmd):
        (adapter.results_dir / "benchmarks.json").write_text(
            json.dumps(CANNED_BENCHMARKS)
        )

    monkeypatch.setattr(adapter, "_run_guidellm", fake_run_guidellm)

    # Simulate the primary_score field that eval-hub-sdk#188 adds to JobSpec.
    # Use object.__setattr__ to bypass Pydantic model validation since
    # the installed SDK version may not have this field yet.
    object.__setattr__(
        adapter.job_spec,
        "primary_score",
        SimpleNamespace(metric="output_tokens_per_second", lower_is_better=False),
    )

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

    assert results.overall_score == 420.0


def test_guidellm_subprocess_diagnostics_are_reported_in_failure_status(monkeypatch):
    """Propagate bounded subprocess diagnostics through the failed status callback."""
    adapter = GuideLLMAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)
    callbacks.create_oci_artifact.return_value = OCIArtifactResult(
        digest="sha256:fake", reference="fake:latest",
    )
    diagnostic = (
        "GuideLLM failed with exit code 1\n"
        "Last subprocess output (stdout/stderr):\nHTTP 429: rate limit exceeded"
    )

    def fail_with_diagnostics(_cmd):
        """Simulate a GuideLLM subprocess failure with captured output."""
        raise RuntimeError(diagnostic)

    monkeypatch.setattr(adapter, "_run_guidellm", fail_with_diagnostics)

    with pytest.raises(RuntimeError, match="GuideLLM failed with exit code 1"):
        adapter.run_benchmark_job(adapter.job_spec, callbacks)

    failure = callbacks.report_status.call_args_list[-1].args[0]
    assert failure.status.value == "failed"
    assert failure.error_message.message == diagnostic
