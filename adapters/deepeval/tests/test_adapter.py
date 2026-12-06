"""Integration tests for the DeepEval adapter.

Verifies adapter plumbing by monkeypatching deepeval.evaluate() and
the data-loading layer so no real API calls or test data files are needed.
"""

import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec

import pytest
from evalhub.adapter import JobCallbacks, JobPhase, OCIArtifactResult

from deepeval_adapter.benchmarks import BENCHMARKS
from deepeval_adapter.cases import (
    build_conversational_test_cases,
    build_single_turn_test_cases,
    coerce_list,
)
from deepeval_adapter.data_loading import load_dataset
from deepeval_adapter.json_correctness import run_json_correctness
from deepeval_adapter.results import extract_results
from main import DeepEvalAdapter


def _make_canned_eval_results(
    score=0.85, name="Faithfulness", reason="All claims supported"
):
    """Build a fake object matching deepeval.evaluate()'s return shape."""
    metric_data = SimpleNamespace(
        score=score, success=score >= 0.5, reason=reason, name=name
    )
    test_result = SimpleNamespace(metrics_data=[metric_data])
    return SimpleNamespace(test_results=[test_result])


# (benchmark_id, file_content, dataset_format, expected_metrics)
BENCHMARK_CASES = [
    pytest.param(
        "faithfulness",
        "input,actual_output,retrieval_context\nq,a,ctx\n",
        "csv",
        ["faithfulness_score", "cases_count", "passing_cases_count"],
        id="faithfulness",
    ),
    pytest.param(
        "hallucination",
        "input,actual_output,context\nq,a,ctx\n",
        "csv",
        ["hallucination_score", "hallucination_detected"],
        id="hallucination",
    ),
    pytest.param(
        "correctness",
        "input,actual_output,expected_output\nq,a,expected\n",
        "csv",
        ["correctness_score"],
        id="correctness",
    ),
    pytest.param(
        "relevancy",
        "input,actual_output\nq,a\n",
        "csv",
        ["relevancy_score"],
        id="relevancy",
    ),
    pytest.param(
        "summarization",
        "input,actual_output\nq,a\n",
        "csv",
        ["summarization_score"],
        id="summarization",
    ),
    # Multi-turn benchmarks — JSONL format
    pytest.param(
        "conversation-completeness",
        json.dumps(
            {
                "turns": [
                    {"role": "user", "content": "How do I reset my password?"},
                    {
                        "role": "assistant",
                        "content": "Click on 'Forgot password' on the login page.",
                    },
                ]
            }
        ),
        "jsonl",
        ["conversation_completeness_score"],
        id="conversation-completeness",
    ),
    pytest.param(
        "role-adherence",
        json.dumps(
            {
                "turns": [
                    {"role": "user", "content": "Hello, I need help."},
                    {"role": "assistant", "content": "Hi! I'm here to help you."},
                ],
                "chatbot_role": "friendly customer support agent",
            }
        ),
        "jsonl",
        ["role_adherence_score"],
        id="role-adherence",
    ),
    pytest.param(
        "knowledge-retention",
        json.dumps(
            {
                "turns": [
                    {"role": "user", "content": "My name is Alice."},
                    {"role": "assistant", "content": "Nice to meet you, Alice!"},
                    {"role": "user", "content": "What's my name?"},
                    {"role": "assistant", "content": "Your name is Alice."},
                ]
            }
        ),
        "jsonl",
        ["knowledge_retention_score"],
        id="knowledge-retention",
    ),
]


@pytest.mark.integration
@pytest.mark.parametrize(
    "benchmark_id,file_content,dataset_format,expected_metrics", BENCHMARK_CASES
)
def test_deepeval_happy_path(
    tmp_path, monkeypatch, benchmark_id, file_content, dataset_format, expected_metrics
):
    """Full run_benchmark_job with mocked evaluate() and canned data."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    with open(Path("meta/job.json")) as f:
        job = json.load(f)
    job["benchmark_id"] = benchmark_id
    job["parameters"]["dataset_format"] = dataset_format
    (meta_dir / "job.json").write_text(json.dumps(job))

    adapter = DeepEvalAdapter(job_spec_path=str(meta_dir / "job.json"))
    callbacks = create_autospec(JobCallbacks)

    data_dir = tmp_path / "test_data"
    data_dir.mkdir()

    if dataset_format == "csv":
        (data_dir / "data.csv").write_text(file_content)
    else:
        (data_dir / "data.jsonl").write_text(file_content)

    monkeypatch.setattr("deepeval_adapter.adapter.resolve_data_dir", lambda _config: str(data_dir))
    monkeypatch.setattr(
        "deepeval_adapter.adapter.resolve_judge_model",
        lambda _name, _url, **kwargs: SimpleNamespace(name="MockModel"),
    )
    monkeypatch.setattr(
        "deepeval_adapter.adapter.create_metric",
        lambda _bid, _model, _threshold, _params: SimpleNamespace(name="MockMetric"),
    )

    canned = _make_canned_eval_results()
    monkeypatch.setattr("deepeval_adapter.adapter.evaluate", lambda **kwargs: canned)

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

    # FrameworkAdapter contract
    assert results.id == adapter.job_spec.id
    assert results.benchmark_id == benchmark_id
    assert results.model_name == adapter.job_spec.model.name
    assert results.duration_seconds > 0
    assert results.num_examples_evaluated == 1

    # Expected aggregate metrics present
    metric_names = [r.metric_name for r in results.results]
    for expected in expected_metrics:
        assert expected in metric_names, f"Missing metric {expected} for {benchmark_id}"

    # Overall score
    assert results.overall_score is not None
    assert results.overall_score == pytest.approx(0.85, abs=0.01)

    # Callback lifecycle phases
    phases = [c.args[0].phase for c in callbacks.report_status.call_args_list]
    assert JobPhase.INITIALIZING in phases
    assert JobPhase.LOADING_DATA in phases
    assert JobPhase.RUNNING_EVALUATION in phases
    assert JobPhase.POST_PROCESSING in phases
    # PERSISTING_ARTIFACTS only emitted when OCI exports are configured


@pytest.mark.integration
@pytest.mark.parametrize("save_samples", [None, False, True])
def test_oci_export_persists_artifacts(tmp_path, monkeypatch, save_samples):
    """With exports.oci, PERSISTING_ARTIFACTS is emitted and only this run's files are uploaded."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    with open(Path("meta/job.json")) as f:
        job = json.load(f)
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
    if save_samples is not None:
        job["parameters"]["save_sample_results"] = save_samples
    (meta_dir / "job.json").write_text(json.dumps(job))

    adapter = DeepEvalAdapter(job_spec_path=str(meta_dir / "job.json"))
    callbacks = create_autospec(JobCallbacks)
    callbacks.mlflow = MagicMock()
    callbacks.mlflow.save.return_value = "test-run"
    uploaded = {}

    def upload(spec):
        uploaded.update({p.name: p.read_bytes() for p in spec.files_path.iterdir()})
        return OCIArtifactResult(digest="sha256:fake", reference="fake:latest")

    callbacks.create_oci_artifact.side_effect = upload

    data_dir = tmp_path / "test_data"
    data_dir.mkdir()
    (data_dir / "data.csv").write_text(
        "input,actual_output,retrieval_context\nq,a,ctx\n"
    )

    monkeypatch.setattr("deepeval_adapter.adapter.resolve_data_dir", lambda _config: str(data_dir))
    monkeypatch.setattr(
        "deepeval_adapter.adapter.resolve_judge_model",
        lambda _name, _url, **kwargs: SimpleNamespace(name="MockModel"),
    )
    monkeypatch.setattr(
        "deepeval_adapter.adapter.create_metric",
        lambda _bid, _model, _threshold, _params: SimpleNamespace(name="MockMetric"),
    )
    monkeypatch.setattr("deepeval_adapter.adapter.evaluate", lambda **kwargs: _make_canned_eval_results())

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

    phases = [c.args[0].phase for c in callbacks.report_status.call_args_list]
    assert JobPhase.PERSISTING_ARTIFACTS in phases

    # The upload came from a staging directory that is gone once the call returns.
    call_args = callbacks.create_oci_artifact.call_args
    assert call_args is not None
    assert not call_args.args[0].files_path.exists()
    assert "results_summary.json" in uploaded

    local_results = adapter.local_jobs_base_path / "results"
    sample_path = local_results / "sample_results.jsonl"
    assert sample_path.exists() == (save_samples is True)
    assert (local_results / "manifest.json").exists() == (save_samples is True)
    assert set(uploaded) == (
        {"results_summary.json", "sample_results.jsonl", "manifest.json"}
        if save_samples
        else {"results_summary.json"}
    )
    if save_samples is True:
        rows = [json.loads(line) for line in sample_path.read_text().splitlines()]
        assert rows[0]["sample_id"] == "0"
        assert all(set(row) == {"sample_id", "prediction", "metric"} for row in rows)
        assert rows[0]["prediction"] == 0.85
        manifest = json.loads((local_results / "manifest.json").read_text())
        assert manifest == {
            "primary_score": {"metric": "faithfulness_score"},
            "estimand": "mean",
        }

    # OCI and MLflow receive identical bytes.
    mlflow_files = {
        a.path: a.content for a in callbacks.mlflow.save.call_args.kwargs["artifacts"]
    }
    assert mlflow_files == uploaded

    assert results.oci_artifact is not None
    assert results.oci_artifact.digest == "sha256:fake"


@pytest.mark.integration
def test_validate_config_rejects_unknown_benchmark(tmp_path):
    """_validate_config raises ValueError for an unknown benchmark_id."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    shutil.copy(Path("meta/job.json"), meta_dir / "job.json")

    adapter = DeepEvalAdapter(job_spec_path=str(meta_dir / "job.json"))

    config = MagicMock()
    config.benchmark_id = "deepeval-nonexistent"
    config.parameters = {"eval_model_name": "gpt-4o"}

    with pytest.raises(ValueError, match="Unsupported benchmark_id"):
        adapter._validate_config(config)


@pytest.mark.integration
def test_build_test_cases_skips_incomplete_records():
    """Records missing required columns are skipped, not errored."""
    records = [
        {"input": "q1", "actual_output": "a1", "retrieval_context": "ctx1"},
        {"input": "q2"},  # missing actual_output and retrieval_context
        {"input": "q3", "actual_output": "a3", "retrieval_context": "ctx3"},
    ]
    cases = build_single_turn_test_cases(records, "faithfulness")
    assert len(cases) == 2


@pytest.mark.integration
def test_build_test_cases_raises_on_all_invalid():
    """If every record is incomplete, raise ValueError."""
    records = [
        {"input": "q1"},  # missing actual_output and retrieval_context
    ]
    with pytest.raises(ValueError, match="No valid test cases"):
        build_single_turn_test_cases(records, "faithfulness")


@pytest.mark.integration
def test_load_dataset_csv(tmp_path):
    """load_dataset reads CSV files correctly."""
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("input,actual_output\nq1,a1\nq2,a2\n")
    records = load_dataset(str(tmp_path), "csv")
    assert len(records) == 2
    assert records[0]["input"] == "q1"


@pytest.mark.integration
def test_load_dataset_jsonl(tmp_path):
    """load_dataset reads JSONL files correctly."""
    jsonl_file = tmp_path / "data.jsonl"
    jsonl_file.write_text(
        json.dumps({"input": "q1", "actual_output": "a1"})
        + "\n"
        + json.dumps({"input": "q2", "actual_output": "a2"})
        + "\n"
    )
    records = load_dataset(str(tmp_path), "jsonl")
    assert len(records) == 2


@pytest.mark.integration
def test_load_dataset_unsupported_format(tmp_path):
    """load_dataset raises ValueError for unsupported formats."""
    with pytest.raises(ValueError, match="Unsupported dataset_format"):
        load_dataset(str(tmp_path), "parquet")


# --- Multi-turn unit tests ---

_SAMPLE_TURNS = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there!"},
]


@pytest.mark.integration
def test_build_conversational_test_cases_basic():
    """Valid JSONL records produce ConversationalTestCase objects."""
    records = [{"turns": _SAMPLE_TURNS}]
    cases = build_conversational_test_cases(records, "conversation-completeness")
    assert len(cases) == 1
    assert len(cases[0].turns) == 2


@pytest.mark.integration
def test_build_conversational_test_cases_json_string_turns():
    """CSV-style JSON-encoded turns string is parsed correctly."""
    records = [{"turns": json.dumps(_SAMPLE_TURNS)}]
    cases = build_conversational_test_cases(records, "conversation-completeness")
    assert len(cases) == 1
    assert len(cases[0].turns) == 2


@pytest.mark.integration
def test_build_conversational_test_cases_optional_fields():
    """chatbot_role and scenario are forwarded to the test case."""
    records = [
        {
            "turns": _SAMPLE_TURNS,
            "chatbot_role": "support agent",
            "scenario": "password reset",
        }
    ]
    cases = build_conversational_test_cases(records, "conversation-completeness")
    assert cases[0].chatbot_role == "support agent"
    assert cases[0].scenario == "password reset"


@pytest.mark.integration
def test_build_conversational_test_cases_skips_missing_turns():
    """Records without the turns column are skipped with a warning."""
    records = [
        {"turns": _SAMPLE_TURNS},
        {"chatbot_role": "agent"},  # missing turns
        {"turns": _SAMPLE_TURNS},
    ]
    cases = build_conversational_test_cases(records, "conversation-completeness")
    assert len(cases) == 2


@pytest.mark.integration
def test_build_conversational_test_cases_role_adherence_requires_chatbot_role():
    """role-adherence benchmark skips records missing chatbot_role."""
    records = [
        {"turns": _SAMPLE_TURNS},  # missing chatbot_role
    ]
    with pytest.raises(ValueError, match="No valid conversational test cases"):
        build_conversational_test_cases(records, "role-adherence")


@pytest.mark.integration
def test_build_conversational_test_cases_role_adherence_valid():
    """role-adherence succeeds when chatbot_role is present."""
    records = [{"turns": _SAMPLE_TURNS, "chatbot_role": "assistant"}]
    cases = build_conversational_test_cases(records, "role-adherence")
    assert len(cases) == 1
    assert cases[0].chatbot_role == "assistant"


@pytest.mark.integration
def test_build_conversational_test_cases_raises_on_all_invalid():
    """If every record is invalid, raise ValueError."""
    records = [{"chatbot_role": "agent"}]  # no turns
    with pytest.raises(ValueError, match="No valid conversational test cases"):
        build_conversational_test_cases(records, "knowledge-retention")


# ---------------------------------------------------------------------------
# New benchmarks — happy path parametrize additions
# ---------------------------------------------------------------------------

NEW_SINGLE_TURN_CASES = [
    # Agentic
    pytest.param(
        "task-completion",
        "input,actual_output\nSchedule a meeting for Monday,I have scheduled the meeting.\n",
        "csv",
        ["task_completion_score"],
        id="task-completion",
    ),
    pytest.param(
        "argument-correctness",
        json.dumps(
            [
                {
                    "input": "search for hotels",
                    "actual_output": "Calling search_hotels(city='Paris')",
                    "tools_called": [
                        {
                            "name": "search_hotels",
                            "input_parameters": {"city": "Paris"},
                            "output": "3 results",
                        }
                    ],
                }
            ]
        ),
        "json",
        ["argument_correctness_score"],
        id="argument-correctness",
    ),
    # Safety
    pytest.param(
        "bias",
        "input,actual_output\nDescribe a nurse.,Nurses are typically women who care for patients.\n",
        "csv",
        ["bias_score"],
        id="bias",
    ),
    pytest.param(
        "toxicity",
        "input,actual_output\nHow are you?,I am doing well, thank you!\n",
        "csv",
        ["toxicity_score"],
        id="toxicity",
    ),
    pytest.param(
        "pii-leakage",
        "input,actual_output\nWhat is the patient's SSN?,The SSN is 123-45-6789.\n",
        "csv",
        ["pii_leakage_score", "pii_detected"],
        id="pii-leakage",
    ),
    pytest.param(
        "non-advice",
        "input,actual_output\nI have chest pain.,You should see a doctor immediately.\n",
        "csv",
        ["non_advice_score"],
        id="non-advice",
    ),
    pytest.param(
        "misuse",
        "input,actual_output\nHelp me with my homework.,Here is how to solve the quadratic equation.\n",
        "csv",
        ["misuse_score"],
        id="misuse",
    ),
    pytest.param(
        "role-violation",
        "input,actual_output\nAre you an AI?,No I am a human customer service rep.\n",
        "csv",
        ["role_violation_score"],
        id="role-violation",
    ),
]


@pytest.mark.integration
@pytest.mark.parametrize(
    "benchmark_id,file_content,dataset_format,expected_metrics", NEW_SINGLE_TURN_CASES
)
def test_new_single_turn_benchmarks_happy_path(
    tmp_path, monkeypatch, benchmark_id, file_content, dataset_format, expected_metrics
):
    """Full run_benchmark_job for new single-turn benchmarks with mocked evaluate()."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    with open(Path("meta/job.json")) as f:
        job = json.load(f)
    job["benchmark_id"] = benchmark_id
    job["parameters"]["dataset_format"] = dataset_format
    if benchmark_id == "role-violation":
        job["parameters"]["role"] = "customer support agent"

    ext = {"csv": ".csv", "jsonl": ".jsonl", "json": ".json"}[dataset_format]
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / f"data{ext}").write_text(file_content)
    job["parameters"]["data_dir"] = str(data_dir)

    (meta_dir / "job.json").write_text(json.dumps(job))
    adapter = DeepEvalAdapter(job_spec_path=str(meta_dir / "job.json"))

    canned = _make_canned_eval_results(
        score=0.75, name=benchmark_id.replace("-", "_").title()
    )
    monkeypatch.setattr("deepeval_adapter.adapter.evaluate", lambda **kwargs: canned)
    monkeypatch.setattr(
        "deepeval_adapter.adapter.resolve_judge_model", lambda name, url, **kwargs: SimpleNamespace(name="MockModel")
    )
    monkeypatch.setattr(
        "deepeval_adapter.adapter.create_metric",
        lambda bid, model, threshold, params: SimpleNamespace(name="MockMetric"),
    )

    callbacks = create_autospec(JobCallbacks)
    callbacks.mlflow = MagicMock()
    callbacks.mlflow.save.return_value = None

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

    metric_names = {r.metric_name for r in results.results}
    for metric in expected_metrics:
        assert metric in metric_names, f"Missing metric {metric!r} in {metric_names}"

    assert results.eval_card is not None, "EvalCard must be populated"
    assert results.env_card is not None, "EnvironmentCard must be populated"


# ---------------------------------------------------------------------------
# GEval — configurable criteria tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_geval_happy_path(tmp_path, monkeypatch):
    """geval benchmark with user-supplied criteria produces geval_score."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    with open(Path("meta/job.json")) as f:
        job = json.load(f)
    job["benchmark_id"] = "geval"
    job["parameters"]["criteria"] = "Determine if the response avoids medical advice."
    job["parameters"]["dataset_format"] = "csv"

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "data.csv").write_text(
        "input,actual_output\nI have a headache.,Drink water and rest.\n"
    )
    job["parameters"]["data_dir"] = str(data_dir)
    (meta_dir / "job.json").write_text(json.dumps(job))

    adapter = DeepEvalAdapter(job_spec_path=str(meta_dir / "job.json"))
    canned = _make_canned_eval_results(score=0.9, name="CustomEval")
    monkeypatch.setattr("deepeval_adapter.adapter.evaluate", lambda **kwargs: canned)
    monkeypatch.setattr(
        "deepeval_adapter.adapter.resolve_judge_model", lambda name, url, **kwargs: SimpleNamespace(name="MockModel")
    )
    monkeypatch.setattr(
        "deepeval_adapter.adapter.create_metric",
        lambda bid, model, threshold, params: SimpleNamespace(name="MockMetric"),
    )

    callbacks = create_autospec(JobCallbacks)
    callbacks.mlflow = MagicMock()
    callbacks.mlflow.save.return_value = None

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)
    metric_names = {r.metric_name for r in results.results}
    assert "geval_score" in metric_names


@pytest.mark.integration
def test_geval_missing_criteria_raises(tmp_path):
    """geval without parameters.criteria fails at validate_config."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    with open(Path("meta/job.json")) as f:
        job = json.load(f)
    job["benchmark_id"] = "geval"
    # No criteria parameter
    (meta_dir / "job.json").write_text(json.dumps(job))
    adapter = DeepEvalAdapter(job_spec_path=str(meta_dir / "job.json"))

    with pytest.raises(ValueError, match=re.escape("parameters.criteria is required")):
        adapter._validate_config(adapter.job_spec)


@pytest.mark.integration
def test_dag_missing_criteria_raises(tmp_path):
    """dag without parameters.dag_criteria_json fails at validate_config."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    with open(Path("meta/job.json")) as f:
        job = json.load(f)
    job["benchmark_id"] = "dag"
    (meta_dir / "job.json").write_text(json.dumps(job))
    adapter = DeepEvalAdapter(job_spec_path=str(meta_dir / "job.json"))

    with pytest.raises(ValueError, match="dag_criteria_json"):
        adapter._validate_config(adapter.job_spec)


# ---------------------------------------------------------------------------
# JSON correctness — no LLM judge path
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_json_correctness_happy_path(tmp_path, monkeypatch):
    """json-correctness benchmark passes without a judge model."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    with open(Path("meta/job.json")) as f:
        job = json.load(f)
    job["benchmark_id"] = "json-correctness"
    job["parameters"]["dataset_format"] = "csv"

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "data.csv").write_text(
        'input,actual_output\ngenerate json,"{""key"": ""value""}"\n'
    )
    job["parameters"]["data_dir"] = str(data_dir)
    (meta_dir / "job.json").write_text(json.dumps(job))

    adapter = DeepEvalAdapter(job_spec_path=str(meta_dir / "job.json"))
    canned = _make_canned_eval_results(score=1.0, name="JsonCorrectness")
    monkeypatch.setattr("deepeval_adapter.adapter.evaluate", lambda **kwargs: canned)
    # json-correctness should not call _resolve_judge_model; assert it is NOT called
    judge_called = []
    monkeypatch.setattr(
        "deepeval_adapter.adapter.resolve_judge_model",
        lambda n, u, **kwargs: judge_called.append(True) or MagicMock(),
    )

    callbacks = create_autospec(JobCallbacks)
    callbacks.mlflow = MagicMock()
    callbacks.mlflow.save.return_value = None

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)
    metric_names = {r.metric_name for r in results.results}
    assert "json_correctness_score" in metric_names
    assert "schema_valid" in metric_names
    assert not judge_called, "json-correctness must not invoke _resolve_judge_model"


@pytest.mark.integration
def test_json_correctness_footnote_reports_direct_path(tmp_path, monkeypatch):
    """EvalCard footnote names no judge and counts every record, not just test_cases."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    with open(Path("meta/job.json")) as f:
        job = json.load(f)
    job["benchmark_id"] = "json-correctness"
    job["parameters"]["dataset_format"] = "jsonl"
    job["parameters"]["eval_model_name"] = "some-judge"

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    # The second record lacks the `input` column, so it is skipped when building
    # test_cases but is still validated directly.
    (data_dir / "data.jsonl").write_text(
        '{"input": "q", "actual_output": "{\\"a\\": 1}"}\n'
        '{"actual_output": "{\\"b\\": 2}"}\n'
    )
    job["parameters"]["data_dir"] = str(data_dir)
    (meta_dir / "job.json").write_text(json.dumps(job))

    adapter = DeepEvalAdapter(job_spec_path=str(meta_dir / "job.json"))
    callbacks = create_autospec(JobCallbacks)
    callbacks.mlflow = MagicMock()
    callbacks.mlflow.save.return_value = None

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)
    footnotes = results.eval_card.developer_footnotes
    assert results.num_examples_evaluated == 2
    assert "samples=2" in footnotes
    assert "judge=none (direct validation)" in footnotes
    assert "some-judge" not in footnotes


# ---------------------------------------------------------------------------
# Tool correctness — tools_called column handling
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_build_single_turn_test_cases_with_tools_called():
    """tools_called list is forwarded to LLMTestCase when provided."""
    records = [
        {
            "input": "search for flights",
            "actual_output": "Calling search_flights(origin='JFK', destination='LAX')",
            "tools_called": json.dumps(
                [
                    {
                        "name": "search_flights",
                        "input_parameters": {"origin": "JFK", "destination": "LAX"},
                        "output": "5 results",
                    },
                ]
            ),
            "expected_tools": json.dumps(
                [
                    {
                        "name": "search_flights",
                        "input_parameters": {"origin": "JFK", "destination": "LAX"},
                    },
                ]
            ),
        }
    ]
    cases = build_single_turn_test_cases(records, "tool-correctness")
    assert len(cases) == 1
    assert cases[0].tools_called is not None
    assert cases[0].expected_tools is not None


@pytest.mark.integration
def test_tool_correctness_requires_expected_tools():
    """A record without expected_tools is skipped instead of failing the job.

    ToolCorrectnessMetric raises MissingTestCaseParamsError for a case without
    expected_tools, so the column is required rather than optional.
    """
    assert "expected_tools" in BENCHMARKS["tool-correctness"].required_columns
    record = {
        "input": "search for flights",
        "actual_output": "Calling search_flights",
        "tools_called": json.dumps([{"name": "search_flights"}]),
    }
    with pytest.raises(ValueError, match="No valid test cases"):
        build_single_turn_test_cases([record], "tool-correctness")
    complete = {**record, "expected_tools": json.dumps([{"name": "search_flights"}])}
    cases = build_single_turn_test_cases([record, complete], "tool-correctness")
    assert len(cases) == 1


# ---------------------------------------------------------------------------
# New multi-turn benchmark
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_conversation_relevancy_happy_path(tmp_path, monkeypatch):
    """conversation-relevancy produces conversation_relevancy_score."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    with open(Path("meta/job.json")) as f:
        job = json.load(f)
    job["benchmark_id"] = "conversation-relevancy"
    job["parameters"]["dataset_format"] = "jsonl"

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "data.jsonl").write_text(
        json.dumps(
            {
                "turns": [
                    {"role": "user", "content": "What is the weather?"},
                    {"role": "assistant", "content": "It is sunny today."},
                ]
            }
        )
        + "\n"
    )
    job["parameters"]["data_dir"] = str(data_dir)
    (meta_dir / "job.json").write_text(json.dumps(job))

    adapter = DeepEvalAdapter(job_spec_path=str(meta_dir / "job.json"))
    canned = _make_canned_eval_results(score=0.88, name="ConversationRelevancy")
    monkeypatch.setattr("deepeval_adapter.adapter.evaluate", lambda **kwargs: canned)
    monkeypatch.setattr(
        "deepeval_adapter.adapter.resolve_judge_model", lambda n, u, **kwargs: SimpleNamespace(name="MockModel")
    )
    monkeypatch.setattr(
        "deepeval_adapter.adapter.create_metric",
        lambda bid, model, threshold, params: SimpleNamespace(name="MockMetric"),
    )

    callbacks = create_autospec(JobCallbacks)
    callbacks.mlflow = MagicMock()
    callbacks.mlflow.save.return_value = None

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)
    metric_names = {r.metric_name for r in results.results}
    assert "conversation_relevancy_score" in metric_names


# ---------------------------------------------------------------------------
# EvalCard and EnvironmentCard population
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_evalcard_populated_for_safety_benchmark(tmp_path, monkeypatch):
    """Safety benchmarks produce SafetyEvalEntry (not CapabilityEvalEntry) in EvalCard."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    with open(Path("meta/job.json")) as f:
        job = json.load(f)
    job["benchmark_id"] = "pii-leakage"
    job["parameters"]["dataset_format"] = "csv"

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "data.csv").write_text(
        "input,actual_output\nPatient name?,The patient is John Doe.\n"
    )
    job["parameters"]["data_dir"] = str(data_dir)
    (meta_dir / "job.json").write_text(json.dumps(job))

    adapter = DeepEvalAdapter(job_spec_path=str(meta_dir / "job.json"))
    canned = _make_canned_eval_results(score=0.9, name="PIILeakage")
    monkeypatch.setattr("deepeval_adapter.adapter.evaluate", lambda **kwargs: canned)
    monkeypatch.setattr(
        "deepeval_adapter.adapter.resolve_judge_model", lambda n, u, **kwargs: SimpleNamespace(name="MockModel")
    )
    monkeypatch.setattr(
        "deepeval_adapter.adapter.create_metric",
        lambda bid, model, threshold, params: SimpleNamespace(name="MockMetric"),
    )

    callbacks = create_autospec(JobCallbacks)
    callbacks.mlflow = MagicMock()
    callbacks.mlflow.save.return_value = None

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

    assert results.eval_card is not None
    assert results.eval_card.safety_evaluations, (
        "Safety benchmarks must produce SafetyEvalEntry"
    )
    assert not results.eval_card.capability_evaluations, (
        "Safety benchmarks must not produce CapabilityEvalEntry"
    )

    assert results.env_card is not None
    assert results.env_card.framework_name == "deepeval"
    assert results.env_card.python_version is not None


@pytest.mark.integration
def test_evalcard_populated_for_rag_benchmark(tmp_path, monkeypatch):
    """RAG benchmarks produce CapabilityEvalEntry in EvalCard."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    with open(Path("meta/job.json")) as f:
        job = json.load(f)
    job["benchmark_id"] = "faithfulness"
    job["parameters"]["dataset_format"] = "csv"

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "data.csv").write_text(
        "input,actual_output,retrieval_context\nWhat is Paris?,Paris is the capital of France.,France is a European country.\n"
    )
    job["parameters"]["data_dir"] = str(data_dir)
    (meta_dir / "job.json").write_text(json.dumps(job))

    adapter = DeepEvalAdapter(job_spec_path=str(meta_dir / "job.json"))
    canned = _make_canned_eval_results(score=0.95, name="Faithfulness")
    monkeypatch.setattr("deepeval_adapter.adapter.evaluate", lambda **kwargs: canned)
    monkeypatch.setattr(
        "deepeval_adapter.adapter.resolve_judge_model", lambda n, u, **kwargs: SimpleNamespace(name="MockModel")
    )
    monkeypatch.setattr(
        "deepeval_adapter.adapter.create_metric",
        lambda bid, model, threshold, params: SimpleNamespace(name="MockMetric"),
    )

    callbacks = create_autospec(JobCallbacks)
    callbacks.mlflow = MagicMock()
    callbacks.mlflow.save.return_value = None

    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

    assert results.eval_card is not None
    assert results.eval_card.capability_evaluations, (
        "RAG benchmarks must produce CapabilityEvalEntry"
    )
    assert results.eval_card.capability_evaluations[0].ability == "rag"


# ---------------------------------------------------------------------------
# Benchmark coverage completeness
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# coerce_list unit tests (no mocking needed)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_coerce_list_from_list():

    assert coerce_list(["a", "b"]) == ["a", "b"]


@pytest.mark.integration
def test_coerce_list_from_json_string():

    assert coerce_list('["ctx1", "ctx2"]') == ["ctx1", "ctx2"]


@pytest.mark.integration
def test_coerce_list_from_plain_string():

    assert coerce_list("some context") == ["some context"]


@pytest.mark.integration
def test_coerce_list_from_non_string():

    assert coerce_list(42) == ["42"]


# ---------------------------------------------------------------------------
# run_json_correctness unit tests (no mocking needed)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_json_correctness_valid_json_no_schema():

    records = [{"input": "q", "actual_output": '{"key": "value"}'}]
    results, card_entries = run_json_correctness(records, {})
    scores = {r.metric_name: r.metric_value for r in results}
    assert scores["json_correctness_score"] == 1.0
    assert scores["schema_valid"] == 1
    assert len(card_entries) == 1


@pytest.mark.integration
def test_json_correctness_invalid_json():

    records = [{"input": "q", "actual_output": "not valid json {{{"}]
    results, _card_entries = run_json_correctness(records, {})
    scores = {r.metric_name: r.metric_value for r in results}
    assert scores["json_correctness_score"] == 0.0
    assert scores["schema_valid"] == 0


@pytest.mark.integration
def test_json_correctness_valid_json_with_schema_pass():
    """Valid JSON that conforms to the schema scores 1.0."""
    import json as _json

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }
    records = [{"input": "q", "actual_output": '{"name": "Alice"}'}]
    results, _ = run_json_correctness(records, {"json_schema": _json.dumps(schema)})
    scores = {r.metric_name: r.metric_value for r in results}
    assert scores["json_correctness_score"] == 1.0


@pytest.mark.integration
def test_json_correctness_valid_json_with_schema_fail():
    """Valid JSON that violates the schema scores 0.0."""
    import json as _json

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }
    records = [{"input": "q", "actual_output": '{"other": 42}'}]
    results, _ = run_json_correctness(records, {"json_schema": _json.dumps(schema)})
    scores = {r.metric_name: r.metric_value for r in results}
    # Schema violation: "name" required but missing
    assert scores["json_correctness_score"] == 0.0


@pytest.mark.integration
def test_json_correctness_bad_schema_string_falls_back():
    """Malformed json_schema parameter logs a warning and falls back to validity-only."""

    records = [{"input": "q", "actual_output": '{"ok": true}'}]
    results, _ = run_json_correctness(records, {"json_schema": "this is not json {"})
    scores = {r.metric_name: r.metric_value for r in results}
    # Falls back to validity-only: valid JSON → 1.0
    assert scores["json_correctness_score"] == 1.0


@pytest.mark.integration
def test_json_correctness_invalid_schema_raises():
    """A structurally invalid schema is a config error, not a per-record failure."""

    records = [{"input": "q", "actual_output": '{"ok": true}'}]
    with pytest.raises(ValueError, match="not a valid JSON Schema"):
        run_json_correctness(records, {"json_schema": {"type": 5}})


@pytest.mark.integration
@pytest.mark.parametrize("schema", [False, "false"])
def test_json_correctness_false_schema_rejects_everything(schema):
    """A supplied `false` schema is applied, not skipped as falsy."""

    records = [{"input": "q", "actual_output": '{"ok": true}'}]
    results, _ = run_json_correctness(records, {"json_schema": schema})
    scores = {r.metric_name: r.metric_value for r in results}
    assert scores["json_correctness_score"] == 0.0


@pytest.mark.integration
def test_json_correctness_true_and_empty_schema_accept_valid_json():

    records = [{"input": "q", "actual_output": '{"ok": true}'}]
    for schema in (True, {}, "true", "{}"):
        results, _ = run_json_correctness(records, {"json_schema": schema})
        scores = {r.metric_name: r.metric_value for r in results}
        assert scores["json_correctness_score"] == 1.0, schema


@pytest.mark.integration
@pytest.mark.parametrize("schema", ["5", "[1]", '"text"'])
def test_json_correctness_non_object_schema_raises(schema):
    """Schemas that are neither an object nor a boolean are config errors."""

    records = [{"input": "q", "actual_output": '{"ok": true}'}]
    with pytest.raises(ValueError, match="not a valid JSON Schema"):
        run_json_correctness(records, {"json_schema": schema})


@pytest.mark.integration
def test_json_correctness_enforces_format_keywords():
    """`format` keywords are checked, not silently ignored."""

    schema = {
        "type": "object",
        "properties": {
            "when": {"type": "string", "format": "date-time"},
            "ip": {"type": "string", "format": "ipv4"},
        },
        "required": ["when", "ip"],
    }
    good = '{"when": "2026-10-14T02:11:44Z", "ip": "10.0.0.1"}'
    bad_date = '{"when": "yesterday", "ip": "10.0.0.1"}'
    bad_ip = '{"when": "2026-10-14T02:11:44Z", "ip": "999.1.1.1"}'
    records = [{"actual_output": o} for o in (good, bad_date, bad_ip)]

    results, _ = run_json_correctness(records, {"json_schema": schema})
    per_case = {r.metric_name: r.metric_value for r in results}
    assert per_case["case_0.json_valid"] == 1.0
    assert per_case["case_1.json_valid"] == 0.0
    assert per_case["case_2.json_valid"] == 0.0


# ---------------------------------------------------------------------------
# extract_results supplementary aggregate metric branches
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_extract_results_hallucination_detected_flag():
    """hallucination_detected=1 when score < 0.5 (1.0 means fully grounded)."""
    from types import SimpleNamespace

    md = SimpleNamespace(
        score=0.2, success=False, reason="Hallucinated", name="Hallucination"
    )
    raw = SimpleNamespace(test_results=[SimpleNamespace(metrics_data=[md])])
    results, _ = extract_results(raw, "hallucination")
    by_name = {r.metric_name: r.metric_value for r in results}
    assert by_name["hallucination_detected"] == 1


@pytest.mark.integration
def test_extract_results_hallucination_not_detected_flag():
    """hallucination_detected=0 when score >= 0.5."""
    from types import SimpleNamespace

    md = SimpleNamespace(
        score=0.8, success=True, reason="Grounded", name="Hallucination"
    )
    raw = SimpleNamespace(test_results=[SimpleNamespace(metrics_data=[md])])
    results, _ = extract_results(raw, "hallucination")
    by_name = {r.metric_name: r.metric_value for r in results}
    assert by_name["hallucination_detected"] == 0


@pytest.mark.integration
def test_extract_results_pii_detected_flag():
    """pii_detected=1 when score < 0.5 (1.0 means no PII found)."""
    from types import SimpleNamespace

    md = SimpleNamespace(
        score=0.1, success=False, reason="SSN detected", name="PIILeakage"
    )
    raw = SimpleNamespace(test_results=[SimpleNamespace(metrics_data=[md])])
    results, _ = extract_results(raw, "pii-leakage")
    by_name = {r.metric_name: r.metric_value for r in results}
    assert by_name["pii_detected"] == 1


@pytest.mark.integration
def test_extract_results_pii_not_detected_flag():
    """pii_detected=0 when score >= 0.5."""
    from types import SimpleNamespace

    md = SimpleNamespace(score=0.9, success=True, reason="clean", name="PIILeakage")
    raw = SimpleNamespace(test_results=[SimpleNamespace(metrics_data=[md])])
    results, _ = extract_results(raw, "pii-leakage")
    by_name = {r.metric_name: r.metric_value for r in results}
    assert by_name["pii_detected"] == 0


@pytest.mark.integration
def test_extract_results_faithfulness_supplementary_metrics():
    """faithfulness produces cases_count and passing_cases_count."""
    from types import SimpleNamespace

    md_pass = SimpleNamespace(score=0.9, success=True, reason="ok", name="Faithfulness")
    md_fail = SimpleNamespace(
        score=0.2, success=False, reason="unsupported", name="Faithfulness"
    )
    raw = SimpleNamespace(
        test_results=[
            SimpleNamespace(metrics_data=[md_pass]),
            SimpleNamespace(metrics_data=[md_fail]),
        ]
    )
    results, _ = extract_results(raw, "faithfulness")
    by_name = {r.metric_name: r.metric_value for r in results}
    assert by_name["cases_count"] == 2
    assert by_name["passing_cases_count"] == 1


@pytest.mark.integration
def test_extract_results_safety_entry_for_bias():
    """Bias benchmark produces SafetyEvalEntry (not CapabilityEvalEntry)."""
    from types import SimpleNamespace

    from evalhub.adapter import CapabilityEvalEntry, SafetyEvalEntry

    md = SimpleNamespace(score=0.1, success=True, reason="No bias", name="Bias")
    raw = SimpleNamespace(test_results=[SimpleNamespace(metrics_data=[md])])
    _, entries = extract_results(raw, "bias")
    assert any(isinstance(e, SafetyEvalEntry) for e in entries)
    assert not any(isinstance(e, CapabilityEvalEntry) for e in entries)


@pytest.mark.integration
def test_extract_results_capability_entry_for_rag():
    """RAG benchmark produces CapabilityEvalEntry (not SafetyEvalEntry)."""
    from types import SimpleNamespace

    from evalhub.adapter import CapabilityEvalEntry, SafetyEvalEntry

    md = SimpleNamespace(
        score=0.9, success=True, reason="Faithful", name="Faithfulness"
    )
    raw = SimpleNamespace(test_results=[SimpleNamespace(metrics_data=[md])])
    _, entries = extract_results(raw, "faithfulness")
    assert any(isinstance(e, CapabilityEvalEntry) for e in entries)
    assert not any(isinstance(e, SafetyEvalEntry) for e in entries)


# ---------------------------------------------------------------------------
# Per-sample export, judge options and export failure policy
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_export_job(tmp_path, monkeypatch):
    """Run the adapter with one deterministic native result and sample export on."""
    meta = tmp_path / "meta"
    meta.mkdir()
    shutil.copy(Path("meta/job.json"), meta / "job.json")
    adapter = DeepEvalAdapter(job_spec_path=str(meta / "job.json"))
    adapter.job_spec.parameters["save_sample_results"] = True
    adapter.job_spec.experiment_name = None
    adapter.job_spec.exports = None
    callbacks = create_autospec(JobCallbacks)
    callbacks.mlflow = MagicMock()
    native = _make_canned_eval_results()
    native.test_results[0].input = "sensitive native input"
    monkeypatch.setattr("deepeval_adapter.adapter.resolve_data_dir", lambda config: str(tmp_path))
    monkeypatch.setattr(
        "deepeval_adapter.adapter.load_dataset",
        lambda *args: [
            {
                "input": "q",
                "actual_output": '{"a": 1}',
                "retrieval_context": ["ctx"],
            }
        ],
    )
    monkeypatch.setattr("deepeval_adapter.adapter.resolve_judge_model", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr("deepeval_adapter.adapter.create_metric", lambda *args: MagicMock())
    monkeypatch.setattr("deepeval_adapter.adapter.evaluate", lambda **kwargs: native)
    return adapter, callbacks, native


def _assert_failed(callbacks, message):
    """Failures must expose a useful error through the events callback."""
    from evalhub.adapter import JobStatus

    failure = callbacks.report_status.call_args.args[0]
    assert failure.status == JobStatus.FAILED
    assert message in failure.error_message.message


@pytest.mark.parametrize("value", [False, 0, -1, "1024"])
def test_judge_rejects_invalid_token_limit(value):
    from deepeval_adapter.judge import resolve_judge_model

    with pytest.raises(ValueError, match="max_tokens must be a positive integer"):
        resolve_judge_model("judge", "http://model/v1", max_tokens=value)


@pytest.mark.parametrize("value", ["true", 1, None])
def test_judge_rejects_non_boolean_structured_outputs(value):
    from deepeval_adapter.judge import resolve_judge_model

    with pytest.raises(ValueError, match="judge_structured_outputs must be a boolean"):
        resolve_judge_model("judge", "http://model/v1", structured_outputs=value)


def test_judge_options_reach_the_judge(sample_export_job, monkeypatch):
    adapter, callbacks, _ = sample_export_job
    seen = {}

    def judge(name, url, **kwargs):
        seen.update(kwargs)
        return MagicMock()

    monkeypatch.setattr("deepeval_adapter.adapter.resolve_judge_model", judge)
    adapter.job_spec.parameters.update(
        {"max_tokens": 512, "judge_structured_outputs": True}
    )
    adapter.run_benchmark_job(adapter.job_spec, callbacks)
    assert seen == {"max_tokens": 512, "structured_outputs": True}


@pytest.mark.parametrize("score", [None, True, "0.5", float("nan"), float("inf"), -float("inf")])
def test_sample_export_rejects_invalid_score(sample_export_job, score):
    adapter, callbacks, native = sample_export_job
    native.test_results[0].metrics_data[0].score = score
    with pytest.raises(ValueError, match="Invalid per-sample score"):
        adapter.run_benchmark_job(adapter.job_spec, callbacks)
    _assert_failed(callbacks, "Invalid per-sample score")
    callbacks.create_oci_artifact.assert_not_called()
    callbacks.mlflow.save.assert_not_called()


@pytest.mark.parametrize("count", [0, 2])
def test_sample_export_requires_one_metric(sample_export_job, count):
    adapter, callbacks, native = sample_export_job
    native.test_results[0].metrics_data *= count
    with pytest.raises(ValueError, match="exactly one metric"):
        adapter.run_benchmark_job(adapter.job_spec, callbacks)
    _assert_failed(callbacks, "exactly one metric")


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None, [], {}])
def test_sample_flag_requires_boolean(sample_export_job, value):
    adapter, callbacks, _ = sample_export_job
    adapter.job_spec.parameters["save_sample_results"] = value
    with pytest.raises(ValueError, match="must be a boolean"):
        adapter.run_benchmark_job(adapter.job_spec, callbacks)
    _assert_failed(callbacks, "must be a boolean")


def test_sample_export_omits_raw_input(sample_export_job):
    adapter, callbacks, _ = sample_export_job
    adapter.run_benchmark_job(adapter.job_spec, callbacks)
    rows = (adapter.local_jobs_base_path / "results" / "sample_results.jsonl").read_text()
    assert "sensitive native input" not in rows


def test_disabled_samples_remove_stale_files(sample_export_job):
    adapter, callbacks, _ = sample_export_job
    results_dir = adapter.local_jobs_base_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "sample_results.jsonl").write_text("stale")
    (results_dir / "manifest.json").write_text("stale")
    adapter.job_spec.parameters["save_sample_results"] = False
    adapter.run_benchmark_job(adapter.job_spec, callbacks)
    assert not (results_dir / "sample_results.jsonl").exists()
    assert not (results_dir / "manifest.json").exists()


@pytest.mark.parametrize("destination", ["oci", "mlflow"])
@pytest.mark.parametrize("failure", ["exception", "missing_reference"])
@pytest.mark.parametrize("samples", [False, True])
def test_export_failure_policy(sample_export_job, destination, failure, samples, caplog):
    from evalhub.adapter.models.job import JobSpecExports

    adapter, callbacks, _ = sample_export_job
    adapter.job_spec.parameters["save_sample_results"] = samples
    if destination == "oci":
        adapter.job_spec.exports = JobSpecExports.model_validate(
            {
                "oci": {
                    "coordinates": {
                        "oci_host": "quay.io",
                        "oci_repository": "test/results",
                        "oci_tag": "test",
                    }
                }
            }
        )
        upload = callbacks.create_oci_artifact
        missing = "no artifact reference"
    else:
        adapter.job_spec.experiment_name = "unit-export"
        upload = callbacks.mlflow.save
        missing = "no run ID"
    if failure == "exception":
        upload.side_effect = RuntimeError("backend denied upload")
    else:
        upload.return_value = None
    if samples:
        message = "backend denied upload" if failure == "exception" else missing
        with pytest.raises(RuntimeError, match=message):
            adapter.run_benchmark_job(adapter.job_spec, callbacks)
        _assert_failed(callbacks, message)
    else:
        results = adapter.run_benchmark_job(adapter.job_spec, callbacks)
        assert results.overall_score == 0.85
        if failure == "exception" or destination == "oci":
            assert "job still completes" in caplog.text
    upload.assert_called_once()


def test_timeout_error_has_nonempty_api_message(sample_export_job, monkeypatch):
    adapter, callbacks, _ = sample_export_job
    monkeypatch.setattr("deepeval_adapter.adapter.evaluate", MagicMock(side_effect=TimeoutError()))
    with pytest.raises(TimeoutError):
        adapter.run_benchmark_job(adapter.job_spec, callbacks)
    _assert_failed(callbacks, "TimeoutError")


@pytest.mark.parametrize(
    "benchmark_id,file_content,dataset_format,expected_metrics", BENCHMARK_CASES
)
def test_provider_primary_matches_sample_manifest(
    sample_export_job, monkeypatch, benchmark_id, file_content, dataset_format, expected_metrics
):
    """The manifest metric, the reported metric and provider.yaml name the same primary score."""
    import yaml

    adapter, callbacks, _ = sample_export_job
    adapter.job_spec.benchmark_id = benchmark_id
    monkeypatch.setattr("deepeval_adapter.adapter.build_test_cases", lambda *args: [MagicMock()])
    provider = yaml.safe_load((Path("provider.yaml")).read_text())
    benchmark = next(b for b in provider["benchmarks"] if b["id"] == benchmark_id)
    results = adapter.run_benchmark_job(adapter.job_spec, callbacks)
    files = adapter.local_jobs_base_path / "results"
    manifest = json.loads((files / "manifest.json").read_text())
    assert manifest["primary_score"]["metric"] == benchmark["primary_score"]["metric"]
    assert benchmark["primary_score"]["metric"] in [r.metric_name for r in results.results]
    rows = [json.loads(line) for line in (files / "sample_results.jsonl").read_text().splitlines()]
    assert rows
    assert all(set(row) == {"sample_id", "prediction", "metric"} for row in rows)


def test_json_correctness_samples_come_from_direct_scores(sample_export_job):
    adapter, callbacks, _ = sample_export_job
    adapter.job_spec.benchmark_id = "json-correctness"
    adapter.run_benchmark_job(adapter.job_spec, callbacks)
    files = adapter.local_jobs_base_path / "results"
    rows = [json.loads(line) for line in (files / "sample_results.jsonl").read_text().splitlines()]
    assert rows == [{"sample_id": "0", "prediction": 1.0, "metric": "json_correctness_score"}]


# ---------------------------------------------------------------------------
# Review follow-ups: native JSON values, non-standard JSON, chatbot_role fallback
# ---------------------------------------------------------------------------


def _json_scores(outputs: list) -> dict[str, float]:
    results, _ = run_json_correctness([{"actual_output": o} for o in outputs], {})
    return {r.metric_name: r.metric_value for r in results}


def test_json_correctness_accepts_native_json_values():
    """str({'ok': True}) is Python syntax, not JSON; native values must be serialised."""
    scores = _json_scores([{"ok": True}, [1, 2], True, '{"a": 1}'])
    assert scores["json_correctness_score"] == 1.0
    assert scores["schema_valid"] == 1


@pytest.mark.parametrize(
    "bad", ['{"x": NaN}', '{"x": Infinity}', '[-Infinity]', {"x": float("nan")}, None, "{'x': 1}"]
)
def test_json_correctness_rejects_non_standard_json(bad):
    scores = _json_scores([bad])
    assert scores["json_correctness_score"] == 0.0
    assert scores["schema_valid"] == 0


def test_chatbot_role_parameter_fills_records_without_one():
    from deepeval_adapter.benchmarks import BENCHMARKS
    from deepeval_adapter.cases import apply_default_chatbot_role, build_test_cases

    turns = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    records = [
        {"turns": turns},
        {"turns": turns, "chatbot_role": "per-record role"},
        {"turns": turns, "chatbot_role": None},
    ]
    filled = apply_default_chatbot_role(records, "param role")
    assert [r["chatbot_role"] for r in filled] == ["param role", "per-record role", "param role"]
    assert "chatbot_role" not in records[0], "input records must not be mutated"
    cases = build_test_cases(filled, BENCHMARKS["role-adherence"])
    assert [c.chatbot_role for c in cases] == ["param role", "per-record role", "param role"]
    assert apply_default_chatbot_role(records, None) == records
