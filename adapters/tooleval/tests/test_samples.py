"""Per-task export and staged data regressions."""

import json
from unittest.mock import MagicMock

import main
import pytest
from evalhub.adapter import OCIArtifactResult
from test_adapter import _tools_catalog


@pytest.fixture
def job(tmp_path, monkeypatch):
    """Use real adapter/spec handling and replace only tool/model network boundaries."""
    ref = {
        "category": "Tools",
        "tool_name": "echo",
        "api_name": "echo_message",
        "tool_input": {"message": "hello"},
    }
    rows = [
        {"sample_id": str(i), "instruction": f"request {i}", "reference_calls": [ref]}
        for i in range(3)
    ]
    spec = {
        "id": "sample-test",
        "provider_id": "tooleval",
        "benchmark_id": "single-tool",
        "benchmark_index": 0,
        "model": {"url": "http://model/v1", "name": "test"},
        "callback_url": "http://localhost:8080",
        "parameters": {
            "tool_server_url": "http://tools:8080",
            "num_tasks": 3,
            "save_sample_results": True,
            "enable_judge": False,
            "probe_models": False,
            "tasks": rows,
        },
    }
    meta = tmp_path / "meta"
    meta.mkdir()
    path = meta / "job.json"
    path.write_text(json.dumps(spec))
    adapter = main.ToolEvalAdapter(job_spec_path=str(path))
    cb = MagicMock()
    monkeypatch.setattr(main, "_results_output_dir", lambda _: tmp_path / "results")
    monkeypatch.setattr(main, "_require_tool_server_healthy", lambda _: None)
    monkeypatch.setattr(main, "_list_tools", lambda _: _tools_catalog())
    monkeypatch.setattr(main, "_resolve_mut_api_key", lambda _: "api-key:ref")
    monkeypatch.setattr(main, "_build_openai_client", lambda **_: MagicMock())
    monkeypatch.setattr(
        main,
        "_build_judge_client",
        lambda **_: (MagicMock(), "test", "http://model/v1"),
    )
    client = MagicMock()
    client.__enter__.return_value = client
    monkeypatch.setattr(main.httpx, "Client", lambda **_: client)
    good = {
        "steps": [{"virtual_ok": True}],
        "predicted_calls": [ref],
        "any_virtual_ok": True,
    }
    bad = {"steps": [], "predicted_calls": [], "any_virtual_ok": True}
    episode = MagicMock(side_effect=[(good, 1), (bad, 1), RuntimeError("task failed")])
    monkeypatch.setattr(main, "_run_agent_episode", episode)
    return adapter, cb, rows, episode


@pytest.mark.parametrize("mode", ["single-tool", "multi-tool", "multi-step"])
@pytest.mark.parametrize("judge", [False, True])
def test_native_scores_and_artifact_bytes(job, tmp_path, monkeypatch, mode, judge):
    adapter, cb, _, _ = job
    adapter.job_spec.benchmark_id = mode
    adapter.job_spec.parameters["enable_judge"] = judge
    if judge:
        monkeypatch.setattr(
            main, "_judge_pass_trajectory", MagicMock(side_effect=["solved", "unsure"])
        )
        monkeypatch.setattr(
            main, "_judge_win_trajectory", MagicMock(side_effect=["win", "lose"])
        )
    from evalhub.adapter.models.job import JobSpecExports

    adapter.job_spec.exports = JobSpecExports.model_validate(
        {"oci": {"coordinates": {"oci_host": "quay.io", "oci_repository": "unit/test"}}}
    )
    uploaded = {}

    def upload(spec):
        uploaded.update(
            {
                p.relative_to(spec.files_path).as_posix(): p.read_bytes()
                for p in spec.files_path.rglob("*")
                if p.is_file()
            }
        )
        return OCIArtifactResult(
            digest="sha256:test", reference="quay.io/unit/test@sha256:test"
        )

    cb.create_oci_artifact.side_effect = upload
    result = adapter.run_benchmark_job(adapter.job_spec, cb)
    rows = [
        json.loads(x)
        for x in uploaded["evalhub_samples/sample_results.jsonl"].splitlines()
    ]
    assert [x["sample_id"] for x in rows] == ["0", "1", "2"]
    assert [x["prediction"] for x in rows] == ([1, 0.5, 0] if judge else [1, 0, 0])
    assert all(set(x) == {"sample_id", "prediction"} for x in rows)
    assert sum(x["prediction"] for x in rows) / 3 == result.overall_score
    assert result.num_examples_evaluated == 3
    assert (
        json.loads(uploaded["evalhub_samples/manifest.json"])["primary_score"]["metric"]
        == "pass_rate"
    )
    assert {path: body for path, body, _ in adapter.mlflow_artifacts} == uploaded


@pytest.mark.parametrize("flag", [None, "false", 0, 1])
def test_strict_flag(job, flag):
    adapter, cb, _, _ = job
    adapter.job_spec.parameters["save_sample_results"] = flag
    with pytest.raises(ValueError, match="boolean"):
        adapter.run_benchmark_job(adapter.job_spec, cb)


@pytest.mark.parametrize("flag", [False, True])
def test_independent_staging(job, tmp_path, monkeypatch, flag):
    adapter, cb, rows, _ = job
    params = adapter.job_spec.parameters
    params.pop("tasks")
    params["save_sample_results"] = flag
    directory = tmp_path / "staged"
    directory.mkdir()
    (directory / "tasks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    monkeypatch.setattr(main, "_STAGED_DATA_ROOT", directory)
    result = adapter.run_benchmark_job(adapter.job_spec, cb)
    assert result.num_examples_evaluated == 3
    assert (tmp_path / "results/evalhub_samples/sample_results.jsonl").exists() == flag
    assert not any(
        x.args[0].phase == main.JobPhase.PERSISTING_ARTIFACTS
        for x in cb.report_status.call_args_list
    )


@pytest.mark.parametrize("failure", ["missing", "exception"])
def test_oci_failure(job, failure):
    from evalhub.adapter.models.job import JobSpecExports

    adapter, cb, _, _ = job
    adapter.job_spec.exports = JobSpecExports.model_validate(
        {"oci": {"coordinates": {"oci_host": "quay.io", "oci_repository": "unit/test"}}}
    )
    if failure == "missing":
        cb.create_oci_artifact.return_value = None
    else:
        cb.create_oci_artifact.side_effect = RuntimeError("denied")
    with pytest.raises(RuntimeError):
        adapter.run_benchmark_job(adapter.job_spec, cb)
    assert cb.report_status.call_args.args[0].error_message.message


@pytest.mark.parametrize("experiment", [None, "unit"])
@pytest.mark.parametrize("failure", [None, "missing", "exception"])
def test_entrypoint_export_owner(job, monkeypatch, experiment, failure):
    adapter, cb, _, _ = job
    adapter.job_spec.experiment_name = experiment
    cb.mlflow.save.return_value = (
        None if failure == "missing" or not experiment else "run-id"
    )
    if failure == "exception":
        from evalhub.adapter.callbacks import _MlflowOps

        ops = _MlflowOps(callbacks=cb)
        monkeypatch.setattr(
            ops, "_save_odh", MagicMock(side_effect=RuntimeError("backend failure"))
        )
        cb.mlflow.save.side_effect = ops.save
    monkeypatch.setattr(main, "ToolEvalAdapter", lambda **_: adapter)
    monkeypatch.setattr(main, "_callbacks_for_adapter", lambda _: cb)
    monkeypatch.setattr(main, "configure_telemetry", lambda: None)
    with pytest.raises(SystemExit) as exc:
        main.main()
    failed = bool(experiment and failure)
    assert exc.value.code == int(failed)
    assert cb.mlflow.save.call_count == int(bool(experiment))
    assert len(
        [
            x
            for x in cb.report_status.call_args_list
            if x.args[0].status == main.JobStatus.FAILED
        ]
    ) == int(failed)
    assert cb.report_results.call_count == int(not failed)
    if experiment and not failure:
        assert cb.report_results.call_args.args[0].mlflow_run_id == "run-id"


@pytest.mark.parametrize(
    "kind",
    ["empty", "duplicate", "bad_ref", "bad_id", "missing", "ambiguous", "nested"],
)
def test_staged_validation(tmp_path, kind):
    row = {
        "sample_id": "a",
        "instruction": "echo",
        "reference_calls": [
            {
                "category": "Tools",
                "tool_name": "echo",
                "api_name": "echo_message",
                "tool_input": {},
            }
        ],
    }
    rows = [row]
    if kind == "empty":
        rows = []
    if kind == "duplicate":
        rows = [row, row]
    if kind == "bad_ref":
        row["reference_calls"] = [{}]
    if kind == "bad_id":
        row["sample_id"] = ""
    folder = tmp_path / "nested" if kind == "nested" else tmp_path
    folder.mkdir(exist_ok=True)
    if kind != "missing":
        (folder / "tasks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    if kind == "ambiguous":
        (tmp_path / "other").mkdir()
        (tmp_path / "other/tasks.jsonl").write_text(json.dumps(row))
    if kind == "nested":
        assert main._load_staged_tasks(tmp_path) == rows
    else:
        with pytest.raises(ValueError):
            main._normalize_task_ids(main._load_staged_tasks(tmp_path), staged=True)


def test_duplicate_ids_fail_before_model(job):
    adapter, cb, rows, episode = job
    rows[1]["sample_id"] = "0"
    adapter.job_spec.parameters["tasks"] = rows
    with pytest.raises(ValueError, match="unique"):
        adapter.run_benchmark_job(adapter.job_spec, cb)
    episode.assert_not_called()


def test_opt_out_cleans_only_owned_samples(job, tmp_path):
    adapter, cb, _, _ = job
    adapter.job_spec.parameters["save_sample_results"] = False
    root = tmp_path / "results"
    owned = root / "evalhub_samples"
    owned.mkdir(parents=True)
    (owned / "sample_results.jsonl").write_text("stale")
    (root / "manifest.json").write_text("unrelated")
    adapter.run_benchmark_job(adapter.job_spec, cb)
    assert not owned.exists()
    assert (root / "manifest.json").read_text() == "unrelated"
    assert {p for p, _, _ in adapter.mlflow_artifacts} == {
        "trajectories.json",
        "summary.json",
    }


def test_explicit_data_directory_overrides_mount(job, tmp_path, monkeypatch):
    adapter, cb, rows, _ = job
    params = adapter.job_spec.parameters
    params.pop("tasks")
    path = tmp_path / "chosen"
    path.mkdir()
    (path / "tasks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    mount = tmp_path / "unused"
    mount.mkdir()
    monkeypatch.setattr(main, "_STAGED_DATA_ROOT", mount)
    params["data_dir"] = str(path)
    assert adapter.run_benchmark_job(adapter.job_spec, cb).num_examples_evaluated == 3


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("cap", [None, 3])
def test_staged_default_uses_all_rows_and_reports_cap(
    job, tmp_path, monkeypatch, cap, flag, caplog
):
    adapter, cb, rows, episode = job
    params = adapter.job_spec.parameters
    params.pop("tasks")
    params.pop("num_tasks")
    params["save_sample_results"] = flag
    if cap is not None:
        params["num_tasks"] = cap
    records = [{**rows[0], "sample_id": str(i)} for i in range(12)]
    folder = tmp_path / "staged"
    folder.mkdir()
    (folder / "tasks.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records)
    )
    monkeypatch.setattr(main, "_STAGED_DATA_ROOT", folder)
    episode.side_effect = None
    episode.return_value = (
        {"steps": [], "predicted_calls": [], "any_virtual_ok": False},
        1,
    )
    with caplog.at_level("INFO"):
        result = adapter.run_benchmark_job(adapter.job_spec, cb)
    selected = cap or len(records)
    assert result.num_examples_evaluated == selected
    assert result.additional_info["tasks_loaded"] == 12
    assert result.additional_info["tasks_selected"] == selected
    assert result.additional_info["tasks_dropped"] == 12 - selected
    assert f"loaded=12 selected={selected} dropped={12 - selected}" in caplog.text
    if flag:
        exported = [
            json.loads(line)
            for line in (tmp_path / "results/evalhub_samples/sample_results.jsonl")
            .read_text()
            .splitlines()
        ]
        assert [row["sample_id"] for row in exported] == [
            str(i) for i in range(selected)
        ]


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("invalid", ["duplicate", "", None, 7, "generated_collision"])
def test_ids_rejected_before_all_network_calls(
    job, tmp_path, monkeypatch, staged, flag, invalid
):
    adapter, cb, rows, episode = job
    params = adapter.job_spec.parameters
    params.update(save_sample_results=flag, num_tasks=1, probe_models=True)
    if invalid == "duplicate":
        rows[2]["sample_id"] = rows[0]["sample_id"]
    elif invalid == "generated_collision":
        rows[0].pop("sample_id")
        rows[2]["sample_id"] = "task-000000"
    else:
        rows[2]["sample_id"] = invalid
    if staged:
        params.pop("tasks")
        folder = tmp_path / "staged"
        folder.mkdir()
        (folder / "tasks.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        monkeypatch.setattr(main, "_STAGED_DATA_ROOT", folder)
    else:
        params["tasks"] = rows
    probe = MagicMock()
    server = MagicMock()
    client = MagicMock()
    monkeypatch.setattr(main, "_probe_chat_endpoint", probe)
    monkeypatch.setattr(main, "_require_tool_server_healthy", server)
    monkeypatch.setattr(main, "_build_openai_client", client)
    with pytest.raises(ValueError, match="sample IDs"):
        adapter.run_benchmark_job(adapter.job_spec, cb)
    probe.assert_not_called()
    server.assert_not_called()
    client.assert_not_called()
    episode.assert_not_called()
    assert [call.args[0].status for call in cb.report_status.call_args_list] == [
        main.JobStatus.FAILED
    ]


@pytest.mark.parametrize("generated", [False, True])
def test_inline_and_generated_keep_default_five(job, generated):
    adapter, cb, rows, episode = job
    params = adapter.job_spec.parameters
    params.pop("num_tasks")
    if generated:
        params.pop("tasks")
    else:
        params["tasks"] = [{**rows[0], "sample_id": str(i)} for i in range(12)]
    episode.side_effect = None
    episode.return_value = (
        {"steps": [], "predicted_calls": [], "any_virtual_ok": False},
        1,
    )
    assert adapter.run_benchmark_job(adapter.job_spec, cb).num_examples_evaluated == 5


def test_exception_after_scoring_records_one_zero(job, monkeypatch, tmp_path):
    adapter, cb, _, _ = job
    original = main.logger.info

    def log(message, *args, **kwargs):
        if message.startswith("task="):
            raise RuntimeError("late failure")
        return original(message, *args, **kwargs)

    monkeypatch.setattr(main.logger, "info", log)
    result = adapter.run_benchmark_job(adapter.job_spec, cb)
    exported = [
        json.loads(line)
        for line in (tmp_path / "results/evalhub_samples/sample_results.jsonl")
        .read_text()
        .splitlines()
    ]
    assert len(exported) == result.num_examples_evaluated == 3
    assert result.overall_score == 0
    assert result.evaluation_metadata["tasks_failed"] == 3


def test_sample_writer_rejects_wrong_selected_ids(tmp_path):
    from sample_results import write_sample_results

    with pytest.raises(ValueError, match="selected task IDs"):
        write_sample_results(
            tmp_path / "samples",
            [{"sample_id": "wrong", "prediction": 1}],
            "pass_rate",
            ["expected"],
        )


@pytest.mark.parametrize("prediction", [float("nan"), float("inf"), True, "1"])
def test_sample_writer_rejects_invalid_numeric_values(tmp_path, prediction):
    from sample_results import write_sample_results

    with pytest.raises(ValueError, match="finite numeric"):
        write_sample_results(
            tmp_path / "samples",
            [{"sample_id": "a", "prediction": prediction}],
            "pass_rate",
            ["a"],
        )
