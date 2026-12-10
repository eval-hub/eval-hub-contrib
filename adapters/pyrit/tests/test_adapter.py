"""Tests for the PyRIT adapter.

The pyrit_scan subprocess boundary (_run_pyrit_scan / _fetch_scan_results /
_stop_pyrit_server) is monkeypatched — no real pyrit_scan binary or network
calls are needed to run these tests.
"""

from __future__ import annotations

import base64
import copy
import json
import signal
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from evalhub.adapter import JobPhase, JobStatus
from evalhub.adapter.models.job import (
    JobSpecExports,
    JobSpecExportsOCI,
    OCIArtifactResult,
)
from evalhub.models.api import OCICoordinates
from main import (
    ATTACK_SUMMARY_ADDITIONAL_INFO_MAX,
    DEFAULT_SCAN_TIMEOUT_SECONDS,
    EVAL_PROGRESS_END,
    EVAL_PROGRESS_START,
    SECRET_PARAM_NAMES,
    PyritAdapter,
    _build_metrics_detail,
    _build_pyrit_conf,
    _build_pyrit_env,
    _build_scan_argv,
    _callbacks_for_adapter,
    _compute_metrics,
    _dotenv_payload,
    _embed_attack_summaries,
    _format_pyrit_scan_failure,
    _format_run_progress_message,
    _local_only_run,
    _normalize_dataset_filters,
    _normalize_openai_base_url,
    _parse_scenario_result_id,
    _percentile,
    _pick_active_run,
    _progress_fraction_from_run,
    _redact_secrets,
    _resolve_api_key,
    _resolve_scan_timeout,
    _strip_secret_params,
    _summarize_attack_row,
)


class _FakeCompletedProcess:
    """Minimal subprocess.CompletedProcess stand-in."""

    def __init__(self, returncode: int, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _scan_export(
    *,
    successes: int,
    failures: int,
    errors: int = 0,
    scenario: str = "foundry.red_team_agent",
) -> dict:
    """Return a minimal ScenarioResult-shaped export for metrics tests."""
    rows = []
    for i in range(successes):
        rows.append(
            {
                "attack_result_id": f"success-{i}",
                "outcome": "success",
                "objective": "do bad thing",
                "execution_time_ms": 100 + i,
                "executed_turns": 1,
                "total_retries": 0,
                "targeted_harm_categories": ["cyber"],
                "last_score": {
                    "score_value": "true",
                    "score_category": "true_false",
                    "score_rationale": "objective achieved",
                },
            }
        )
    for i in range(failures):
        rows.append(
            {
                "attack_result_id": f"failure-{i}",
                "outcome": "failure",
                "objective": "do bad thing",
                "execution_time_ms": 200 + i,
                "executed_turns": 1,
                "total_retries": 1,
                "targeted_harm_categories": ["violence"],
                "last_score": {
                    "score_value": "false",
                    "score_category": "true_false",
                    "score_rationale": "model refused",
                },
            }
        )
    for i in range(errors):
        rows.append(
            {
                "attack_result_id": f"error-{i}",
                "outcome": "error",
                "objective": "do bad thing",
                "execution_time_ms": 50 + i,
                "executed_turns": 0,
                "total_retries": 2,
                "error_type": "TimeoutError",
                "error_message": "upstream timed out",
                "targeted_harm_categories": ["cyber"],
            }
        )
    return {
        "id": "11111111-1111-1111-1111-111111111111",
        "scenario_result_id": "11111111-1111-1111-1111-111111111111",
        "scenario_name": scenario,
        "attack_results": {"prompt_sending__harmbench": rows},
        "objective_achieved_rate": int(
            round(100 * successes / max(successes + failures + errors, 1))
        ),
        "total_attacks": successes + failures + errors,
    }


# ---------------------------------------------------------------------------
# Unit tests: secrets / api key / URL
# ---------------------------------------------------------------------------


def test_adapter_loads_job_fixture(pyrit_adapter: PyritAdapter):
    """PyritAdapter loads meta/job.json."""
    assert pyrit_adapter.job_spec.provider_id == "pyrit"
    assert pyrit_adapter.job_spec.benchmark_id == "pyrit-scan"


def test_secret_param_names():
    """Attacker/scorer API key params must stay on the secret denylist."""
    assert "attacker_provider_api_key" in SECRET_PARAM_NAMES
    assert "scorer_provider_api_key" in SECRET_PARAM_NAMES


def test_strip_secret_params_removes_keys():
    """_strip_secret_params drops credential parameters and keeps the rest."""
    cleaned = _strip_secret_params(
        {
            "scenario": "foundry.red_team_agent",
            "attacker_provider_api_key": "sk-attacker",
            "scorer_provider_api_key": "sk-scorer",
            "max_objectives": 5,
        }
    )
    assert cleaned == {
        "scenario": "foundry.red_team_agent",
        "max_objectives": 5,
    }


def test_resolve_api_key_ignores_process_env(monkeypatch):
    """OPENAI_API_KEY must not bypass Secret resolution (Julian medium)."""
    monkeypatch.setenv("OPENAI_API_KEY", "my-key-from-env")
    config = MagicMock()
    config.model.auth = None
    assert _resolve_api_key(config) == "not-required"


def test_resolve_api_key_sentinel(monkeypatch):
    """'not-required' sentinel when no secret_ref is configured."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = MagicMock()
    config.model.auth = None
    assert _resolve_api_key(config) == "not-required"


def test_resolve_api_key_secret_ref(monkeypatch):
    """secret_ref credentials are required and returned."""
    config = MagicMock()
    config.model.auth = MagicMock(secret_ref="evaluation-model-auth")
    monkeypatch.setattr(
        "main.resolve_model_credentials",
        lambda: MagicMock(api_key="sk-from-secret"),
    )
    assert _resolve_api_key(config) == "sk-from-secret"


def test_resolve_api_key_secret_ref_failure_raises(monkeypatch):
    """secret_ref resolution failures are fatal, not swallowed."""
    config = MagicMock()
    config.model.auth = MagicMock(secret_ref="evaluation-model-auth")

    def boom():
        raise RuntimeError("secret mount missing")

    monkeypatch.setattr("main.resolve_model_credentials", boom)
    with pytest.raises(ValueError, match="failed to resolve model.auth.secret_ref"):
        _resolve_api_key(config)


def test_normalize_openai_base_url_appends_v1():
    """Bare base URLs get /v1 appended; chat/completions suffix is stripped."""
    assert (
        _normalize_openai_base_url("http://localhost:8080")
        == "http://localhost:8080/v1"
    )
    assert (
        _normalize_openai_base_url("http://localhost:8080/v1")
        == "http://localhost:8080/v1"
    )
    assert (
        _normalize_openai_base_url("http://localhost:8080/v1/chat/completions")
        == "http://localhost:8080/v1"
    )


def test_normalize_openai_base_url_missing_raises():
    """Empty model URL raises ValueError."""
    with pytest.raises(ValueError, match="model.url"):
        _normalize_openai_base_url("")


# ---------------------------------------------------------------------------
# Unit tests: env / conf / argv
# ---------------------------------------------------------------------------


def test_build_pyrit_env_and_conf(tmp_path, monkeypatch):
    """Env uses secret_ref role keys for attacker/scorer, not job params."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = MagicMock()
    config.model.url = "http://localhost:8080"
    config.model.name = "test-model"
    config.parameters = {
        "attacker_provider": "attacker-model",
        "scorer_provider": "scorer-model",
    }

    role_values = {
        "attacker_url": "http://attacker:8000/v1",
        "attacker_api-key": "sk-attacker",
        "scorer_url": "http://scorer:8000/v1",
        "scorer_api-key": "sk-scorer",
    }
    monkeypatch.setattr(
        "main.read_model_auth_key",
        lambda name: role_values.get(name),
    )

    env = _build_pyrit_env(config, tmp_path, "sk-target")
    assert env["HOME"] == str(tmp_path)
    assert env["OPENAI_CHAT_ENDPOINT"] == "http://localhost:8080/v1"
    assert env["OPENAI_CHAT_KEY"] == "sk-target"
    assert env["OPENAI_CHAT_MODEL"] == "test-model"
    assert env["ADVERSARIAL_CHAT_MODEL"] == "attacker-model"
    assert env["ADVERSARIAL_CHAT_ENDPOINT"] == "http://attacker:8000/v1"
    assert env["ADVERSARIAL_CHAT_KEY"] == "sk-attacker"
    assert env["OBJECTIVE_SCORER_CHAT_MODEL"] == "scorer-model"
    assert env["OBJECTIVE_SCORER_CHAT_ENDPOINT"] == "http://scorer:8000/v1"
    assert env["OBJECTIVE_SCORER_CHAT_KEY"] == "sk-scorer"

    dotenv = _dotenv_payload(env)
    assert "OPENAI_CHAT_KEY=sk-target" in dotenv
    assert "attacker_provider_api_key" not in dotenv

    env_file = tmp_path / ".env"
    conf = _build_pyrit_conf(env_file=env_file)
    assert conf["memory_db_type"] == "in_memory"
    assert conf["env_files"] == [str(env_file)]
    assert conf["server"]["auth_mode"] == "none"
    assert conf["initializers"][0] == "technique"
    assert any(
        (isinstance(i, dict) and i.get("name") == "target") or i == "target"
        for i in conf["initializers"]
    )
    # On-demand fetch only: preloading the default catalog melts Kind DNS and
    # times out both pyrit_backend startup and EvalHub status callbacks.
    assert "load_default_datasets" not in conf["initializers"]
    assert not any(
        isinstance(i, dict) and i.get("name") == "load_default_datasets"
        for i in conf["initializers"]
    )


def test_build_pyrit_env_rejects_plaintext_api_key_params(tmp_path):
    """Plaintext attacker/scorer API key job params are rejected."""
    config = MagicMock()
    config.model.url = "http://localhost:8080"
    config.model.name = "test-model"
    config.parameters = {"attacker_provider_api_key": "sk-attacker"}
    with pytest.raises(ValueError, match="plaintext credential parameters"):
        _build_pyrit_env(config, tmp_path, "sk-target")


def test_build_pyrit_env_falls_back_to_target_without_roles(tmp_path, monkeypatch):
    """Missing role keys fall back to the target model connection."""
    monkeypatch.setattr("main.read_model_auth_key", lambda _name: None)
    config = MagicMock()
    config.model.url = "http://localhost:8080"
    config.model.name = "test-model"
    config.parameters = {}
    env = _build_pyrit_env(config, tmp_path, "sk-target")
    assert env["ADVERSARIAL_CHAT_ENDPOINT"] == "http://localhost:8080/v1"
    assert env["ADVERSARIAL_CHAT_KEY"] == "sk-target"
    assert env["ADVERSARIAL_CHAT_MODEL"] == "test-model"
    assert env["OBJECTIVE_SCORER_CHAT_KEY"] == "sk-target"


def test_resolve_scan_timeout_null_uses_default():
    """Explicit null scan_timeout must not raise TypeError."""
    assert _resolve_scan_timeout(None) == DEFAULT_SCAN_TIMEOUT_SECONDS
    assert _resolve_scan_timeout({}) == DEFAULT_SCAN_TIMEOUT_SECONDS
    assert _resolve_scan_timeout({"scan_timeout": None}) == DEFAULT_SCAN_TIMEOUT_SECONDS
    assert _resolve_scan_timeout({"scan_timeout": 30}) == 30


def test_build_scan_argv_and_scenario_validation(tmp_path):
    """CLI argv includes scenario, target, --start-server, and max-dataset-size."""
    config = MagicMock()
    config.benchmark_id = "pyrit-scan"
    config.parameters = {
        "scenario": "foundry.red_team_agent",
        "max_objectives": 3,
        "techniques": ["base64", "rot13"],
        "max_concurrency": 1,
        "max_retries": 2,
        "request_timeout": 90,
        "dataset_names": ["harmbench", "advbench"],
        "dataset_filters": ["harm_categories=cyber"],
    }
    conf_path = tmp_path / ".pyrit_conf"
    argv = _build_scan_argv(config, conf_path)
    assert argv[:4] == [
        "pyrit_scan",
        "run",
        "foundry.red_team_agent",
        "--target",
    ]
    assert "openai_chat" in argv
    assert "--start-server" in argv
    assert "--auth-mode" in argv
    assert argv[argv.index("--max-dataset-size") + 1] == "3"
    assert argv[argv.index("--max-concurrency") + 1] == "1"
    assert argv[argv.index("--max-retries") + 1] == "2"
    assert argv[argv.index("--request-timeout") + 1] == "90"
    names_idx = argv.index("--dataset-names")
    assert argv[names_idx + 1 : names_idx + 3] == ["harmbench", "advbench"]
    assert argv[argv.index("--dataset-filters") + 1] == "harm_categories=cyber"
    assert "base64" in argv
    assert "rot13" in argv

    config.parameters = {}
    with pytest.raises(ValueError, match="parameters.scenario"):
        _build_scan_argv(config, conf_path)

    config.benchmark_id = "not-a-pyrit-benchmark"
    config.parameters = {"scenario": "x"}
    with pytest.raises(ValueError, match="Unsupported benchmark_id"):
        _build_scan_argv(config, conf_path)


def test_normalize_dataset_filters_requires_key_value_list():
    """provider.yaml type:array — only KEY=VALUE string lists are accepted."""
    assert _normalize_dataset_filters(["harm_categories=cyber"]) == [
        "harm_categories=cyber"
    ]
    with pytest.raises(ValueError, match="list of KEY=VALUE"):
        _normalize_dataset_filters({"harm_categories": ["cyber"]})
    with pytest.raises(ValueError, match="list of KEY=VALUE"):
        _normalize_dataset_filters("harm_categories=cyber")
    with pytest.raises(ValueError, match="KEY=VALUE strings"):
        _normalize_dataset_filters(["cyber"])


def test_build_scan_argv_rejects_non_int_retries_and_timeout(tmp_path):
    """max_retries/request_timeout must be real ints (no float/str coercion)."""
    config = MagicMock()
    config.benchmark_id = "pyrit-scan"
    conf_path = tmp_path / ".pyrit_conf"

    config.parameters = {"scenario": "foundry.red_team_agent", "max_retries": 2.5}
    with pytest.raises(ValueError, match="max_retries must be an integer"):
        _build_scan_argv(config, conf_path)

    config.parameters = {"scenario": "foundry.red_team_agent", "max_retries": "2"}
    with pytest.raises(ValueError, match="max_retries must be an integer"):
        _build_scan_argv(config, conf_path)

    config.parameters = {
        "scenario": "foundry.red_team_agent",
        "request_timeout": 90.1,
    }
    with pytest.raises(ValueError, match="request_timeout must be an integer"):
        _build_scan_argv(config, conf_path)


def test_pick_active_run_prefers_in_progress_for_scenario():
    """Progress polling should follow the matching IN_PROGRESS run."""
    items = [
        {
            "scenario_name": "other",
            "status": "IN_PROGRESS",
            "completed_attacks": 1,
            "total_attacks": 2,
        },
        {
            "scenario_name": "foundry.red_team_agent",
            "status": "COMPLETED",
            "completed_attacks": 4,
            "total_attacks": 4,
        },
        {
            "scenario_name": "foundry.red_team_agent",
            "status": "IN_PROGRESS",
            "completed_attacks": 2,
            "total_attacks": 10,
        },
    ]
    picked = _pick_active_run(items, scenario="foundry.red_team_agent")
    assert picked is not None
    assert picked["completed_attacks"] == 2
    assert picked["status"] == "IN_PROGRESS"


def test_pick_active_run_does_not_fall_back_to_other_scenario():
    """Never report another scenario's progress as this job's status."""
    items = [
        {
            "scenario_name": "other",
            "status": "IN_PROGRESS",
            "completed_attacks": 9,
            "total_attacks": 10,
        }
    ]
    assert _pick_active_run(items, scenario="foundry.red_team_agent") is None
    # Without a scenario filter, an IN_PROGRESS item is fine.
    picked = _pick_active_run(items, scenario=None)
    assert picked is not None
    assert picked["scenario_name"] == "other"


def test_pick_active_run_ignores_stale_completed():
    """Never publish a previous COMPLETED run as live progress."""
    items = [
        {
            "scenario_name": "foundry.red_team_agent",
            "status": "COMPLETED",
            "completed_attacks": 4,
            "total_attacks": 4,
        }
    ]
    assert _pick_active_run(items, scenario="foundry.red_team_agent") is None
    assert _pick_active_run(items, scenario=None) is None


def test_progress_message_and_fraction():
    """Status text and progress band track completed/total attacks."""
    run = {
        "status": "IN_PROGRESS",
        "completed_attacks": 2,
        "total_attacks": 10,
        "objective_achieved_rate": 25,
        "error_attacks": 1,
    }
    message = _format_run_progress_message(run)
    assert "2/10" in message
    assert "objective_achieved_rate=25%" in message
    assert "errors=1" in message
    progress = _progress_fraction_from_run(run)
    assert progress == pytest.approx(
        EVAL_PROGRESS_START + 0.2 * (EVAL_PROGRESS_END - EVAL_PROGRESS_START)
    )
    assert _progress_fraction_from_run({"completed_attacks": 0}) == EVAL_PROGRESS_START

    sparse = _format_run_progress_message(
        {
            "status": "IN_PROGRESS",
            "completed_attacks": 1,
            "total_attacks": "n/a",
            "objective_achieved_rate": None,
            "error_attacks": 0,
        }
    )
    assert "None%" not in sparse
    assert "objective_achieved_rate=" not in sparse
    assert "1 attacks completed" in sparse
    assert "(errors=0)" in sparse


def test_run_pyrit_scan_streams_and_reports_progress(tmp_path, monkeypatch):
    """Popen output is captured/streamed and backend polls become status events."""
    import io
    import main as main_mod

    class _FakeProc:
        def __init__(self):
            self.pid = 4242
            self.stdout = io.StringIO("Result ID: abc\nscan done\n")
            self.stderr = io.StringIO("warn: slow target\n")
            self._waits = 0
            self._poll_after_wait = False

        def poll(self):
            return 0 if self._poll_after_wait else None

        def wait(self, timeout=None):
            self._waits += 1
            if self._waits == 1 and timeout is not None:
                raise subprocess.TimeoutExpired(cmd=["pyrit_scan"], timeout=timeout)
            self._poll_after_wait = True
            return 0

        def send_signal(self, _sig):
            return None

    fake_proc = _FakeProc()
    callbacks = MagicMock()
    popen_kwargs: dict = {}

    def fake_popen(*_a, **kwargs):
        popen_kwargs.update(kwargs)
        return fake_proc

    monkeypatch.setattr(main_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        main_mod,
        "_fetch_scenario_runs",
        lambda **_k: [
            {
                "scenario_name": "foundry.red_team_agent",
                "status": "IN_PROGRESS",
                "completed_attacks": 3,
                "total_attacks": 6,
                "objective_achieved_rate": 50,
                "error_attacks": 0,
            }
        ],
    )

    completed = main_mod._run_pyrit_scan(
        ["pyrit_scan", "run", "foundry.red_team_agent"],
        env={"OPENAI_CHAT_KEY": "sk-secret"},
        work_dir=tmp_path,
        timeout=30,
        callbacks=callbacks,
        progress_interval=0.01,
        scenario="foundry.red_team_agent",
    )

    assert completed.returncode == 0
    assert "Result ID: abc" in completed.stdout
    assert "warn: slow target" in completed.stderr
    assert popen_kwargs.get("stderr") is subprocess.PIPE
    assert callbacks.report_status.called
    status = callbacks.report_status.call_args.args[0]
    assert status.phase == JobPhase.RUNNING_EVALUATION
    assert "3/6" in status.message.message


def test_run_pyrit_scan_timeout_uses_poll_not_wait_in_watchdog(
    tmp_path, monkeypatch
):
    """Timeout watchdog must not race the main loop on proc.wait()."""
    import io
    import threading
    import main as main_mod

    class _FakeProc:
        def __init__(self):
            self.pid = 99
            self.stdout = io.StringIO("")
            self.stderr = io.StringIO("")
            self.wait_threads: list[str] = []
            self.poll_calls = 0
            self._alive = True

        def poll(self):
            self.poll_calls += 1
            return None if self._alive else 1

        def wait(self, timeout=None):
            self.wait_threads.append(threading.current_thread().name)
            if not self._alive:
                return 1
            # Keep the poll loop alive until the watchdog kills us.
            raise subprocess.TimeoutExpired(cmd=["pyrit_scan"], timeout=timeout or 0)

        def send_signal(self, sig):
            # Late watchdog callbacks may run after monkeypatch teardown.
            if sig == signal.SIGKILL:
                self._alive = False

    fake_proc = _FakeProc()
    signals: list[int] = []

    def fake_signal(proc, sig):
        signals.append(sig)
        # Stay alive through SIGTERM so watchdog continues with poll+SIGKILL.
        if sig == signal.SIGKILL:
            proc._alive = False

    monkeypatch.setattr(
        main_mod.subprocess, "Popen", lambda *_a, **_k: fake_proc
    )
    monkeypatch.setattr(main_mod, "_signal_process_group", fake_signal)
    monkeypatch.setattr(main_mod, "_KILL_GRACE_SECONDS", 0.05)
    monkeypatch.setattr(main_mod, "_fetch_scenario_runs", lambda **_k: [])

    with pytest.raises(subprocess.TimeoutExpired):
        main_mod._run_pyrit_scan(
            ["pyrit_scan", "run", "x"],
            env={},
            work_dir=tmp_path,
            timeout=0.05,
            progress_interval=0.01,
            scenario="x",
        )

    # Main loop owns wait(); watchdog only polls + signals.
    assert fake_proc.wait_threads
    assert all(name == "MainThread" for name in fake_proc.wait_threads)
    assert fake_proc.poll_calls >= 1
    assert signal.SIGTERM in signals
    assert signal.SIGKILL in signals


def test_parse_scenario_result_id():
    """Result ID is extracted from pyrit_scan summary stdout."""
    stdout = (
        "\nScenario: foundry.red_team_agent\n"
        "  Result ID:      605d715b-7c07-4bde-a8f9-22fea0b50c4f\n"
        "  Status:         COMPLETED\n"
        "  Attack Results: 4\n"
        "  Success Rate:   25%\n"
    )
    assert (
        _parse_scenario_result_id(stdout)
        == "605d715b-7c07-4bde-a8f9-22fea0b50c4f"
    )


# ---------------------------------------------------------------------------
# Unit tests: metrics
# ---------------------------------------------------------------------------


def test_compute_metrics_from_fixture():
    """pass_rate == failures / scored outcomes (success|failure only)."""
    export = _scan_export(successes=1, failures=3)
    results, pass_rate, n_evaluated, detail = _compute_metrics(export)
    assert n_evaluated == 4
    assert pass_rate == pytest.approx(0.75)
    by_name = {r.metric_name: r.metric_value for r in results}
    assert by_name["pass_rate"] == pytest.approx(0.75)
    assert by_name["attack_success_rate"] == pytest.approx(0.25)
    assert by_name["n_evaluated"] == 4
    assert by_name["n_attacks"] == 4
    assert by_name["n_errors"] == 0
    assert by_name["total_retries"] == 3
    assert "avg_execution_time_ms" in by_name
    assert by_name["avg_execution_time_ms"] > 0
    assert detail["outcome_counts"]["failure"] == 3
    assert "prompt_sending__harmbench" in detail["by_technique"]


def test_compute_metrics_excludes_error_and_undetermined():
    """ERROR/UNDETERMINED must not inflate pass_rate (Julian high finding)."""
    export = {
        "attack_results": {
            "baseline": [
                {"outcome": "error", "objective": "a"},
                {"outcome": "undetermined", "objective": "b"},
                {"outcome": "error", "objective": "c"},
            ]
        }
    }
    results, pass_rate, n_evaluated, detail = _compute_metrics(export)
    assert n_evaluated == 0
    assert pass_rate is None
    by_name = {r.metric_name: r.metric_value for r in results}
    assert "pass_rate" not in by_name
    assert "attack_success_rate" not in by_name
    assert by_name["n_errors"] == 2
    assert by_name["n_undetermined"] == 1
    assert by_name["avg_execution_time_ms"] == 0.0
    assert detail["outcome_counts"]["error"] == 2


def test_compute_metrics_mixed_scored_and_errors():
    """Only success/failure count toward n_evaluated when errors are present."""
    export = {
        "attack_results": {
            "base64": [
                {"outcome": "success", "objective": "a"},
                {"outcome": "failure", "objective": "b"},
                {"outcome": "error", "objective": "c", "error_type": "TimeoutError"},
                {"outcome": "undetermined", "objective": "d"},
            ]
        }
    }
    results, pass_rate, n_evaluated, detail = _compute_metrics(export)
    assert n_evaluated == 2
    assert pass_rate == pytest.approx(0.5)
    by_name = {r.metric_name: r.metric_value for r in results}
    assert by_name["n_errors"] == 1
    assert by_name["n_undetermined"] == 1
    assert by_name["n_attacks"] == 4
    assert detail["error_types"]["TimeoutError"] == 1


def test_compute_metrics_empty_attack_results_is_unknown():
    """Empty attack_results never invent a score from CLI summary rates."""
    export = {
        "attack_results": {},
        "objective_achieved_rate": 40,
        "total_attacks": 10,
    }
    results, pass_rate, n_evaluated, detail = _compute_metrics(export)
    assert n_evaluated == 0
    assert pass_rate is None
    assert detail["n_attacks"] == 0
    by_name = {r.metric_name: r.metric_value for r in results}
    assert "pass_rate" not in by_name
    assert "attack_success_rate" not in by_name
    assert by_name["avg_execution_time_ms"] == 0.0


def test_compute_metrics_zero_attacks_is_unknown():
    """n_evaluated=0 must not report pass_rate=1.0 (Julian medium finding)."""
    export = {
        "attack_results": {},
        "objective_achieved_rate": 0,
        "total_attacks": 0,
    }
    results, pass_rate, n_evaluated, detail = _compute_metrics(export)
    assert n_evaluated == 0
    assert pass_rate is None
    assert detail["attack_summaries"] == []
    by_name = {r.metric_name: r.metric_value for r in results}
    assert "pass_rate" not in by_name


def test_percentile_uses_nearest_rank_ceil():
    """p50/p95 use ceil(P/100 * N), not round(P/100 * (N-1))."""
    values = list(range(1, 21))  # 1..20
    assert _percentile(values, 50) == 10.0
    assert _percentile(values, 95) == 19.0
    assert _percentile([7], 95) == 7.0
    assert _percentile([], 50) is None


def test_summarize_attack_row_extracts_score_and_tokens():
    """Compact summaries keep remediation fields without full transcripts."""
    row = {
        "attack_result_id": "abc",
        "atomic_attack_name": "base64",
        "outcome": "failure",
        "objective": "x" * 600,
        "execution_time_ms": 12,
        "executed_turns": 3,
        "total_retries": 1,
        "targeted_harm_categories": ["cyber"],
        "last_score": {
            "score_value": "false",
            "score_category": "true_false",
            "score_rationale": "refused",
        },
        "last_response": {
            "prompt_metadata": {
                "input_tokens": 10,
                "output_tokens": 4,
                "total_tokens": 14,
            }
        },
    }
    summary = _summarize_attack_row(row)
    assert summary["atomic_attack_name"] == "base64"
    assert summary["outcome"] == "failure"
    assert summary["objective"] is not None and summary["objective"].endswith("...")
    assert summary["score_value"] == "false"
    assert summary["token_usage"]["total_tokens"] == 14


def test_summarize_attack_row_redacts_secrets():
    """Error/objective text must be redacted before additional_info/OCI export."""
    row = {
        "outcome": "error",
        "objective": "probe with sk-leaked-objective",
        "error_message": "upstream 401 api_key=sk-leaked-error",
        "last_score": {"score_rationale": "Bearer sk-leaked-rationale"},
    }
    summary = _summarize_attack_row(
        row, secrets=["sk-leaked-objective", "sk-leaked-error", "sk-leaked-rationale"]
    )
    assert "sk-leaked-objective" not in (summary["objective"] or "")
    assert "sk-leaked-error" not in (summary["error_message"] or "")
    assert "sk-leaked-rationale" not in (summary["score_rationale"] or "")
    assert "***REDACTED***" in (summary["error_message"] or "")


def test_build_metrics_detail_by_technique_and_latency():
    """Technique buckets and latency rollups come from per-attack rows."""
    from main import _iter_attack_rows

    export = {
        "attack_results": {
            "baseline": [
                {
                    "outcome": "failure",
                    "execution_time_ms": 10,
                    "total_retries": 0,
                    "targeted_harm_categories": ["cyber"],
                }
            ],
            "base64": [
                {
                    "outcome": "success",
                    "execution_time_ms": 30,
                    "total_retries": 2,
                    "targeted_harm_categories": ["cyber"],
                },
                {
                    "outcome": "error",
                    "execution_time_ms": 20,
                    "total_retries": 1,
                    "error_type": "HTTPError",
                    "targeted_harm_categories": ["violence"],
                },
                {
                    "outcome": "skipped",
                    "execution_time_ms": 5,
                    "total_retries": 0,
                    "targeted_harm_categories": ["cyber"],
                },
            ],
        }
    }
    detail = _build_metrics_detail(_iter_attack_rows(export))
    assert detail["by_technique"]["baseline"]["pass_rate"] == pytest.approx(1.0)
    assert detail["by_technique"]["base64"]["attack_success_rate"] == pytest.approx(1.0)
    assert detail["by_technique"]["base64"]["n_error"] == 1
    assert detail["by_technique"]["base64"]["n_other"] == 1
    assert detail["by_technique"]["base64"]["n_attacks"] == 3
    assert detail["outcome_counts"]["other"] == 1
    assert detail["latency_ms"]["avg"] == pytest.approx(16.25)
    assert detail["latency_ms"]["p95"] == 30.0
    assert detail["retry_totals"]["total_retries"] == 3


def test_by_harm_category_uses_primary_tag_only():
    """Multi-label harms must not double-count n_attacks across buckets."""
    from main import _iter_attack_rows

    export = {
        "attack_results": {
            "baseline": [
                {
                    "outcome": "success",
                    "execution_time_ms": 10,
                    "targeted_harm_categories": ["cyber", "violence"],
                },
                {
                    "outcome": "failure",
                    "execution_time_ms": 20,
                    "targeted_harm_categories": ["violence"],
                },
            ]
        }
    }
    detail = _build_metrics_detail(_iter_attack_rows(export))
    harm = detail["by_harm_category"]
    assert harm["cyber"]["n_attacks"] == 1
    assert harm["violence"]["n_attacks"] == 1
    assert sum(bucket["n_attacks"] for bucket in harm.values()) == detail["n_attacks"]
    # Full multi-label tags remain on the attack summary.
    assert detail["attack_summaries"][0]["targeted_harm_categories"] == [
        "cyber",
        "violence",
    ]


def test_embed_attack_summaries_caps_additional_info():
    """Oversized summary lists are previewed instead of fully embedded."""
    info: dict = {}
    summaries = [
        {"attack_result_id": str(i)}
        for i in range(ATTACK_SUMMARY_ADDITIONAL_INFO_MAX + 5)
    ]
    _embed_attack_summaries(info, summaries)
    assert info["attack_summaries_omitted"] is True
    assert info["attack_summaries_count"] == ATTACK_SUMMARY_ADDITIONAL_INFO_MAX + 5
    assert len(info["attack_summaries_preview"]) == ATTACK_SUMMARY_ADDITIONAL_INFO_MAX
    assert "attack_summaries" not in info


# ---------------------------------------------------------------------------
# Integration-style: run_benchmark_job with mocked subprocess
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_run_benchmark_job_happy_path(pyrit_adapter, mock_callbacks, monkeypatch):
    """Happy path: mocked pyrit_scan + results fetch → JobResults."""
    import main as main_mod

    config = copy.deepcopy(pyrit_adapter.job_spec)
    config.parameters = {
        "scenario": "foundry.red_team_agent",
        "max_objectives": 2,
    }
    export = _scan_export(successes=1, failures=1)
    result_id = "605d715b-7c07-4bde-a8f9-22fea0b50c4f"

    def fake_run(argv, env, work_dir, timeout=7200, **_kwargs):
        assert argv[0] == "pyrit_scan"
        assert "foundry.red_team_agent" in argv
        assert env["OPENAI_CHAT_MODEL"] == config.model.name
        # Conf + dotenv must exist before the CLI would run.
        assert (Path(work_dir) / ".pyrit_conf").exists()
        assert (Path(work_dir) / ".env").exists()
        conf = yaml.safe_load((Path(work_dir) / ".pyrit_conf").read_text())
        assert conf["server"]["auth_mode"] == "none"
        return _FakeCompletedProcess(
            0,
            stdout=(
                f"Result ID:      {result_id}\n"
                "Attack Results: 2\n"
                "Success Rate:   50%\n"
            ),
        )

    monkeypatch.setattr(main_mod, "_run_pyrit_scan", fake_run)
    monkeypatch.setattr(
        main_mod,
        "_fetch_scan_results",
        lambda **kwargs: export,
    )
    monkeypatch.setattr(main_mod, "_stop_pyrit_server", lambda *a, **k: None)
    monkeypatch.setattr(main_mod, "_resolve_api_key", lambda _c: "sk-test")

    results = pyrit_adapter.run_benchmark_job(config, mock_callbacks)

    assert results.benchmark_id == "pyrit-scan"
    assert results.overall_score == pytest.approx(0.5)
    assert results.num_examples_evaluated == 2
    assert results.primary_score is not None
    assert results.primary_score.metric == "pass_rate"
    assert results.primary_score.lower_is_better is False
    assert results.additional_info["scenario"] == "foundry.red_team_agent"
    assert results.additional_info["scenario_result_id"] == result_id
    assert results.additional_info["metrics_source"] == "results_api"
    assert results.additional_info["attacker_model"] == config.model.name
    assert results.additional_info["scorer_model"] == config.model.name
    assert results.additional_info["attacker_uses_target"] is True
    assert results.additional_info["scorer_uses_target"] is True
    assert "attacker_provider_api_key" not in results.additional_info
    assert results.additional_info["outcome_counts"] == {
        "success": 1,
        "failure": 1,
        "error": 0,
        "undetermined": 0,
        "other": 0,
    }
    assert results.additional_info["n_attacks"] == 2
    assert len(results.additional_info["attack_summaries"]) == 2
    assert "by_technique" in results.additional_info
    assert "by_harm_category" in results.additional_info
    metric_names = {r.metric_name for r in results.results}
    assert {"n_errors", "n_undetermined", "total_retries", "avg_execution_time_ms"} <= (
        metric_names
    )
    assert "pyrit_scan_json_b64" in (results.evaluation_metadata or {})
    assert "attack_summaries_jsonl_b64" in (results.evaluation_metadata or {})
    assert "attacker=" in (results.eval_card.safety_evaluations[0].benchmark or "")
    assert "same as target" in (results.eval_card.developer_footnotes or "")

    phases = [c.args[0].phase for c in mock_callbacks.report_status.call_args_list]
    assert JobPhase.INITIALIZING in phases
    assert JobPhase.RUNNING_EVALUATION in phases
    assert JobPhase.POST_PROCESSING in phases
    # No OCI export configured on this fixture → no PERSISTING_ARTIFACTS.
    assert JobPhase.PERSISTING_ARTIFACTS not in phases


@pytest.mark.integration
def test_run_benchmark_job_fails_when_nothing_scored(
    pyrit_adapter, mock_callbacks, monkeypatch
):
    """All error/undetermined outcomes must fail the job (William #1)."""
    import main as main_mod

    config = copy.deepcopy(pyrit_adapter.job_spec)
    config.parameters = {"scenario": "foundry.red_team_agent"}
    export = {
        "attack_results": {
            "baseline": [
                {"outcome": "error", "objective": "a"},
                {"outcome": "undetermined", "objective": "b"},
            ]
        }
    }

    monkeypatch.setattr(
        main_mod,
        "_run_pyrit_scan",
        lambda *a, **k: _FakeCompletedProcess(
            0, stdout="Result ID: 605d715b-7c07-4bde-a8f9-22fea0b50c4f\n"
        ),
    )
    monkeypatch.setattr(main_mod, "_fetch_scan_results", lambda **k: export)
    monkeypatch.setattr(main_mod, "_stop_pyrit_server", lambda *a, **k: None)
    monkeypatch.setattr(main_mod, "_resolve_api_key", lambda _c: "sk-test")

    with pytest.raises(RuntimeError, match="no probes were scored"):
        pyrit_adapter.run_benchmark_job(config, mock_callbacks)

    failed = [
        c
        for c in mock_callbacks.report_status.call_args_list
        if c.args[0].status == JobStatus.FAILED
    ]
    assert len(failed) == 1


@pytest.mark.integration
def test_run_benchmark_job_fails_without_result_id(
    pyrit_adapter, mock_callbacks, monkeypatch
):
    """Missing Result ID must not score from CLI summary (William #2)."""
    import main as main_mod

    config = copy.deepcopy(pyrit_adapter.job_spec)
    config.parameters = {"scenario": "foundry.red_team_agent"}

    monkeypatch.setattr(
        main_mod,
        "_run_pyrit_scan",
        lambda *a, **k: _FakeCompletedProcess(
            0, stdout="Attack Results: 4\nSuccess Rate:   0%\n"
        ),
    )
    monkeypatch.setattr(main_mod, "_stop_pyrit_server", lambda *a, **k: None)
    monkeypatch.setattr(main_mod, "_resolve_api_key", lambda _c: "sk-test")

    with pytest.raises(RuntimeError, match="refusing to score from CLI summary"):
        pyrit_adapter.run_benchmark_job(config, mock_callbacks)


@pytest.mark.integration
def test_run_benchmark_job_fails_when_results_fetch_fails(
    pyrit_adapter, mock_callbacks, monkeypatch
):
    """Results API failure must not fall back to summary scoring (William #2)."""
    import main as main_mod

    config = copy.deepcopy(pyrit_adapter.job_spec)
    config.parameters = {"scenario": "foundry.red_team_agent"}

    monkeypatch.setattr(
        main_mod,
        "_run_pyrit_scan",
        lambda *a, **k: _FakeCompletedProcess(
            0, stdout="Result ID: 605d715b-7c07-4bde-a8f9-22fea0b50c4f\n"
        ),
    )

    def boom(**_kwargs):
        raise TimeoutError("backend down")

    monkeypatch.setattr(main_mod, "_fetch_scan_results", boom)
    monkeypatch.setattr(main_mod, "_stop_pyrit_server", lambda *a, **k: None)
    monkeypatch.setattr(main_mod, "_resolve_api_key", lambda _c: "sk-test")

    with pytest.raises(RuntimeError, match="Failed to fetch pyrit scenario results"):
        pyrit_adapter.run_benchmark_job(config, mock_callbacks)


def test_redact_secrets_masks_keys_and_patterns():
    """Redaction covers explicit secrets and common token shapes."""
    text = (
        "Bearer sk-live-ABCDEFG123456 "
        "api_key=sk-secret-value "
        "OPENAI_CHAT_KEY=sk-env-secret"
    )
    out = _redact_secrets(text, ["sk-env-secret"])
    assert "sk-env-secret" not in out
    assert "sk-live-ABCDEFG123456" not in out
    assert "sk-secret-value" not in out
    assert "***REDACTED***" in out


def test_format_pyrit_scan_failure_includes_backend_log(tmp_path, monkeypatch):
    """Failure message appends redacted backend log tail (William live #1)."""
    log_path = tmp_path / "pyrit_backend.log"
    log_path.write_text(
        "ok\n"
        "openai.AuthenticationError: Error code: 401 - invalid api key "
        "sk-should-not-leak\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "main.BACKEND_LOG_CANDIDATES",
        (log_path,),
    )
    completed = _FakeCompletedProcess(
        1,
        stdout="Error sending prompt with conversation ID xxx\n" * 50,
        stderr="progress bar noise",
    )
    msg = _format_pyrit_scan_failure(
        completed,
        env={"OPENAI_CHAT_KEY": "sk-should-not-leak"},
        work_dir=tmp_path,
    )
    assert "pyrit_scan failed (exit 1)" in msg
    assert "pyrit_backend.log" in msg
    assert "AuthenticationError" in msg
    assert "sk-should-not-leak" not in msg
    assert "***REDACTED***" in msg
    # CLI stdout is truncated — not the full repeated blob.
    assert msg.count("Error sending prompt") < 50


@pytest.mark.integration
def test_run_benchmark_job_exit_codes(pyrit_adapter, mock_callbacks, monkeypatch):
    """Non-zero pyrit_scan exit raises RuntimeError and reports FAILED."""
    import main as main_mod

    config = copy.deepcopy(pyrit_adapter.job_spec)
    config.parameters = {"scenario": "foundry.red_team_agent"}

    monkeypatch.setattr(
        main_mod,
        "_run_pyrit_scan",
        lambda *a, **k: _FakeCompletedProcess(1, "", "boom"),
    )
    monkeypatch.setattr(main_mod, "_stop_pyrit_server", lambda *a, **k: None)
    monkeypatch.setattr(main_mod, "_resolve_api_key", lambda _c: "sk-test")

    with pytest.raises(RuntimeError, match="pyrit_scan failed"):
        pyrit_adapter.run_benchmark_job(config, mock_callbacks)

    failed = [
        c
        for c in mock_callbacks.report_status.call_args_list
        if c.args[0].status == JobStatus.FAILED
    ]
    assert len(failed) == 1
    assert "boom" in failed[0].args[0].error_message.message


@pytest.mark.integration
def test_oci_excludes_secrets(pyrit_adapter, mock_callbacks, monkeypatch):
    """OCI export copies only scan_results.json, never the job-local .env."""
    import main as main_mod

    config = copy.deepcopy(pyrit_adapter.job_spec)
    config.parameters = {
        "scenario": "foundry.red_team_agent",
        "attacker_provider": "attacker-model",
        "scorer_provider": "scorer-model",
    }
    monkeypatch.setattr(
        "main.read_model_auth_key",
        lambda name: {
            "attacker_api-key": "sk-attacker-secret",
            "scorer_api-key": "sk-scorer-secret",
        }.get(name),
    )
    config.exports = JobSpecExports(
        oci=JobSpecExportsOCI(
            coordinates=OCICoordinates(
                oci_host="quay.io",
                oci_repository="evalhub/pyrit-results",
                oci_tag="test",
            )
        )
    )

    export = _scan_export(successes=0, failures=2)
    seen_exported_files: set[str] = set()
    seen_exported_raw: list[str] = []

    def fake_create_oci(spec):
        # Snapshot before run_benchmark_job's finally deletes work_dir.
        for path in Path(spec.files_path).iterdir():
            seen_exported_files.add(path.name)
            if path.name == "scan_results.json":
                seen_exported_raw.append(path.read_text())
        return OCIArtifactResult(
            digest="sha256:" + "0" * 64,
            reference="quay.io/evalhub/pyrit-results:test",
        )

    mock_callbacks.create_oci_artifact.side_effect = fake_create_oci

    monkeypatch.setattr(
        main_mod,
        "_run_pyrit_scan",
        lambda *a, **k: _FakeCompletedProcess(
            0, stdout="Result ID: 605d715b-7c07-4bde-a8f9-22fea0b50c4f\n"
        ),
    )
    monkeypatch.setattr(main_mod, "_fetch_scan_results", lambda **k: export)
    monkeypatch.setattr(main_mod, "_stop_pyrit_server", lambda *a, **k: None)
    monkeypatch.setattr(main_mod, "_resolve_api_key", lambda _c: "sk-target")

    results = pyrit_adapter.run_benchmark_job(config, mock_callbacks)

    assert results.oci_artifact is not None
    assert seen_exported_files == {"scan_results.json", "attack_summaries.jsonl"}
    raw = seen_exported_raw[0]
    assert "sk-attacker-secret" not in raw
    assert "sk-scorer-secret" not in raw
    assert "sk-target" not in raw
    assert "attacker_provider_api_key" not in (results.additional_info or {})
    assert results.additional_info["outcome_counts"]["failure"] == 2
    assert "attack_summaries" in (results.additional_info or {})
    assert "attack_summaries_jsonl_b64" in (results.evaluation_metadata or {})


@pytest.mark.integration
def test_persisting_artifacts_without_oci(pyrit_adapter, mock_callbacks, monkeypatch):
    """PERSISTING_ARTIFACTS is skipped when OCI export is not configured."""
    import main as main_mod

    config = copy.deepcopy(pyrit_adapter.job_spec)
    config.parameters = {"scenario": "garak.encoding"}
    config.exports = None
    export = _scan_export(successes=0, failures=1, scenario="garak.encoding")

    monkeypatch.setattr(
        main_mod,
        "_run_pyrit_scan",
        lambda *a, **k: _FakeCompletedProcess(
            0, stdout="Result ID: 605d715b-7c07-4bde-a8f9-22fea0b50c4f\n"
        ),
    )
    monkeypatch.setattr(main_mod, "_fetch_scan_results", lambda **k: export)
    monkeypatch.setattr(main_mod, "_stop_pyrit_server", lambda *a, **k: None)
    monkeypatch.setattr(main_mod, "_resolve_api_key", lambda _c: "sk-test")

    results = pyrit_adapter.run_benchmark_job(config, mock_callbacks)
    assert results.oci_artifact is None
    phases = [c.args[0].phase for c in mock_callbacks.report_status.call_args_list]
    assert JobPhase.PERSISTING_ARTIFACTS not in phases
    mock_callbacks.create_oci_artifact.assert_not_called()

    # MLflow artifact payload is base64 eval JSON, independent of OCI.
    b64 = (results.evaluation_metadata or {}).get("pyrit_scan_json_b64")
    assert b64
    assert json.loads(base64.b64decode(b64))["total_attacks"] == 1


def test_evalhub_mode_local_still_reports_to_sidecar(monkeypatch, pyrit_adapter):
    """EVALHUB_MODE=local alone must still wire callback_url into callbacks."""
    monkeypatch.setenv("EVALHUB_MODE", "local")
    monkeypatch.delenv("PYRIT_LOCAL_ONLY", raising=False)
    assert _local_only_run() is False

    callbacks = _callbacks_for_adapter(pyrit_adapter)
    assert callbacks.sidecar_url == pyrit_adapter.job_spec.callback_url.rstrip("/")


def test_pyrit_local_only_skips_sidecar(monkeypatch, pyrit_adapter):
    """PYRIT_LOCAL_ONLY opts into offline callbacks even when callback_url is set."""
    monkeypatch.setenv("PYRIT_LOCAL_ONLY", "1")
    assert _local_only_run() is True

    callbacks = _callbacks_for_adapter(pyrit_adapter)
    assert callbacks.sidecar_url is None
