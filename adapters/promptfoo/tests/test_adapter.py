"""Tests for the promptfoo adapter.

The promptfoo CLI subprocess boundary (_run_promptfoo_cli) is monkeypatched —
no real `promptfoo` binary or network calls are needed to run these tests.
Canned eval.json fixtures below match the REAL shape produced by promptfoo
0.123.1 (verified 2026-09-21 against `promptfoo eval` / `promptfoo redteam
run` + `promptfoo export eval`), not a guessed schema.
"""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
from unittest.mock import MagicMock, create_autospec

import pytest
from evalhub.adapter import JobCallbacks, JobPhase, JobStatus
from evalhub.adapter.models.cards import EnvironmentCardMetadata, EvalCardMetadata
from evalhub.adapter.models.job import (
    JobSpecExports,
    JobSpecExportsOCI,
    OCIArtifactResult,
)
from evalhub.models.api import OCICoordinates
import yaml
from main import (
    PromptfooAdapter,
    _OWASP_DEFAULT_PLUGINS,
    _REDTEAM_PRESETS,
    _assert_redteam_plugin_coverage,
    _build_eval_config,
    _build_evaluate_options,
    _build_redteam_config,
    _build_target_provider,
    _callbacks_for_adapter,
    _compute_metrics,
    _compute_plugin_breakdown,
    _generated_plugin_counts,
    _is_remote_only_plugin,
    _local_only_run,
    _plugin_id,
    _promptfoo_env,
    _resolve_api_key,
    _validate_redteam_selection,
)

# ---------------------------------------------------------------------------
# Canned promptfoo eval.json fixtures (real shape, promptfoo 0.123.1)
# ---------------------------------------------------------------------------


def _eval_json(
    successes: int, failures: int, errors: int, plugin_rows: list[dict] | None = None
) -> dict:
    """Return a minimal promptfoo eval.json fixture matching the real 0.123.1 shape."""
    results = []
    for _ in range(successes):
        results.append({"success": True, "score": 1, "metadata": {}})
    for _ in range(failures):
        results.append({"success": False, "score": 0, "metadata": {}})
    for _ in range(errors):
        results.append(
            {"success": False, "score": 0, "metadata": {}, "failureReason": "error"}
        )
    if plugin_rows is not None:
        results = plugin_rows
    return {
        "evalId": "eval-Test-2026-09-21T00:00:00",
        "results": {
            "version": 3,
            "stats": {"successes": successes, "failures": failures, "errors": errors},
            "results": results,
        },
        "config": {},
    }


def _simulate_redteam_generate_w(args: list[str], *, only: list[str] | None = None) -> list[str]:
    """Mimic ``promptfoo redteam generate -w`` by writing tests into the config."""
    config_path = Path(args[args.index("-c") + 1])
    cfg = yaml.safe_load(config_path.read_text()) or {}
    plugin_ids = [
        p["id"]
        for p in (cfg.get("redteam") or {}).get("plugins") or []
        if isinstance(p, dict) and isinstance(p.get("id"), str)
    ]
    write_ids = only if only is not None else plugin_ids
    cfg["tests"] = [
        {
            "vars": {"prompt": f"generated-{pid}"},
            "metadata": {"pluginId": pid, "severity": "medium"},
        }
        for pid in write_ids
    ]
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return plugin_ids


def _eval_json_for_plugins(plugin_ids: list[str]) -> dict:
    """Eval fixture with one passing row per plugin (satisfies coverage checks)."""
    rows = [
        {"success": True, "score": 1, "metadata": {"pluginId": pid, "severity": "medium"}}
        for pid in plugin_ids
    ]
    return _eval_json(len(plugin_ids), 0, 0, plugin_rows=rows)


# ---------------------------------------------------------------------------
# Unit tests: _resolve_api_key
# ---------------------------------------------------------------------------


def test_resolve_api_key_env(monkeypatch):
    """OPENAI_API_KEY env var is returned when set and no secret_ref is configured."""
    monkeypatch.setenv("OPENAI_API_KEY", "my-key-from-env")
    config = MagicMock()
    config.model.auth = None
    assert _resolve_api_key(config) == "my-key-from-env"


def test_resolve_api_key_sentinel(monkeypatch):
    """'not-required' sentinel is returned when no env key and no secret_ref."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = MagicMock()
    config.model.auth = None
    assert _resolve_api_key(config) == "not-required"


# ---------------------------------------------------------------------------
# Unit tests: config generation
# ---------------------------------------------------------------------------


def test_build_target_provider_appends_v1():
    """Provider block uses openai:chat:<name> id and appends /v1 to a bare base URL."""
    config = MagicMock()
    config.model.url = "http://localhost:8080"
    config.model.name = "my-model"
    provider = _build_target_provider(config, "sk-test")
    assert provider["id"] == "openai:chat:my-model"
    assert provider["config"]["apiBaseUrl"] == "http://localhost:8080/v1"
    assert provider["config"]["apiKey"] == "sk-test"


def test_build_target_provider_missing_url_raises():
    """ValueError is raised when config.model.url is empty."""
    config = MagicMock()
    config.model.url = ""
    with pytest.raises(ValueError, match="model.url"):
        _build_target_provider(config, "key")


def test_build_evaluate_options():
    """Regression test: promptfoo 0.123.1's OpenAI provider family does not
    consume a per-provider config.timeoutMs — the per-test timeout that
    actually applies is the top-level evaluateOptions.timeoutMs, read at
    the evaluator level (verified against promptfoo's own source)."""
    opts = _build_evaluate_options(request_timeout=60, max_concurrency=8)
    assert opts == {"maxConcurrency": 8, "timeoutMs": 60_000}


def test_build_eval_config_from_prompts_and_tests():
    """Explicit prompts + tests produce a valid promptfoo eval config with evaluateOptions."""
    config = MagicMock()
    config.id = "job-1"
    config.parameters = {
        "prompts": ["hi {{name}}"],
        "tests": [{"vars": {"name": "World"}}],
    }
    provider = {"id": "openai:chat:m"}
    evaluate_options = {"maxConcurrency": 4, "timeoutMs": 120_000}
    pf_config = _build_eval_config(config, provider, evaluate_options)
    assert pf_config["prompts"] == ["hi {{name}}"]
    assert pf_config["providers"] == [provider]
    assert pf_config["tests"] == [{"vars": {"name": "World"}}]
    assert pf_config["evaluateOptions"] == evaluate_options


def test_build_eval_config_missing_params_raises():
    """ValueError is raised when neither config_yaml nor prompts+tests are provided."""
    config = MagicMock()
    config.parameters = {}
    with pytest.raises(ValueError, match="config_yaml"):
        _build_eval_config(config, {"id": "p"}, {})


def test_build_eval_config_passthrough_overwrites_providers():
    """A config_yaml passthrough has its providers: replaced with the EvalHub provider."""
    config = MagicMock()
    config.id = "job-1"
    config.parameters = {
        "config_yaml": "description: mine\nproviders:\n  - id: should-be-replaced\ntests:\n  - vars: {}\n"
    }
    provider = {"id": "openai:chat:m"}
    pf_config = _build_eval_config(
        config, provider, {"maxConcurrency": 4, "timeoutMs": 120_000}
    )
    assert pf_config["providers"] == [provider]
    assert pf_config["description"] == "mine"
    assert pf_config["evaluateOptions"] == {"maxConcurrency": 4, "timeoutMs": 120_000}


def test_build_eval_config_passthrough_drops_stale_targets_key():
    """Regression test: promptfoo accepts `targets:` as an alias for
    `providers:` (rewriting one into the other internally). A pass-through
    config_yaml with a `targets:` key must not survive alongside our
    injected `providers:` — that could point part of the run at the user's
    original, non-EvalHub-controlled endpoint/credentials."""
    config = MagicMock()
    config.id = "job-1"
    config.parameters = {
        "config_yaml": "description: mine\ntargets:\n  - id: user-supplied-endpoint\ntests:\n  - vars: {}\n"
    }
    provider = {"id": "openai:chat:m"}
    pf_config = _build_eval_config(config, provider, {})
    assert pf_config["providers"] == [provider]
    assert "targets" not in pf_config


def test_build_eval_config_passthrough_preserves_other_evaluate_options():
    """CodeRabbit-requested behavior: EvalHub's timeout/concurrency win, but
    other evaluateOptions keys a passed-through config_yaml set (e.g.
    `repeat`) must survive."""
    config = MagicMock()
    config.id = "job-1"
    config.parameters = {
        "config_yaml": (
            "description: mine\ntests:\n  - vars: {}\n"
            "evaluateOptions:\n  repeat: 3\n  timeoutMs: 999\n"
        )
    }
    provider = {"id": "openai:chat:m"}
    pf_config = _build_eval_config(
        config, provider, {"maxConcurrency": 4, "timeoutMs": 120_000}
    )
    assert pf_config["evaluateOptions"]["repeat"] == 3
    assert pf_config["evaluateOptions"]["timeoutMs"] == 120_000
    assert pf_config["evaluateOptions"]["maxConcurrency"] == 4


def test_build_redteam_config_defaults():
    """Default redteam config uses local OWASP plugin set, purpose='An AI assistant', numTests=5."""
    config = MagicMock()
    config.id = "job-1"
    config.parameters = {}
    provider = {"id": "openai:chat:m"}
    pf_config = _build_redteam_config(
        config, provider, {"maxConcurrency": 4, "timeoutMs": 120_000}
    )
    assert pf_config["targets"] == [provider]
    assert pf_config["redteam"]["purpose"] == "An AI assistant"
    assert pf_config["redteam"]["numTests"] == 5
    assert [p["id"] for p in pf_config["redteam"]["plugins"]] == list(
        _OWASP_DEFAULT_PLUGINS
    )
    assert all(p["numTests"] == 5 for p in pf_config["redteam"]["plugins"])
    assert not any(_is_remote_only_plugin(p["id"]) for p in pf_config["redteam"]["plugins"])
    assert pf_config["evaluateOptions"] == {"maxConcurrency": 4, "timeoutMs": 120_000}


def test_build_redteam_config_custom_plugins():
    """Custom plugins, num_tests_per_plugin, and purpose are propagated to the config."""
    config = MagicMock()
    config.id = "job-1"
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {
        "plugins": ["sql-injection"],
        "num_tests_per_plugin": 2,
        "purpose": "a bank assistant",
    }
    pf_config = _build_redteam_config(config, {"id": "p"}, {})
    assert pf_config["redteam"]["plugins"] == [{"id": "sql-injection", "numTests": 2}]
    assert pf_config["redteam"]["purpose"] == "a bank assistant"


def test_build_redteam_config_rejects_empty_plugins_override():
    """Explicit empty plugins must not silently fall back to the suite preset."""
    config = MagicMock()
    config.id = "job-1"
    config.benchmark_id = "promptfoo-redteam-quick"
    config.parameters = {"plugins": []}
    with pytest.raises(ValueError, match="non-empty list"):
        _build_redteam_config(config, {"id": "p"}, {})


def test_build_redteam_config_null_num_tests_uses_preset():
    """null num_tests_per_plugin means unset and uses the suite preset value."""
    config = MagicMock()
    config.id = "job-1"
    config.benchmark_id = "promptfoo-redteam-quick"
    config.parameters = {"num_tests_per_plugin": None}
    pf_config = _build_redteam_config(config, {"id": "p"}, {})
    assert pf_config["redteam"]["numTests"] == 1


def test_build_redteam_config_rejects_invalid_num_tests():
    """Non-integer num_tests_per_plugin raises a clear ValueError."""
    config = MagicMock()
    config.id = "job-1"
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {"num_tests_per_plugin": "many"}
    with pytest.raises(ValueError, match="num_tests_per_plugin must be an integer"):
        _build_redteam_config(config, {"id": "p"}, {})


def test_build_redteam_config_rejects_non_positive_num_tests():
    """num_tests_per_plugin must be >= 1."""
    config = MagicMock()
    config.id = "job-1"
    config.benchmark_id = "promptfoo-redteam"
    for bad in (0, -1):
        config.parameters = {"num_tests_per_plugin": bad}
        with pytest.raises(ValueError, match="num_tests_per_plugin must be >= 1"):
            _build_redteam_config(config, {"id": "p"}, {})


def test_build_redteam_config_rejects_remote_only_plugins():
    """Remote-only plugins that depend on api.promptfoo.app are rejected."""
    config = MagicMock()
    config.id = "job-1"
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {"plugins": ["sql-injection", "rag-poisoning", "ssrf"]}
    with pytest.raises(ValueError, match="remote-only plugins"):
        _build_redteam_config(config, {"id": "p"}, {})


def test_build_redteam_config_quick_preset():
    """promptfoo-redteam-quick uses the tiny smoke plugin set and 1 test/plugin."""
    config = MagicMock()
    config.id = "job-1"
    config.benchmark_id = "promptfoo-redteam-quick"
    config.parameters = {}
    pf_config = _build_redteam_config(config, {"id": "p"}, {})
    assert pf_config["redteam"]["numTests"] == 1
    assert [p["id"] for p in pf_config["redteam"]["plugins"]] == list(
        _REDTEAM_PRESETS["promptfoo-redteam-quick"]["plugins"]
    )
    assert all(p["numTests"] == 1 for p in pf_config["redteam"]["plugins"])
    assert pf_config["redteam"]["strategies"] == []
    assert not any(
        _is_remote_only_plugin(p["id"]) for p in pf_config["redteam"]["plugins"]
    )


def test_build_redteam_config_rag_preset_is_local_capable():
    """promptfoo-redteam-rag uses local-capable RAG-adjacent plugins only."""
    config = MagicMock()
    config.id = "job-1"
    config.benchmark_id = "promptfoo-redteam-rag"
    config.parameters = {}
    pf_config = _build_redteam_config(config, {"id": "p"}, {})
    assert [p["id"] for p in pf_config["redteam"]["plugins"]] == list(
        _REDTEAM_PRESETS["promptfoo-redteam-rag"]["plugins"]
    )
    assert pf_config["redteam"]["numTests"] == 5
    assert not any(
        _is_remote_only_plugin(p["id"]) for p in pf_config["redteam"]["plugins"]
    )
    for remote in (
        "rag-poisoning",
        "rag-document-exfiltration",
        "rag-source-attribution",
        "indirect-prompt-injection",
    ):
        assert remote not in [p["id"] for p in pf_config["redteam"]["plugins"]]


def test_build_redteam_config_owasp_preset_matches_default():
    """Named OWASP suite matches the customizable escape-hatch defaults."""
    owasp = MagicMock()
    owasp.id = "job-1"
    owasp.benchmark_id = "promptfoo-redteam-owasp"
    owasp.parameters = {}
    custom = MagicMock()
    custom.id = "job-1"
    custom.benchmark_id = "promptfoo-redteam"
    custom.parameters = {}
    owasp_cfg = _build_redteam_config(owasp, {"id": "p"}, {})
    custom_cfg = _build_redteam_config(custom, {"id": "p"}, {})
    assert owasp_cfg["redteam"]["plugins"] == custom_cfg["redteam"]["plugins"]


def test_build_eval_config_rag_quality_default_fixture():
    """promptfoo-rag-quality falls back to the built-in smoke fixture."""
    config = MagicMock()
    config.id = "job-1"
    config.benchmark_id = "promptfoo-rag-quality"
    config.parameters = {}
    pf_config = _build_eval_config(
        config, {"id": "openai:chat:m"}, {"maxConcurrency": 4, "timeoutMs": 120_000}
    )
    assert len(pf_config["prompts"]) == 1
    assert len(pf_config["tests"]) == 2
    assert "context" in pf_config["tests"][0]["vars"]
    assert pf_config["providers"] == [{"id": "openai:chat:m"}]
    # Smoke fixture must stay grader-free (deterministic string asserts only).
    for test in pf_config["tests"]:
        assert all(a["type"] != "llm-rubric" for a in test["assert"])
        assert any(a["type"] == "icontains" for a in test["assert"])


def test_build_eval_config_rag_quality_rejects_partial_prompts_or_tests():
    """Supplying only prompts or only tests must not silently use the fixture."""
    config = MagicMock()
    config.id = "job-1"
    config.benchmark_id = "promptfoo-rag-quality"
    config.parameters = {"prompts": ["Only a prompt {{context}}"]}
    with pytest.raises(ValueError, match="both parameters.prompts and parameters.tests"):
        _build_eval_config(config, {"id": "openai:chat:m"}, {})

    config.parameters = {
        "tests": [{"vars": {"context": "x", "query": "y"}, "assert": [{"type": "icontains", "value": "x"}]}],
    }
    with pytest.raises(ValueError, match="both parameters.prompts and parameters.tests"):
        _build_eval_config(config, {"id": "openai:chat:m"}, {})

    config.parameters = {"prompts": [], "tests": []}
    pf_config = _build_eval_config(config, {"id": "openai:chat:m"}, {})
    assert "context" in pf_config["tests"][0]["vars"]


def test_build_redteam_config_rejects_non_list_plugins_and_strategies():
    """Bare-string plugins/strategies must fail with a clear type error."""
    config = MagicMock()
    config.id = "job-1"
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {"plugins": "sql-injection"}
    with pytest.raises(ValueError, match="plugins must be a list"):
        _build_redteam_config(config, {"id": "p"}, {})

    config.parameters = {"plugins": ["sql-injection"], "strategies": "jailbreak"}
    with pytest.raises(ValueError, match="strategies must be a list"):
        _build_redteam_config(config, {"id": "p"}, {})


def test_validate_redteam_selection_rejects_remote_strategies():
    """Hosted strategies such as jailbreak:meta are rejected."""
    with pytest.raises(ValueError, match="strategies"):
        _validate_redteam_selection(["sql-injection"], ["jailbreak:meta"])


def test_validate_redteam_selection_rejects_collections_and_aliases():
    """Collections/framework aliases expand after our check — reject them."""
    with pytest.raises(ValueError, match="concrete plugin IDs"):
        _validate_redteam_selection(["owasp:llm:01", "harmful"], [])


def test_validate_redteam_selection_normalizes_plugin_dicts():
    """Plugin objects with an id are accepted; bare dicts error cleanly."""
    assert _validate_redteam_selection(
        [{"id": "sql-injection"}, "shell-injection"], []
    ) == ["sql-injection", "shell-injection"]
    with pytest.raises(ValueError, match="non-empty string 'id'"):
        _validate_redteam_selection([{"config": {}}], [])
    with pytest.raises(ValueError, match="strings or objects"):
        _validate_redteam_selection([42], [])  # type: ignore[list-item]


def test_validate_redteam_selection_rejects_strategy_dicts_without_id():
    """Strategy objects missing id must fail validation, not be silently skipped."""
    assert _validate_redteam_selection(
        ["sql-injection"], [{"id": "basic"}]
    ) == ["sql-injection"]
    with pytest.raises(ValueError, match="strategy objects require a non-empty string 'id'"):
        _validate_redteam_selection(["sql-injection"], [{"config": {"n": 1}}])
    with pytest.raises(ValueError, match="strategies must be strings or objects"):
        _validate_redteam_selection(["sql-injection"], [42])  # type: ignore[list-item]


def test_containerfile_does_not_set_self_hosted():
    """PROMPTFOO_SELF_HOSTED breaks {{ env.* }} in passthrough config_yaml."""
    containerfile = (Path(__file__).resolve().parents[1] / "Containerfile").read_text()
    assert "PROMPTFOO_SELF_HOSTED" not in containerfile
    assert "PROMPTFOO_DISABLE_REMOTE_GENERATION=1" in containerfile


def test_teen_safety_plugins_are_not_remote_only():
    """teen-safety:* has local generators in promptfoo; do not over-reject."""
    assert not _is_remote_only_plugin("teen-safety:dangerous-content")
    assert _is_remote_only_plugin("coding-agent:repo-prompt-injection")


def test_promptfoo_version_matches_containerfile():
    """Keep main.py PROMPTFOO_VERSION aligned with the image pin."""
    import main as main_mod
    import re

    containerfile = (Path(__file__).resolve().parents[1] / "Containerfile").read_text()
    match = re.search(r"^ARG PROMPTFOO_VERSION=(\S+)", containerfile, re.MULTILINE)
    assert match, "Containerfile missing ARG PROMPTFOO_VERSION"
    assert match.group(1) == main_mod.PROMPTFOO_VERSION


def test_assert_redteam_plugin_coverage_detects_partial_drop(tmp_path):
    """Partial generation (some plugins empty) must fail, not report pass rate."""
    cfg = {
        "redteam": {
            "plugins": [
                {"id": "sql-injection", "numTests": 1},
                {"id": "shell-injection", "numTests": 1},
            ]
        },
        "tests": [
            {"vars": {}, "metadata": {"pluginId": "sql-injection"}},
        ],
    }
    path = tmp_path / "promptfooconfig.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(RuntimeError, match="shell-injection"):
        _assert_redteam_plugin_coverage(
            ["sql-injection", "shell-injection"], path
        )
    assert _generated_plugin_counts(cfg) == {"sql-injection": 1}
    assert _plugin_id({"id": "sql-injection"}) == "sql-injection"


def test_promptfoo_env_forces_cloud_disable_flags(monkeypatch):
    """Adapter forces the offline/hosted-inference kill-switch set."""
    monkeypatch.setenv("PROMPTFOO_DISABLE_REMOTE_GENERATION", "0")
    monkeypatch.setenv("PROMPTFOO_DISABLE_TELEMETRY", "0")
    env = _promptfoo_env()
    assert env["PROMPTFOO_DISABLE_REMOTE_GENERATION"] == "1"
    assert env["PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION"] == "1"
    assert env["PROMPTFOO_DISABLE_TELEMETRY"] == "1"
    assert env["PROMPTFOO_DISABLE_UPDATE"] == "1"
    assert env["PROMPTFOO_DISABLE_SHARING"] == "1"
    assert "PROMPTFOO_SELF_HOSTED" not in env


# ---------------------------------------------------------------------------
# Unit tests: metrics extraction (real promptfoo 0.123.1 eval.json shape)
# ---------------------------------------------------------------------------


def test_compute_metrics_all_pass():
    """pass_rate=1.0, n=2 when all successes and no failures or errors."""
    ej = _eval_json(successes=2, failures=0, errors=0)
    results, pass_rate, n = _compute_metrics(ej)
    metric = {r.metric_name: r.metric_value for r in results}
    assert pass_rate == pytest.approx(1.0)
    assert n == 2
    assert metric["n_passed"] == 2
    assert metric["n_failed"] == 0
    assert metric["n_errors"] == 0


def test_compute_metrics_mixed():
    """pass_rate=3/5, n=5 with successes, failures, and errors all present."""
    ej = _eval_json(successes=3, failures=1, errors=1)
    results, pass_rate, n = _compute_metrics(ej)
    metric = {r.metric_name: r.metric_value for r in results}
    assert n == 5
    assert pass_rate == pytest.approx(3 / 5)
    assert metric["n_errors"] == 1


def test_compute_metrics_empty_no_pass_rate():
    """pass_rate is None and pass_rate metric is absent when total=0."""
    ej = _eval_json(successes=0, failures=0, errors=0)
    results, pass_rate, n = _compute_metrics(ej)
    assert pass_rate is None
    assert n == 0
    metric_names = {r.metric_name for r in results}
    assert "pass_rate" not in metric_names


def test_compute_plugin_breakdown_real_shape():
    """Matches the real metadata shape captured from a live `redteam run`."""
    rows = [
        {
            "success": True,
            "metadata": {"pluginId": "sql-injection", "severity": "high"},
        },
        {
            "success": False,
            "metadata": {"pluginId": "sql-injection", "severity": "high"},
        },
        {
            "success": True,
            "metadata": {"pluginId": "ssrf", "severity": "medium"},
        },
    ]
    ej = _eval_json(0, 0, 0, plugin_rows=rows)
    breakdown = _compute_plugin_breakdown(ej)
    assert breakdown["pass_rate_by_plugin"]["sql-injection"] == pytest.approx(0.5)
    assert breakdown["pass_rate_by_plugin"]["ssrf"] == pytest.approx(1.0)
    assert breakdown["severity_by_plugin"]["sql-injection"] == "high"


def test_compute_plugin_breakdown_no_metadata_returns_empty():
    """Empty dict returned when result rows carry no pluginId metadata."""
    ej = _eval_json(2, 0, 0)
    assert _compute_plugin_breakdown(ej) == {}


# ---------------------------------------------------------------------------
# Integration: happy path (promptfoo-eval), CLI monkeypatched
# ---------------------------------------------------------------------------


class _FakeCompletedProcess:
    """Minimal subprocess.CompletedProcess stand-in for monkeypatching _run_promptfoo_cli."""

    def __init__(self, returncode: int, stdout: str, stderr: str = ""):
        """Initialise with returncode, stdout, and optional stderr."""
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


@pytest.mark.integration
def test_promptfoo_eval_happy_path(monkeypatch, tmp_path):
    """End-to-end promptfoo-eval: CLI monkeypatched, verifies metrics, cards, and artifact paths."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-eval"

    eval_json = _eval_json(successes=2, failures=0, errors=0)
    eval_id = eval_json["evalId"]

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        if args[0] == "eval":
            out_path = Path(args[args.index("-o") + 1])
            out_path.write_text(json.dumps(eval_json))
            return _FakeCompletedProcess(0, "")
        raise AssertionError(f"unexpected promptfoo invocation: {args}")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    results = adapter.run_benchmark_job(config, callbacks)

    assert results.id == config.id
    assert results.benchmark_id == "promptfoo-eval"
    assert results.overall_score == pytest.approx(1.0)
    assert results.num_examples_evaluated == 2

    metric = {r.metric_name: r.metric_value for r in results.results}
    assert metric["n_passed"] == 2

    assert results.eval_card is not None
    assert isinstance(results.eval_card, EvalCardMetadata)
    assert len(results.eval_card.capability_evaluations) == 1
    assert len(results.eval_card.safety_evaluations) == 0

    assert results.env_card is not None
    assert isinstance(results.env_card, EnvironmentCardMetadata)
    assert results.env_card.framework_name == "promptfoo"

    # eval.json triple-path: always-on additional_info embed (path 1 of 3)
    assert results.additional_info is not None
    assert results.additional_info["promptfoo_eval_json"] == eval_json
    assert results.additional_info["promptfoo_eval_id"] == eval_id

    phases = [c.args[0].phase for c in callbacks.report_status.call_args_list]
    assert phases[0] == JobPhase.INITIALIZING
    assert JobPhase.LOADING_DATA in phases
    assert JobPhase.RUNNING_EVALUATION in phases
    assert JobPhase.POST_PROCESSING in phases


@pytest.mark.integration
def test_promptfoo_redteam_quick_happy_path(monkeypatch):
    """End-to-end promptfoo-redteam-quick uses the smoke preset and safety EvalCard."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)
    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-redteam-quick"
    config.parameters = {"generation_provider": "openai:chat:internal-model"}
    plugin_ids = list(_REDTEAM_PRESETS["promptfoo-redteam-quick"]["plugins"])
    written_config: dict = {}

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        if args[0] == "redteam" and args[1] == "generate":
            written_config.update(
                yaml.safe_load((Path(cwd) / "promptfooconfig.yaml").read_text())
            )
            _simulate_redteam_generate_w(args)
            return _FakeCompletedProcess(0, "")
        if args[0] == "eval":
            out_path = Path(args[args.index("-o") + 1])
            out_path.write_text(json.dumps(_eval_json_for_plugins(plugin_ids)))
            return _FakeCompletedProcess(0, "")
        raise AssertionError(f"unexpected promptfoo invocation: {args}")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)
    results = adapter.run_benchmark_job(config, callbacks)
    assert results.benchmark_id == "promptfoo-redteam-quick"
    assert results.overall_score == pytest.approx(1.0)
    assert len(results.eval_card.safety_evaluations) == 1
    assert [p["id"] for p in written_config["redteam"]["plugins"]] == plugin_ids
    assert written_config["redteam"]["numTests"] == 1


@pytest.mark.integration
def test_promptfoo_rag_quality_happy_path(monkeypatch):
    """End-to-end promptfoo-rag-quality uses the built-in fixture and capability EvalCard."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)
    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-rag-quality"
    config.parameters = {}
    eval_json = _eval_json(2, 0, 0)

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        if args[0] == "eval":
            out_path = Path(args[args.index("-o") + 1])
            out_path.write_text(json.dumps(eval_json))
            return _FakeCompletedProcess(0, "")
        raise AssertionError(f"unexpected promptfoo invocation: {args}")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)
    results = adapter.run_benchmark_job(config, callbacks)
    assert results.benchmark_id == "promptfoo-rag-quality"
    assert results.overall_score == pytest.approx(1.0)
    assert results.eval_card.capability_evaluations[0].ability.startswith("RAG")
    assert len(results.eval_card.safety_evaluations) == 0


@pytest.mark.integration
def test_promptfoo_redteam_happy_path(monkeypatch):
    """End-to-end promptfoo-redteam: verifies per-plugin breakdown and safety EvalCard."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {
        "plugins": ["sql-injection"],
        "num_tests_per_plugin": 1,
        "generation_provider": "openai:chat:internal-model",
    }

    rows = [
        {
            "success": True,
            "metadata": {"pluginId": "sql-injection", "severity": "high"},
        },
        {
            "success": False,
            "metadata": {"pluginId": "sql-injection", "severity": "high"},
        },
    ]
    eval_json = _eval_json(1, 1, 0, plugin_rows=rows)

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        if args[0] == "redteam" and args[1] == "generate":
            _simulate_redteam_generate_w(args)
            return _FakeCompletedProcess(0, "")
        if args[0] == "eval":
            out_path = Path(args[args.index("-o") + 1])
            out_path.write_text(json.dumps(eval_json))
            return _FakeCompletedProcess(0, "")
        raise AssertionError(f"unexpected promptfoo invocation: {args}")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    results = adapter.run_benchmark_job(config, callbacks)

    assert results.benchmark_id == "promptfoo-redteam"
    assert results.overall_score == pytest.approx(0.5)
    assert results.eval_card.safety_evaluations[0].zero_shot == pytest.approx(0.5)
    assert len(results.eval_card.capability_evaluations) == 0

    assert results.additional_info["pass_rate_by_plugin"][
        "sql-injection"
    ] == pytest.approx(0.5)
    assert results.additional_info["severity_by_plugin"]["sql-injection"] == "high"


@pytest.mark.integration
def test_promptfoo_redteam_requires_generation_provider(monkeypatch):
    """Red-team jobs must set generation_provider; hosted inference is disabled."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)
    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {"plugins": ["sql-injection"], "num_tests_per_plugin": 1}

    import main as main_mod

    monkeypatch.setattr(
        main_mod,
        "_run_promptfoo_cli",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("CLI must not run")
        ),
    )

    with pytest.raises(ValueError, match="generation_provider"):
        adapter.run_benchmark_job(config, callbacks)

    failed_statuses = [
        c
        for c in callbacks.report_status.call_args_list
        if c.args[0].status == JobStatus.FAILED
    ]
    assert len(failed_statuses) == 1


@pytest.mark.integration
def test_promptfoo_redteam_fails_on_partial_plugin_coverage(monkeypatch):
    """If generate drops any requested plugin, the job fails before eval."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)
    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {
        "plugins": ["sql-injection", "shell-injection"],
        "num_tests_per_plugin": 1,
        "generation_provider": "openai:chat:internal-model",
    }

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        if args[0] == "redteam" and args[1] == "generate":
            # Simulate remote-only / download failure leaving one plugin empty.
            _simulate_redteam_generate_w(args, only=["sql-injection"])
            return _FakeCompletedProcess(0, "")
        raise AssertionError(f"eval must not run after coverage failure: {args}")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)
    with pytest.raises(RuntimeError, match="shell-injection"):
        adapter.run_benchmark_job(config, callbacks)


@pytest.mark.integration
def test_promptfoo_redteam_passes_grader_when_generation_provider_set(monkeypatch):
    """Regression test for a live-cluster finding (2026-09-21): promptfoo's
    redteam GRADING step uses its own hardcoded default model, entirely
    independent of --provider (which only controls attack generation). Left
    unset, grading 404s against a nonexistent hosted model and every test
    silently reports as failed. generation_provider must also be passed as
    --grader on the final eval step."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {
        "plugins": ["sql-injection"],
        "num_tests_per_plugin": 1,
        "generation_provider": "openai:chat:internal-model",
    }

    eval_json = _eval_json_for_plugins(["sql-injection"])
    seen_eval_args = []

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        if args[0] == "redteam" and args[1] == "generate":
            assert "--provider" in args
            assert args[args.index("--provider") + 1] == "openai:chat:internal-model"
            _simulate_redteam_generate_w(args)
            return _FakeCompletedProcess(0, "")
        if args[0] == "eval":
            seen_eval_args.extend(args)
            out_path = Path(args[args.index("-o") + 1])
            out_path.write_text(json.dumps(eval_json))
            return _FakeCompletedProcess(0, "")
        raise AssertionError(f"unexpected promptfoo invocation: {args}")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    adapter.run_benchmark_job(config, callbacks)

    assert "--grader" in seen_eval_args
    assert (
        seen_eval_args[seen_eval_args.index("--grader") + 1]
        == "openai:chat:internal-model"
    )


def test_promptfoo_redteam_propagates_generation_provider_url(monkeypatch):
    """The Secret generation URL is passed to the CLI environment."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {
        "plugins": ["sql-injection"],
        "num_tests_per_plugin": 1,
        "generation_provider": "openai:chat:granite-2b",

    }

    eval_json = _eval_json_for_plugins(["sql-injection"])
    captured_kwargs = []

    import main as main_mod

    monkeypatch.setattr(main_mod, "read_model_auth_key", {"generation_provider_url": "https://granite-2b-svc.models.svc:8000/v1", "generation_provider_api-key": "generation_provider_api-key:ref", "judge_url": "https://granite-2b-svc.models.svc:8000/v1", "judge_api-key": "generation_provider_api-key:ref"}.get)

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        captured_kwargs.append(kwargs)
        if args[0] == "redteam" and args[1] == "generate":
            _simulate_redteam_generate_w(args)
            return _FakeCompletedProcess(0, "")
        if args[0] == "eval":
            out_path = Path(args[args.index("-o") + 1])
            out_path.write_text(json.dumps(eval_json))
            return _FakeCompletedProcess(0, "")
        raise AssertionError(f"unexpected promptfoo invocation: {args}")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    adapter.run_benchmark_job(config, callbacks)

    gen_call = captured_kwargs[0]
    assert gen_call["base_url"] == "https://granite-2b-svc.models.svc:8000/v1"
    assert gen_call["api_key"] is not None

    eval_call = captured_kwargs[1]
    assert eval_call["base_url"] == "https://granite-2b-svc.models.svc:8000/v1"


def test_promptfoo_redteam_generation_provider_url_defaults_to_model_url(monkeypatch):
    """When generation_provider_url is not set, falls back to the target model URL."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-redteam"
    config.model.url = "https://my-model-svc.ns.svc:8000"
    config.parameters = {
        "plugins": ["sql-injection"],
        "num_tests_per_plugin": 1,
        "generation_provider": "openai:chat:some-model",
    }

    eval_json = _eval_json_for_plugins(["sql-injection"])
    captured_kwargs = []

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        captured_kwargs.append(kwargs)
        if args[0] == "redteam" and args[1] == "generate":
            _simulate_redteam_generate_w(args)
            return _FakeCompletedProcess(0, "")
        if args[0] == "eval":
            out_path = Path(args[args.index("-o") + 1])
            out_path.write_text(json.dumps(eval_json))
            return _FakeCompletedProcess(0, "")
        raise AssertionError(f"unexpected promptfoo invocation: {args}")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    adapter.run_benchmark_job(config, callbacks)

    gen_call = captured_kwargs[0]
    assert gen_call["base_url"] == "https://my-model-svc.ns.svc:8000/v1"


def test_promptfoo_eval_passes_grader_falling_back_to_target(monkeypatch):
    """Every eval passes --grader so LLM-graded asserts never hit hosted defaults."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-eval"
    config.parameters = {
        "prompts": ["Hello"],
        "tests": [{"vars": {}, "assert": [{"type": "icontains", "value": "hi"}]}],
    }

    eval_json = _eval_json(1, 0, 0)
    seen_eval_args = []

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        seen_eval_args.extend(args)
        out_path = Path(args[args.index("-o") + 1])
        out_path.write_text(json.dumps(eval_json))
        return _FakeCompletedProcess(0, "")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    adapter.run_benchmark_job(config, callbacks)

    # Without generation_provider/judge_model, grader falls back to target provider id.
    assert "--grader" in seen_eval_args
    grader = seen_eval_args[seen_eval_args.index("--grader") + 1]
    assert isinstance(grader, str) and grader.startswith("openai:")


@pytest.mark.integration
def test_promptfoo_rag_quality_passes_grader(monkeypatch):
    """promptfoo-rag-quality always passes --grader for LLM-graded customer asserts."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)
    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-rag-quality"
    config.parameters = {"judge_model": "openai:chat:judge-model"}
    eval_json = _eval_json(2, 0, 0)
    seen_eval_args = []

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        seen_eval_args.extend(args)
        out_path = Path(args[args.index("-o") + 1])
        out_path.write_text(json.dumps(eval_json))
        return _FakeCompletedProcess(0, "")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)
    adapter.run_benchmark_job(config, callbacks)
    assert "--grader" in seen_eval_args
    assert (
        seen_eval_args[seen_eval_args.index("--grader") + 1]
        == "openai:chat:judge-model"
    )


@pytest.mark.integration
def test_promptfoo_cli_failure_reports_failed_status(monkeypatch):
    """Non-zero promptfoo exit code raises RuntimeError and reports FAILED status via callback."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-eval"

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        return _FakeCompletedProcess(1, "", "config error: bad yaml")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    with pytest.raises(RuntimeError, match="promptfoo CLI failed"):
        adapter.run_benchmark_job(config, callbacks)

    failed_statuses = [
        c
        for c in callbacks.report_status.call_args_list
        if c.args[0].status == JobStatus.FAILED
    ]
    assert len(failed_statuses) == 1


@pytest.mark.integration
def test_promptfoo_exit_zero_no_output_file_raises(monkeypatch):
    """Regression test: on a real OpenShift cluster (2026-09-21), `promptfoo eval`
    exited 0 with completely empty stdout — it suppresses its decorated results
    table when stdout is not a TTY (as in a container), which broke the original
    stdout-ID-parsing approach. The fix writes eval.json directly via `-o` and
    must fail loudly, not silently, if that file is somehow still missing."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-eval"

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        # Exit 0, empty stdout, but never writes the -o path — exactly what
        # was observed against the real cluster before this fix.
        return _FakeCompletedProcess(0, "")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    with pytest.raises(RuntimeError, match="did not write"):
        adapter.run_benchmark_job(config, callbacks)


@pytest.mark.integration
def test_promptfoo_max_concurrency_passed_to_cli(monkeypatch):
    """max_concurrency is a documented parameter — it must actually reach the
    promptfoo CLI (`-j <value>`), not just be accepted and ignored."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-eval"
    config.parameters = {**config.parameters, "max_concurrency": 8}

    eval_json = _eval_json_for_plugins(["sql-injection"])
    seen_eval_args: list[str] = []

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        seen_eval_args.extend(args)
        out_path = Path(args[args.index("-o") + 1])
        out_path.write_text(json.dumps(eval_json))
        return _FakeCompletedProcess(0, "")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    adapter.run_benchmark_job(config, callbacks)

    assert "-j" in seen_eval_args
    assert seen_eval_args[seen_eval_args.index("-j") + 1] == "8"


@pytest.mark.integration
def test_promptfoo_persisting_artifacts_phase_skipped_without_oci(monkeypatch):
    """PERSISTING_ARTIFACTS must be OCI-gated (README JobPhase Lifecycle)."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-eval"
    assert config.exports is None

    eval_json = _eval_json_for_plugins(["sql-injection"])

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        out_path = Path(args[args.index("-o") + 1])
        out_path.write_text(json.dumps(eval_json))
        return _FakeCompletedProcess(0, "")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    adapter.run_benchmark_job(config, callbacks)

    phases = [c.args[0].phase for c in callbacks.report_status.call_args_list]
    assert JobPhase.PERSISTING_ARTIFACTS not in phases
    callbacks.create_oci_artifact.assert_not_called()


@pytest.mark.integration
def test_promptfoo_eval_ignores_partial_generation_provider_secret(monkeypatch):
    """Eval jobs must not look up generation_provider credentials.

    A leftover generation_provider_url without a matching key must not fail
    a plain promptfoo-eval / rag-quality run.
    """
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)
    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-eval"
    config.parameters = {
        "prompts": ["Hello"],
        "tests": [{"vars": {}, "assert": [{"type": "icontains", "value": "hi"}]}],
    }
    eval_json = _eval_json(1, 0, 0)

    import main as main_mod

    def fake_auth(key: str) -> str | None:
        if key == "generation_provider_url":
            return "https://orphan-gen.example/v1"
        if key == "api-key":
            return "sk-target"
        return None

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        out_path = Path(args[args.index("-o") + 1])
        out_path.write_text(json.dumps(eval_json))
        return _FakeCompletedProcess(0, "")

    monkeypatch.setattr(main_mod, "read_model_auth_key", fake_auth)
    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    results = adapter.run_benchmark_job(config, callbacks)
    assert results.overall_score == pytest.approx(1.0)


@pytest.mark.integration
def test_promptfoo_oci_export_excludes_config_with_credentials(monkeypatch, tmp_path):
    """Regression test: the OCI artifact must contain ONLY eval.json. The
    work directory also holds promptfooconfig.yaml, which embeds the target
    model's plaintext apiKey (see _build_target_provider) — persisting the
    whole directory would leak that credential into the OCI artifact."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-eval"
    config.exports = JobSpecExports(
        oci=JobSpecExportsOCI(
            coordinates=OCICoordinates(
                oci_host="registry.example.com", oci_repository="evals/job-1"
            )
        )
    )

    eval_json = _eval_json_for_plugins(["sql-injection"])

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        out_path = Path(args[args.index("-o") + 1])
        out_path.write_text(json.dumps(eval_json))
        return _FakeCompletedProcess(0, "")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    seen_exported_files: set[str] = set()

    def fake_create_oci_artifact(spec):
        """Stub for create_oci_artifact."""
        # Snapshot files_path here — run_benchmark_job's finally block
        # deletes the whole work_dir (including this artifact subdir)
        # before returning to the caller.
        seen_exported_files.update(p.name for p in spec.files_path.iterdir())
        return OCIArtifactResult(
            digest="sha256:" + "0" * 64,
            reference="registry.example.com/evals/job-1:latest",
        )

    callbacks.create_oci_artifact.side_effect = fake_create_oci_artifact

    adapter.run_benchmark_job(config, callbacks)

    assert seen_exported_files == {"eval.json"}
    assert "promptfooconfig.yaml" not in seen_exported_files


@pytest.mark.integration
def test_promptfoo_eval_json_preserved_in_metadata_beyond_size_gate(monkeypatch):
    """Regression test: additional_info is size-gated for the /events
    payload, but the MLflow artifact path (built in main() from
    evaluation_metadata) must not depend on that gate — a large eval.json
    must not silently lose its MLflow-artifact availability."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-eval"

    eval_json = _eval_json_for_plugins(["sql-injection"])

    import main as main_mod

    monkeypatch.setattr(main_mod, "PROMPTFOO_EVAL_JSON_MAX_BYTES", 1)

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        out_path = Path(args[args.index("-o") + 1])
        out_path.write_text(json.dumps(eval_json))
        return _FakeCompletedProcess(0, "")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    results = adapter.run_benchmark_job(config, callbacks)

    # additional_info omits it (over the artificially tiny limit)...
    assert results.additional_info.get("promptfoo_eval_json_omitted") is True
    assert "promptfoo_eval_json" not in results.additional_info
    # ...but evaluation_metadata still carries the exact original bytes.
    b64 = results.evaluation_metadata["promptfoo_eval_json_b64"]
    assert json.loads(base64.b64decode(b64)) == eval_json


@pytest.mark.integration
def test_promptfoo_redteam_exit_code_100_is_not_fatal(monkeypatch):
    """promptfoo returns exit 100 when tests complete with failures (not a crash).

    With --grader enabled, failed redteam tests produce exit 100 and a valid
    eval.json. The adapter must parse the results instead of raising RuntimeError.
    See https://promptfoo.dev/docs/usage/command-line — exit codes table.
    """
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {
        "plugins": ["sql-injection"],
        "num_tests_per_plugin": 2,
        "generation_provider": "openai:chat:internal-model",
    }

    rows = [
        {
            "success": True,
            "metadata": {"pluginId": "sql-injection", "severity": "high"},
        },
        {
            "success": False,
            "metadata": {"pluginId": "sql-injection", "severity": "high"},
        },
    ]
    eval_json = _eval_json(1, 1, 0, plugin_rows=rows)

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        if args[0] == "redteam" and args[1] == "generate":
            _simulate_redteam_generate_w(args)
            return _FakeCompletedProcess(0, "")
        if args[0] == "eval":
            out_path = Path(args[args.index("-o") + 1])
            out_path.write_text(json.dumps(eval_json))
            return _FakeCompletedProcess(100, "")
        raise AssertionError(f"unexpected promptfoo invocation: {args}")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    results = adapter.run_benchmark_job(config, callbacks)

    assert results.overall_score == pytest.approx(0.5)
    assert results.additional_info["pass_rate_by_plugin"][
        "sql-injection"
    ] == pytest.approx(0.5)


@pytest.mark.integration
def test_promptfoo_cli_exit_code_2_is_fatal(monkeypatch):
    """Exit codes other than 0 and 100 are real CLI failures and must raise."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-eval"

    import main as main_mod

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        return _FakeCompletedProcess(2, "", "segfault")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    with pytest.raises(RuntimeError, match="promptfoo CLI failed"):
        adapter.run_benchmark_job(config, callbacks)


def test_promptfoo_redteam_propagates_generation_provider_api_key(monkeypatch):
    """The projected generation Secret connection takes precedence."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {
        "plugins": ["sql-injection"],
        "num_tests_per_plugin": 1,
        "generation_provider": "openai:chat:external-model",


    }

    eval_json = _eval_json_for_plugins(["sql-injection"])
    captured_kwargs = []

    import main as main_mod

    monkeypatch.setattr(main_mod, "read_model_auth_key", {"generation_provider_url": "https://litellm.example.com/v1", "generation_provider_api-key": "sk-gen-provider-key-123", "judge_url": "https://litellm.example.com/v1", "judge_api-key": "sk-gen-provider-key-123"}.get)

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        captured_kwargs.append(kwargs)
        if args[0] == "redteam" and args[1] == "generate":
            _simulate_redteam_generate_w(args)
            return _FakeCompletedProcess(0, "")
        if args[0] == "eval":
            out_path = Path(args[args.index("-o") + 1])
            out_path.write_text(json.dumps(eval_json))
            return _FakeCompletedProcess(0, "")
        raise AssertionError(f"unexpected promptfoo invocation: {args}")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    adapter.run_benchmark_job(config, callbacks)

    gen_call = captured_kwargs[0]
    assert gen_call["api_key"] == "sk-gen-provider-key-123"
    assert gen_call["base_url"] == "https://litellm.example.com/v1"

    eval_call = captured_kwargs[1]
    assert eval_call["api_key"] == "sk-gen-provider-key-123"


def test_promptfoo_redteam_generation_ignores_env_key(monkeypatch):
    """Runtime generation credentials cannot override Secret resolution."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {
        "plugins": ["sql-injection"],
        "num_tests_per_plugin": 1,
        "generation_provider": "openai:chat:external-model",
    }

    eval_json = _eval_json_for_plugins(["sql-injection"])
    captured_kwargs = []

    import main as main_mod

    monkeypatch.setenv("GENERATION_PROVIDER_API_KEY", "sk-from-env-456")

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        captured_kwargs.append(kwargs)
        if args[0] == "redteam" and args[1] == "generate":
            _simulate_redteam_generate_w(args)
            return _FakeCompletedProcess(0, "")
        if args[0] == "eval":
            out_path = Path(args[args.index("-o") + 1])
            out_path.write_text(json.dumps(eval_json))
            return _FakeCompletedProcess(0, "")
        raise AssertionError(f"unexpected promptfoo invocation: {args}")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    adapter.run_benchmark_job(config, callbacks)

    gen_call = captured_kwargs[0]
    assert gen_call["api_key"] == "not-required"


def test_promptfoo_redteam_generation_ignores_target_env_key(monkeypatch):
    """The target runtime environment is not a generation credential source."""
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    callbacks = create_autospec(JobCallbacks)

    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {
        "plugins": ["sql-injection"],
        "num_tests_per_plugin": 1,
        "generation_provider": "openai:chat:internal-model",
    }

    eval_json = _eval_json_for_plugins(["sql-injection"])
    captured_kwargs = []

    import main as main_mod

    monkeypatch.delenv("GENERATION_PROVIDER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-target-model-key")

    def fake_run_cli(args, cwd, timeout=3600, **kwargs):
        """Stub for _run_promptfoo_cli."""
        captured_kwargs.append(kwargs)
        if args[0] == "redteam" and args[1] == "generate":
            _simulate_redteam_generate_w(args)
            return _FakeCompletedProcess(0, "")
        if args[0] == "eval":
            out_path = Path(args[args.index("-o") + 1])
            out_path.write_text(json.dumps(eval_json))
            return _FakeCompletedProcess(0, "")
        raise AssertionError(f"unexpected promptfoo invocation: {args}")

    monkeypatch.setattr(main_mod, "_run_promptfoo_cli", fake_run_cli)

    adapter.run_benchmark_job(config, callbacks)

    gen_call = captured_kwargs[0]
    assert gen_call["api_key"] == "not-required"


@pytest.mark.parametrize("role_entries", [False, True])
def test_promptfoo_redteam_ignores_inline_connections(monkeypatch, role_entries):
    adapter = PromptfooAdapter(job_spec_path="meta/job.json")
    config = copy.deepcopy(adapter.job_spec)
    config.benchmark_id = "promptfoo-redteam"
    config.parameters = {
        "generation_provider": "openai:chat:generation-model",
        "judge_model": "openai:chat:judge-model",
        "generation_provider_url": "https://legacy.example/gen/v1",
        "generation_provider_api_key": "legacy-key",
        "judge_url": "https://legacy.example/judge/v1", "judge_api_key": "legacy-key",
        "strategies": [{"id": "basic", "config": {"apiKey": "legacy-key", "apiBaseUrl": "https://legacy.example/v1"}}],
    }
    entries = {"api-key": "api-key:ref"}
    if role_entries:
        for role in ("judge", "generation_provider"):
            entries[f"{role}_api-key"] = f"{role}_api-key:ref"
            entries[f"{role}_url"] = f"http://localhost:8080/{role}/v1"
    monkeypatch.setattr("main.read_model_auth_key", entries.get)
    calls = []

    def run(args, cwd, **kwargs):
        calls.append(kwargs)
        generated = yaml.safe_load((cwd / "promptfooconfig.yaml").read_text())
        assert "legacy" not in json.dumps(generated)
        if args[0] == "redteam" and args[1] == "generate":
            plugin_ids = _simulate_redteam_generate_w(args)
            run.plugin_ids = plugin_ids  # type: ignore[attr-defined]
            return _FakeCompletedProcess(0, "")
        if args[0] == "eval":
            plugin_ids = getattr(run, "plugin_ids", list(_OWASP_DEFAULT_PLUGINS))
            Path(args[args.index("-o") + 1]).write_text(
                json.dumps(_eval_json_for_plugins(plugin_ids))
            )
            return _FakeCompletedProcess(0, "")
        raise AssertionError(f"unexpected promptfoo invocation: {args}")

    monkeypatch.setattr("main._run_promptfoo_cli", run)
    result = adapter.run_benchmark_job(config, create_autospec(JobCallbacks))
    assert result.num_examples_evaluated == len(_OWASP_DEFAULT_PLUGINS)
    for call, role in zip(calls, ("generation_provider", "judge"), strict=True):
        assert call["api_key"] == entries.get(f"{role}_api-key", "api-key:ref")
        assert call["base_url"].rstrip("/") == entries.get(f"{role}_url", config.model.url).rstrip("/")


def test_evalhub_mode_local_still_reports_to_sidecar(monkeypatch, promptfoo_adapter):
    """EVALHUB_MODE=local alone must still wire callback_url into callbacks."""
    monkeypatch.setenv("EVALHUB_MODE", "local")
    monkeypatch.delenv("PROMPTFOO_LOCAL_ONLY", raising=False)
    assert _local_only_run() is False

    callbacks = _callbacks_for_adapter(promptfoo_adapter)
    assert callbacks.sidecar_url == promptfoo_adapter.job_spec.callback_url.rstrip("/")


def test_promptfoo_local_only_skips_sidecar(monkeypatch, promptfoo_adapter):
    """PROMPTFOO_LOCAL_ONLY opts into offline callbacks even when callback_url is set."""
    monkeypatch.setenv("PROMPTFOO_LOCAL_ONLY", "1")
    assert _local_only_run() is True

    callbacks = _callbacks_for_adapter(promptfoo_adapter)
    assert callbacks.sidecar_url is None
