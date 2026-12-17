"""Shared fixtures: golden reports, a stub skillevaluator CLI, a staged skill and an adapter factory."""

import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

# Add the adapter directory to sys.path so `from main import ...` works.
ADAPTER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ADAPTER_DIR))

from evalhub.adapter import JobCallbacks

import _runner
import _skill_source
from main import SkillEvaluatorAdapter

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def pytest_configure(config):
    """Register the custom markers used by this suite."""
    config.addinivalue_line(
        "markers", "integration: integration tests for adapter plumbing"
    )
    config.addinivalue_line(
        "markers",
        "live_cli: runs the real skillevaluator and skillspector CLIs (deselected when they are not installed)",
    )


def load_report(name: str) -> dict:
    """Load a recorded (redacted) CLI report from ``tests/fixtures/reports``."""
    return json.loads((FIXTURES / "reports" / f"{name}.json").read_text())


@pytest.fixture()
def report():
    """Expose ``load_report`` as a fixture."""
    return load_report


@pytest.fixture()
def mock_callbacks():
    """Return an autospecced ``JobCallbacks`` that records status updates and artifact uploads."""
    return create_autospec(JobCallbacks)


@pytest.fixture()
def staged_skill(tmp_path, monkeypatch):
    """Stage a minimal skill under a temp /test_data and point the adapter at it."""
    root = tmp_path / "test_data"
    skill = root / "my-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: my-skill\ndescription: x\n---\n# x\n")
    monkeypatch.setattr(_skill_source, "TEST_DATA_DIR", str(root))
    return skill


@pytest.fixture()
def stub_cli(tmp_path, monkeypatch):
    """Factory for a fake ``skillevaluator`` executable that emits a canned report.

    The stub honours the real CLI contract: ``<command> ... PATH -r json -o DIR``,
    writes one JSON file into DIR, exits with the given code. It also records the
    names of the environment variables it received (``_env_keys``) and its argv
    (``_argv``) inside the report so tests can assert on isolation.
    """

    def make(
        report_name: str,
        *,
        exit_code: int = 0,
        report_override: dict | None = None,
        sleep: float = 0.0,
    ):
        """Install a stub CLI that replays ``report_name``, point ``SKILLEVALUATOR_BIN`` at it and return its path."""
        data = (
            report_override if report_override is not None else load_report(report_name)
        )
        stub = tmp_path / "skillevaluator-stub"
        stub.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys, time\n"
            "if sys.argv[1:] == ['--version']:\n"
            "    print('skillevaluator, version 9.9.9'); sys.exit(0)\n"
            f"time.sleep({sleep})\n"
            f"data = json.loads({json.dumps(json.dumps(data))})\n"
            "data['_env_keys'] = sorted(os.environ)\n"
            "data['_argv'] = sys.argv[1:]\n"
            "out = sys.argv[sys.argv.index('-o') + 1]\n"
            "os.makedirs(out, exist_ok=True)\n"
            "open(os.path.join(out, 'report.json'), 'w').write(json.dumps(data))\n"
            f"sys.exit({exit_code})\n"
        )
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("SKILLEVALUATOR_BIN", str(stub))
        return stub

    return make


@pytest.fixture()
def adapter_for(tmp_path):
    """Build an adapter whose JobSpec uses ``benchmark_id`` and ``parameters``."""

    def build(
        benchmark_id: str,
        parameters: dict | None = None,
        exports: dict | None = None,
        model: dict | None = None,
    ):
        """Create an adapter for ``benchmark_id`` with the given parameters, exports and model."""
        spec = json.loads((ADAPTER_DIR / "meta" / "job.json").read_text())
        spec["benchmark_id"] = benchmark_id
        spec["parameters"] = parameters or {}
        if exports:
            spec["exports"] = exports
        if model:
            spec["model"] = model
        path = tmp_path / "job.json"
        path.write_text(json.dumps(spec))
        return SkillEvaluatorAdapter(job_spec_path=str(path))

    return build


def have_live_clis() -> bool:
    """Return True when the real SkillEvaluator and SkillSpector executables are available."""
    try:
        _runner.find_cli()
    except _runner.RunnerError:
        return False
    return bool(os.environ.get("SKILLEVALUATOR_SKILLSPECTOR_PATH"))


@pytest.fixture()
def stub_cli_router(tmp_path, monkeypatch):
    """Factory for a stub CLI that replays a canned report per subcommand.

    The stub reads ``sys.argv[1]`` (the subcommand: ``quality-check``,
    ``rubric-eval``, ``context-optimization-check``, ``similarity-check`` ...)
    and writes the matching golden report into the ``-o`` directory. Every
    invocation is appended as one JSON line to ``<tmp>/skillevaluator-stub-router.log``
    with its argv and environment variable names, so tests can assert what ran.
    """

    def make(
        reports: dict[str, str],
        *,
        exit_codes: dict[str, int] | None = None,
        report_overrides: dict[str, dict] | None = None,
    ):
        payload = {sub: load_report(name) for sub, name in reports.items()}
        if report_overrides:
            payload.update(report_overrides)
        codes = exit_codes or {}
        log_path = tmp_path / "skillevaluator-stub-router.log"
        stub = tmp_path / "skillevaluator-stub-router"
        script = f"""#!/usr/bin/env python3
import json, os, sys
payload = json.loads({json.dumps(json.dumps(payload))})
codes = json.loads({json.dumps(json.dumps(codes))})
LOG = {json.dumps(str(log_path))}
if sys.argv[1:] == ['--version']:
    print('skillevaluator, version 9.9.9')
    sys.exit(0)
sub = sys.argv[1]
with open(LOG, 'a', encoding='utf-8') as handle:
    handle.write(json.dumps({{'argv': sys.argv[1:], '_env_keys': sorted(os.environ)}}) + chr(10))
if sub not in payload:
    print('unexpected subcommand: ' + sub, file=sys.stderr)
    sys.exit(2)
data = payload[sub]
out = sys.argv[sys.argv.index('-o') + 1]
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, 'report.json'), 'w') as handle:
    json.dump(data, handle)
sys.exit(codes.get(sub, 0))
"""
        stub.write_text(script)
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("SKILLEVALUATOR_BIN", str(stub))
        return SimpleNamespace(path=stub, log=log_path)

    return make


def read_stub_log(stub):
    """Return the list of invocations recorded by a router stub (``SimpleNamespace``)."""
    path = getattr(stub, "log", None)
    if path is None or not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
