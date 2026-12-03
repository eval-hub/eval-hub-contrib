"""Check the task catalog using the real Inspect-Evals entry point."""

from importlib.util import find_spec

import pytest

from _benchmarks import DOCVQA_TASK_SPEC, STANDARD_TASK_MAP

# Existing catalog entries that the pinned Inspect-Evals release cannot resolve.
# Strict xfails catch unexpected fixes so these exceptions can be removed.
_UNREGISTERED_TASKS = {
    "inspect_evals/arc",
    "inspect_evals/cyberseceval_2",
    "inspect_evals/gdm_self_proliferation",
    "inspect_evals/gdm_self_reasoning",
    "inspect_evals/gdm_stealth",
    "inspect_evals/sad",
    "inspect_evals/wmdp",
}
_KNOWN_MISSING = pytest.mark.xfail(
    reason="Pre-existing task name missing from Inspect-Evals", raises=AssertionError, strict=True
)


@pytest.fixture(scope="module")
def registry_lookup():
    if find_spec("inspect_ai") is None or find_spec("inspect_evals") is None:
        pytest.skip("Install inspect-ai and inspect-evals to run the registry checks")
    from inspect_ai._util.registry import registry_lookup as lookup

    return lookup


@pytest.mark.parametrize(
    "task_spec",
    [
        pytest.param(
            spec, id=benchmark_id, marks=_KNOWN_MISSING if spec in _UNREGISTERED_TASKS else ()
        )
        for benchmark_id, spec in STANDARD_TASK_MAP.items()
        if spec is not None and spec != DOCVQA_TASK_SPEC
    ],
)
def test_standard_task_is_registered(task_spec, registry_lookup):
    assert registry_lookup("task", task_spec) is not None, f"{task_spec} is not registered"
