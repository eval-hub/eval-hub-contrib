"""Golden regression against the shipped ATIF adapter build, and an unscored case.

The values under ``tests/golden/atif/`` were captured from the commit the pinned
image was built from (`community-atif:v1.1.0-alpha.1`, commit `50deea0`), so a
failure here means the adapter's numbers moved away from a published artefact —
not that the test was written to match whatever the code does today.

Both halves of this module exist for HLR-7: a committed golden result per
producer, and an unscored case built from a real producer trajectory rather than
from a synthetic one.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from test_adapter import JOB_SPEC_PATH, FakeCallbacks
from test_review_regressions import install_judge

from main import ATIFAdapter, JudgeResponseError

ADAPTER_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
GOLDEN_ROOT = Path(__file__).resolve().parent / "golden" / "atif"

# What each captured case is run against. The capture script keeps the same
# mapping; a golden file with no input here is a capture that outlived its case.
CASES = {
    "harbor": FIXTURES / "harbor-timeout.trajectory.json",
    "nemo_gym_joining": FIXTURES / "nemo_gym_joining",
    "nemo_gym_field_handling": FIXTURES / "nemo_gym_field_handling",
}

# Metrics that carry a score. The eval-hub aggregate is float32 downstream, so
# the overall score is compared within a tolerance; the rest are compared exactly.
SCORE_METRICS = (
    "atif_overall_score",
    "atif_trajectory_count",
    "atif_manifest_entry_count",
    "atif_failure_categorization_rate",
)
SCORE_TOLERANCE = 1e-6


@pytest.fixture
def adapter():
    return ATIFAdapter(job_spec_path=JOB_SPEC_PATH)


def _golden(name: str) -> dict:
    return json.loads((GOLDEN_ROOT / f"{name}.json").read_text())


def _materialize(source: Path, destination: Path) -> Path:
    if source.is_dir():
        shutil.copytree(source, destination)
        return destination
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / source.name
    shutil.copy2(source, target)
    return target


def _metrics(result):
    return {metric.metric_name: metric.metric_value for metric in result.results}


def test_every_golden_file_has_a_case_and_a_capture_story():
    captured = {path.stem for path in GOLDEN_ROOT.glob("*.json")}
    assert captured == set(CASES), (
        f"golden files and cases disagree: {sorted(captured)} vs {sorted(CASES)}"
    )

    provenance = {name: _golden(name)["_provenance"] for name in CASES}
    artefacts = {
        (item["image"], item["digest"], item["commit"]) for item in provenance.values()
    }
    assert len(artefacts) == 1, (
        f"golden files were captured from different builds: {artefacts}"
    )

    image, digest, commit = artefacts.pop()
    assert image.startswith("quay.io/evalhub/community-atif:")
    assert digest.startswith("sha256:")
    assert len(commit) == 40, "the commit must be the full sha, resolved from the image"
    for item in provenance.values():
        assert item["judge"].endswith("::install_judge")
        assert "--commit" in item["recapture"]


@pytest.mark.parametrize("name", sorted(CASES))
def test_golden_metrics_match_the_shipped_build(
    adapter, job_spec, tmp_path, monkeypatch, name
):
    install_judge(adapter, monkeypatch)
    job_spec.parameters.update(
        trajectory_path=str(_materialize(CASES[name], tmp_path / name))
    )

    callbacks = FakeCallbacks()
    result = adapter.run_benchmark_job(job_spec, callbacks)
    golden = _golden(name)
    metrics = _metrics(result)

    assert set(metrics) == set(golden["metrics"]), (
        "the metric contract moved; a new or dropped metric needs a fresh capture"
    )
    for metric_name, expected in golden["metrics"].items():
        if metric_name == "atif_overall_score":
            assert metrics[metric_name] == pytest.approx(expected, abs=SCORE_TOLERANCE)
        else:
            assert metrics[metric_name] == expected, (
                f"{metric_name} drifted from the shipped build"
            )

    assert result.overall_score == pytest.approx(
        golden["overall_score"], abs=SCORE_TOLERANCE
    )
    assert result.num_examples_evaluated == golden["num_examples_evaluated"]

    metadata = callbacks.mlflow.calls[0][0].evaluation_metadata
    assert {key: metadata[key] for key in golden["metadata"]} == golden["metadata"]


@pytest.mark.parametrize("name", sorted(CASES))
def test_golden_case_publishes_a_non_zero_score(
    adapter, job_spec, tmp_path, monkeypatch, name
):
    """A golden that captured zeroes would pin nothing worth regressing."""
    install_judge(adapter, monkeypatch)
    job_spec.parameters.update(
        trajectory_path=str(_materialize(CASES[name], tmp_path / name))
    )

    metrics = _metrics(adapter.run_benchmark_job(job_spec, FakeCallbacks()))

    for metric_name in SCORE_METRICS:
        if metric_name in metrics:
            assert metrics[metric_name] > 0.0, f"{name} published a zero {metric_name}"


def test_harbor_timeout_trajectory_is_unscored_when_scoring_never_completes(
    adapter, job_spec, monkeypatch
):
    """A producer's own trajectory, unscored — not a synthetic stand-in.

    The Harbour timeout run is the real producer file. When the judge never
    answers, nothing about it can be scored, so no overall score may be
    published: an unusable run is not a zero.
    """

    async def failing_judge(_payload):
        raise JudgeResponseError("judge unavailable")

    monkeypatch.setattr(adapter, "_judge_call", failing_judge)
    job_spec.parameters.update(
        trajectory_path=str(FIXTURES / "harbor-timeout.trajectory.json"),
        partial_result_policy="skip_failed_trajectory",
    )

    callbacks = FakeCallbacks()
    result = adapter.run_benchmark_job(job_spec, callbacks)

    metrics = _metrics(result)
    assert "atif_overall_score" not in metrics
    assert metrics["atif_trajectory_count"] == 0.0
    assert result.overall_score is None
    assert result.num_examples_evaluated == 0

    metadata = callbacks.mlflow.calls[0][0].evaluation_metadata
    assert metadata["atif_complete"] is False
    assert metadata["atif_failed_trajectory_count"] == 1
    assert metadata["atif_invalid_input_count"] == 0
    # The report still names what it could not score, so an operator can find
    # the producer file behind the missing number.
    report = metadata["atif_trajectory_metadata"][0]
    assert report["atif_schema_version"] == "ATIF-v1.6"
    assert report["trajectory_id"].startswith("sha256:")
