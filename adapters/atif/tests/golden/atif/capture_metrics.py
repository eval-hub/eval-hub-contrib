"""Capture the golden metric values the shipped ATIF adapter build produces.

The values under ``tests/golden/atif/`` are not aspirations: they are what a
specific published image did with these fixtures, captured from the commit that
image was built from. Re-capture only when the change is intended, and update
the provenance block with the new tag, digest and commit — the test fails
otherwise, which is the point.

Usage, from ``adapters/atif`` inside a checkout of the shipped commit, with the
fixtures present:

    python tests/golden/atif/capture_metrics.py --commit <sha> --tag <tag> --digest <sha256:...>

The judge is the suite's own deterministic stand-in (``install_judge``), so the
capture and the test ask the adapter the same questions.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ADAPTER_ROOT = Path(__file__).resolve().parents[3]
GOLDEN_ROOT = Path(__file__).resolve().parent

CASES: dict[str, Path] = {
    "harbor": ADAPTER_ROOT / "tests" / "fixtures" / "harbor-timeout.trajectory.json",
    "nemo_gym_joining": ADAPTER_ROOT / "tests" / "fixtures" / "nemo_gym_joining",
    "nemo_gym_field_handling": ADAPTER_ROOT
    / "tests"
    / "fixtures"
    / "nemo_gym_field_handling",
}

METADATA_KEYS = (
    "atif_complete",
    "atif_failed_trajectory_count",
    "atif_invalid_input_count",
    "atif_unscored_trajectory_count",
)


class _Patch:
    """The slice of pytest's monkeypatch that the suite's judge installer uses."""

    def setattr(self, target: Any, name: str, value: Any) -> None:
        setattr(target, name, value)


def _judge_installer():
    if str(ADAPTER_ROOT / "tests") not in sys.path:
        sys.path.insert(0, str(ADAPTER_ROOT / "tests"))
    from test_review_regressions import install_judge

    return install_judge


def _capture_case(name: str, source: Path, workspace: Path) -> dict[str, Any]:
    for entry in (ADAPTER_ROOT / "tests", ADAPTER_ROOT):
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))

    from evalhub.adapter import JobSpec
    from test_adapter import JOB_SPEC_PATH, FakeCallbacks

    from main import ATIFAdapter

    payload = json.loads((ADAPTER_ROOT / "meta" / "job.json").read_text())
    candidate = Path(payload["parameters"]["trajectory_path"])
    payload["parameters"]["trajectory_path"] = str(
        candidate if candidate.is_absolute() else (ADAPTER_ROOT / candidate).resolve()
    )
    job_spec = JobSpec.model_validate(payload)

    target = workspace / name
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        # Keep the producer's file name: the adapter keys a single-file input on
        # a .json suffix.
        target.mkdir(parents=True, exist_ok=True)
        target = target / source.name
        shutil.copy2(source, target)
    job_spec.parameters.update(trajectory_path=str(target))

    adapter = ATIFAdapter(job_spec_path=JOB_SPEC_PATH)
    _judge_installer()(adapter, _Patch())
    callbacks = FakeCallbacks()
    result = adapter.run_benchmark_job(job_spec, callbacks)
    metadata = callbacks.mlflow.calls[0][0].evaluation_metadata

    return {
        "metrics": {
            metric.metric_name: metric.metric_value for metric in result.results
        },
        "overall_score": result.overall_score,
        "num_examples_evaluated": result.num_examples_evaluated,
        "metadata": {key: metadata[key] for key in METADATA_KEYS},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--digest", required=True)
    args = parser.parse_args()

    workspace = Path(tempfile.mkdtemp(prefix="atif-golden-"))
    for name, source in CASES.items():
        captured = _capture_case(name, source, workspace)
        document = {
            "_provenance": {
                "image": f"quay.io/evalhub/community-atif:{args.tag}",
                "digest": args.digest,
                "commit": args.commit,
                "judge": "tests/test_review_regressions.py::install_judge",
                "recapture": (
                    "python tests/golden/atif/capture_metrics.py "
                    f"--commit {args.commit} --tag {args.tag} --digest {args.digest}"
                ),
            },
            **captured,
        }
        target = GOLDEN_ROOT / f"{name}.json"
        target.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
        print(f"captured {target.relative_to(ADAPTER_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
