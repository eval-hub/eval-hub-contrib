"""ToolEval sample serialization, adapted from FollowBench's sample helper.

Uploads remain owned by main.py so legacy trajectories and nested artifact paths
are preserved. ToolEval sample persistence is opt-in.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from evalhub.adapter import JobSpec


def sample_results_enabled(config: JobSpec) -> bool:
    """Validate ToolEval's default-disabled sample flag before any network calls."""
    enabled = (config.parameters or {}).get("save_sample_results", False)
    if type(enabled) is not bool:
        raise ValueError("parameters.save_sample_results must be a boolean")
    return enabled


def write_sample_results(
    directory: Path, records: list[dict], metric: str, expected_ids: list[str]
) -> dict[str, bytes]:
    """Write canonical samples/manifest after checking selected-task coverage."""
    identities = [row.get("sample_id") for row in records]
    if not identities or identities != expected_ids:
        raise ValueError("ToolEval exported sample IDs do not match selected task IDs")
    if any(not isinstance(ident, str) or not ident.strip() for ident in identities):
        raise ValueError("Sample results require nonempty string sample IDs")
    if len(set(identities)) != len(identities):
        raise ValueError("Sample results require unique sample IDs")
    if any(
        type(row.get("prediction")) not in (int, float)
        or not math.isfinite(row["prediction"])
        for row in records
    ):
        raise ValueError("Sample results require finite numeric predictions")
    payload = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records
    ).encode("utf-8")
    manifest = json.dumps(
        {"primary_score": {"metric": metric}, "estimand": "mean"}
    ).encode("utf-8")
    files = {"sample_results.jsonl": payload, "manifest.json": manifest}
    directory.mkdir(parents=True)
    for name, content in files.items():
        (directory / name).write_bytes(content)
    return files
