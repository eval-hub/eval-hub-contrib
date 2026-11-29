"""The producer x difference-class matrix, checked against the suite itself.

The matrix is a promise about coverage: every row names the test that covers the
pair, and this module is what stops the promise rotting when a test is renamed
or a producer is added. It reads the collected test ids from pytest, so a row
pointing at a test that no longer exists is a failure rather than a stale note.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

ADAPTER_ROOT = Path(__file__).resolve().parent.parent
MATRIX_PATH = ADAPTER_ROOT / "producer_matrix.json"


def _matrix() -> dict:
    return json.loads(MATRIX_PATH.read_text())


def _collected_test_ids() -> set[str]:
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
        cwd=ADAPTER_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return {
        line.strip()
        for line in completed.stdout.splitlines()
        if "::" in line and not line.startswith(" ")
    }


def test_matrix_covers_every_producer_and_difference_class():
    matrix = _matrix()
    producers = {row["producer"] for row in matrix["rows"]}
    classes = set(matrix["difference_classes"])

    assert producers, "the matrix must name at least one producer"
    pairs = {(row["producer"], row["difference_class"]) for row in matrix["rows"]}
    # A pair may have more than one row (one facet, one test), but no test may be
    # claimed twice: a duplicate is a row that was not updated when its test was.
    test_ids = [row["test_id"] for row in matrix["rows"] if row.get("test_id")]
    assert len(test_ids) == len(set(test_ids)), (
        "a test id is claimed by more than one row"
    )

    missing = [
        (producer, difference_class)
        for producer in sorted(producers)
        for difference_class in sorted(classes)
        if (producer, difference_class) not in pairs
    ]
    assert not missing, f"matrix is missing rows for {missing}"

    unknown = [
        row["difference_class"]
        for row in matrix["rows"]
        if row["difference_class"] not in classes
    ]
    assert not unknown, f"rows name an undeclared difference class: {unknown}"


def test_every_matrix_row_resolves_to_a_collected_test():
    collected = _collected_test_ids()
    unresolved = []

    for row in _matrix()["rows"]:
        if row["disposition"] == "unvalidated":
            continue
        test_id = row.get("test_id")
        if test_id not in collected:
            unresolved.append(f"{row['producer']}/{row['difference_class']}: {test_id}")

    assert not unresolved, (
        "matrix rows point at tests that are not collected:\n" + "\n".join(unresolved)
    )


def test_unvalidated_rows_are_named_dated_and_deliberate():
    """An unvalidated row is a recorded gap, not a silent one.

    Recorded gaps are allowed only for a producer named here. That allow-list is
    the policy switch for admitting an `unvalidated` row at all: adding a
    producer to it is a deliberate decision rather than something a contributor
    can do by editing the matrix alone.
    """
    allowed_producers = {"Training Hub"}
    problems = []

    for row in _matrix()["rows"]:
        label = f"{row['producer']}/{row['difference_class']}"
        if row["disposition"] == "unvalidated":
            if row["producer"] not in allowed_producers:
                problems.append(
                    f"{label}: {row['producer']} is not allowed to be unvalidated"
                )
            if row.get("test_id"):
                problems.append(f"{label}: an unvalidated row cannot claim a test")
            if not str(row.get("reason", "")).strip():
                problems.append(f"{label}: an unvalidated row must say why")
            recorded = row.get("recorded")
            if not isinstance(recorded, str) or not re.fullmatch(
                r"\d{4}-\d{2}-\d{2}", recorded
            ):
                problems.append(
                    f"{label}: an unvalidated row must record the date it was accepted"
                )
            else:
                date.fromisoformat(recorded)
        elif row["disposition"] not in {"validated", "mechanism"}:
            problems.append(f"{label}: unknown disposition {row['disposition']!r}")

    assert not problems, "\n".join(problems)


def test_matrix_declares_its_dispositions_and_classes():
    matrix = _matrix()
    assert set(matrix["dispositions"]) == {"validated", "mechanism", "unvalidated"}
    used = {row["disposition"] for row in matrix["rows"]}
    assert used <= set(matrix["dispositions"])


@pytest.mark.parametrize(
    "name", ["nemo_gym_joining", "nemo_gym_provenance", "nemo_gym_field_handling"]
)
def test_validated_nemo_gym_rows_have_a_committed_fixture(name):
    """A row claimed as validated for NeMo Gym must have fixtures behind it."""
    root = ADAPTER_ROOT / "tests" / "fixtures" / name
    assert (root / "manifest.jsonl").is_file(), f"{name} has no manifest"
    assert list(root.glob("*.json")), f"{name} has no trajectories"
