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

# What the matrix has to reach, kept here rather than read from the matrix: a
# matrix that drops a producer, or a whole difference class, must fail instead of
# lowering its own bar. Widening coverage means editing these tuples on purpose.
REQUIRED_PRODUCERS = ("Harbor", "NeMo Gym", "Training Hub")
REQUIRED_DIFFERENCE_CLASSES = ("field_handling", "joining_and_naming", "provenance")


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


def _coverage_problems(matrix: dict) -> list[str]:
    """Everything wrong with a matrix's shape, independent of its file's contents.

    Takes the matrix as an argument so the omissions this exists to catch can be
    tested directly instead of only being reasoned about.
    """
    problems: list[str] = []
    rows = matrix.get("rows", [])
    declared_classes = set(matrix.get("difference_classes", {}))
    required_classes = set(REQUIRED_DIFFERENCE_CLASSES)
    required_producers = set(REQUIRED_PRODUCERS)

    problems.extend(
        f"matrix does not declare required difference class {name!r}"
        for name in sorted(required_classes - declared_classes)
    )
    problems.extend(
        f"matrix declares undeclared difference class {name!r}; add it to REQUIRED_DIFFERENCE_CLASSES"
        for name in sorted(declared_classes - required_classes)
    )

    producers = {row["producer"] for row in rows}
    problems.extend(
        f"matrix has no row for required producer {name!r}"
        for name in sorted(required_producers - producers)
    )
    problems.extend(
        f"matrix names producer {name!r}; add it to REQUIRED_PRODUCERS"
        for name in sorted(producers - required_producers)
    )

    pairs = {(row["producer"], row["difference_class"]) for row in rows}
    problems.extend(
        f"matrix has no row for {producer}/{difference_class}"
        for producer in sorted(required_producers)
        for difference_class in sorted(required_classes)
        if (producer, difference_class) not in pairs
    )

    problems.extend(
        f"row {row['producer']}/{row['difference_class']} names an undeclared difference class"
        for row in rows
        if row["difference_class"] not in required_classes
    )

    # A pair may have more than one row (one facet, one test), but no test may be
    # claimed twice: a duplicate is a row that was not updated when its test was.
    test_ids = [row["test_id"] for row in rows if row.get("test_id")]
    duplicated = sorted(
        {test_id for test_id in test_ids if test_ids.count(test_id) > 1}
    )
    problems.extend(
        f"test id claimed by more than one row: {test_id}" for test_id in duplicated
    )

    return problems


def _disposition_problems(matrix: dict) -> list[str]:
    """An unvalidated row is a recorded gap, not a silent one.

    Recorded gaps are allowed only for a producer named here. That allow-list is
    the policy switch for admitting an `unvalidated` row at all: adding a
    producer to it is a deliberate decision rather than something a contributor
    can do by editing the matrix alone.
    """
    allowed_producers = {"Training Hub"}
    problems: list[str] = []

    for row in matrix.get("rows", []):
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

    return problems


def test_matrix_covers_every_required_producer_and_difference_class():
    problems = _coverage_problems(_matrix())
    assert not problems, "\n".join(problems)


def test_coverage_check_detects_a_matrix_that_drops_a_producer():
    """Removing a producer's rows lowers the bar unless the check is independent."""
    matrix = _matrix()
    matrix["rows"] = [row for row in matrix["rows"] if row["producer"] != "Harbor"]

    problems = _coverage_problems(matrix)

    assert "matrix has no row for required producer 'Harbor'" in problems
    assert any("Harbor/joining_and_naming" in problem for problem in problems)


def test_coverage_check_detects_a_matrix_that_drops_a_difference_class():
    """Removing a class, and every row for it, is the other way to shrink coverage."""
    matrix = _matrix()
    matrix["difference_classes"].pop("provenance")
    matrix["rows"] = [
        row for row in matrix["rows"] if row["difference_class"] != "provenance"
    ]

    problems = _coverage_problems(matrix)

    assert "matrix does not declare required difference class 'provenance'" in problems
    assert any("NeMo Gym/provenance" in problem for problem in problems)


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
    problems = _disposition_problems(_matrix())
    assert not problems, "\n".join(problems)


def test_an_unvalidated_row_outside_the_allow_list_is_rejected():
    matrix = _matrix()
    row = next(row for row in matrix["rows"] if row["disposition"] == "unvalidated")
    row["producer"] = "Harbor"

    problems = _disposition_problems(matrix)

    assert any(
        "Harbor is not allowed to be unvalidated" in problem for problem in problems
    )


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
