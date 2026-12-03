"""Map the adapters a pull request changes to the k8s-tests checks that cover them.

The end-to-end workflow runs the Kind harness only for an adapter the pull request
touches, so this is where that decision is made. `COVERAGE` is the whole list: an
adapter with no entry has no k8s-tests section yet, and is reported as not covered
rather than silently skipped, so a pull request that changes it still says so on the
run page.

Reads `BASE_REF` (the pull request's base branch, normally `github.base_ref`) or
`ADAPTER` (a manual run of one adapter), and writes the matrix the workflow expands,
plus its length, to `$GITHUB_OUTPUT` when that is set. Without it the matrix goes to
stdout, so the same script run by hand shows what a branch would trigger.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

# The adapters the k8s-tests harness has an end-to-end section for, and how to reach it:
# `section` is the value for `k8s-tests test --section`, and `image_flag` is the setting
# that names the adapter image `up` builds from this checkout and loads into Kind (used
# as `--<image_flag>`). Add a line when the section lands in
# trustyai-explainability/k8s-tests, and nothing else here has to change.
COVERAGE: dict[str, dict[str, str]] = {
    "atif": {"section": "adapters-atif", "image_flag": "atif-img"},
    "mteb": {"section": "adapters-mteb", "image_flag": "mteb-img"},
}

SAFE_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")

# The only repository whose pull requests run these checks. A fork, or a midstream or
# downstream copy of this repository, gets a notice instead of a Kind cluster: the
# operators and the harness are cloned from their own upstreams, so a copy running this
# would be testing something nobody asked it to test, on someone else's minutes.
UPSTREAM = "eval-hub/eval-hub-contrib"

# A pull request from a fork builds an adapter image from the contributor's own
# Containerfile and submits real jobs with it, so a maintainer opts in per pull request.
OK_TO_TEST = "ok-to-test"


def refusal() -> str | None:
    """Why the checks must not run here, or None when they may.

    Read from `BASE_REPO`, `HEAD_REPO` and `LABELS`, so the whole policy is testable
    without a pull request.
    """
    base = (os.environ.get("BASE_REPO") or "").strip()
    head = (os.environ.get("HEAD_REPO") or "").strip()
    labels = {label.strip() for label in (os.environ.get("LABELS") or "").split(",") if label.strip()}
    if base and base != UPSTREAM:
        return f"::notice title=k8s-tests scope::These checks run only in {UPSTREAM}; nothing ran in {base}."
    if head and base and head != base and OK_TO_TEST not in labels:
        return (
            f"::notice title=k8s-tests from a fork::This pull request comes from {head}. "
            f"A maintainer adds the {OK_TO_TEST} label to run the end-to-end checks; nothing ran without it."
        )
    return None


def changed_adapter_dirs(base_ref: str) -> list[str]:
    """The adapter directories this branch changes, deletions included.

    A deleted file still means the adapter changed - dropping `main.py` has to run the
    checks - so only an adapter whose directory is gone is skipped, because there is no
    image left to build.
    """
    diff = subprocess.run(
        ["git", "diff", "--name-only", f"origin/{base_ref}...HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    names: set[str] = set()
    gone: set[str] = set()
    for path in diff.stdout.splitlines():
        parts = path.split("/")
        if len(parts) >= 3 and parts[0] == "adapters":
            if not SAFE_NAME.match(parts[1]):
                print(f"::warning::Skipping suspicious adapter dir name: {parts[1]!r}")
                continue
            if (Path("adapters") / parts[1]).is_dir():
                names.add(parts[1])
            else:
                gone.add(parts[1])
    for name in sorted(gone):
        print(f"adapters/{name}: gone from this branch, so there is no image to build and no check to run.")
    return sorted(names)


def main() -> int:
    refused = refusal()
    if refused:
        print(refused)
        write_output("[]", 0)
        return 0

    adapter = (os.environ.get("ADAPTER") or "").strip()
    if adapter:
        if not SAFE_NAME.match(adapter) or adapter not in COVERAGE:
            covered = ", ".join(sorted(COVERAGE))
            print(f"::error::adapters/{adapter} has no k8s-tests section; covered adapters: {covered}.")
            return 1
        changed = [adapter]
        print(f"Manual run for adapters/{adapter}.")
    else:
        base_ref = (os.environ.get("BASE_REF") or "").strip()
        if not base_ref:
            print("::error::BASE_REF (the pull request's base branch) is not set.")
            return 1
        changed = changed_adapter_dirs(base_ref)
        if changed:
            print(f"Changed adapters: {', '.join(changed)}")
        else:
            print("No adapter changed.")

    covered = [name for name in changed if name in COVERAGE]
    uncovered = [name for name in changed if name not in COVERAGE]
    if uncovered:
        print(
            "::notice title=k8s-tests coverage::"
            + ", ".join(f"adapters/{name}" for name in uncovered)
            + " changed but has no k8s-tests end-to-end section, so no check ran for it. "
            + "See CONTRIBUTING.md."
        )

    entries = [{"adapter": name, **COVERAGE[name]} for name in covered]
    if entries:
        print("Running: " + ", ".join(f"{entry['adapter']} (--section {entry['section']})" for entry in entries))
    else:
        print("No changed adapter has an end-to-end section; the matrix is empty.")

    write_output(json.dumps(entries), len(entries))
    return 0


def write_output(matrix: str, count: int) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        print(f"matrix={matrix}")
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"matrix={matrix}\n")
        handle.write(f"count={count}\n")


if __name__ == "__main__":
    sys.exit(main())
