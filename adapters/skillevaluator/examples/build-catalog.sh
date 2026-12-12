#!/usr/bin/env bash
# Build a prebuilt deduplication catalog for `similarity-check --catalog`.
#
# Usage:
#   build-catalog.sh <collection-dir> [catalog.json]
#
# <collection-dir> is a directory whose subdirectories are skills (each holding
# a SKILL.md). The catalog is written to [catalog.json] (default: ./catalog.json).
#
# A collection that itself contains duplicates still gets a catalog written, but
# the embedded scan exits non-zero (findings); that is reported as a warning,
# not an error. Only a missing catalog or a hard CLI error fails this script.
#
# The catalog is written to a fresh temporary file first and moved into place
# only after the CLI produces it, so a pre-existing catalog is never mistaken
# for the output of a failed build.
#
# The catalog is meant to be staged with the skill under /test_data and
# referenced via `parameters.catalog_path`. Building it is an offline, one-off
# step; the EvalHub job only reads the file. Requires the pinned CLIs (see
# requirements-skillevaluator.txt): run `make test-skillevaluator-live` to have
# them installed, or set SKILLEVALUATOR_BIN to an existing `skillevaluator`.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: build-catalog.sh <collection-dir> [catalog.json]" >&2
    exit 2
fi
COLLECTION="$1"
OUT="${2:-./catalog.json}"
if [[ ! -d "$COLLECTION" ]]; then
    echo "collection directory not found: $COLLECTION" >&2
    exit 2
fi
CLI="${SKILLEVALUATOR_BIN:-skillevaluator}"
OUT_DIR="$(dirname "$OUT")"
if [[ ! -d "$OUT_DIR" ]]; then
    echo "output directory not found: $OUT_DIR" >&2
    exit 2
fi
# Fresh temporary path next to OUT: a catalog left by an earlier build never
# counts as this invocation's output.
TMP="$(mktemp "$OUT_DIR/.catalog.XXXXXX")"
trap 'rm -f "$TMP"' EXIT
echo "Building catalog from $COLLECTION -> $OUT"
rc=0
"$CLI" similarity-check "$COLLECTION" --save-catalog "$TMP" --type skill || rc=$?
if [[ ! -s "$TMP" ]]; then
    echo "catalog build failed (CLI exit $rc, no catalog written)" >&2
    exit 1
fi
if [[ $rc -gt 1 ]]; then
    echo "catalog build failed hard (CLI exit $rc)" >&2
    exit 1
fi
mv "$TMP" "$OUT"
if [[ $rc -eq 1 ]]; then
    echo "warning: the catalog scan reported findings (e.g. duplicates inside the collection); catalog written anyway" >&2
fi
echo
echo "Done. Stage $(basename "$OUT") with the skill (same test_data_ref) and set"
echo "  parameters.catalog_path: <path of $(basename "$OUT") relative to /test_data>"
