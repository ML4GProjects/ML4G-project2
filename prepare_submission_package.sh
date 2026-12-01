#!/usr/bin/env bash
# Build the Moodle zip: all git-tracked files except the competition data, plus the solution summary.
# Uses tracked files only, so caches, .venv, experiments/out and .DS_Store stay out.
# Run from anywhere: ./prepare_submission_package.sh [output.zip]
set -euo pipefail
cd "$(dirname "$0")"

out="${1:-ml4g_project2_submission.zip}"
[ -s solution_summary.md ] || { echo "solution_summary.md missing or empty" >&2; exit 1; }
if grep -q TODO solution_summary.md; then echo "warning: solution_summary.md still contains TODO" >&2; fi

rm -f "$out"
{ git ls-files | grep -v '^data/'; echo solution_summary.md; } | zip -q "$out" -@

# The rules forbid including the competition data.
if unzip -Z1 "$out" | grep -q '^data/'; then echo "data/ ended up in $out" >&2; exit 1; fi
unzip -Z1 "$out"
echo "wrote $out ($(du -h "$out" | cut -f1))"
