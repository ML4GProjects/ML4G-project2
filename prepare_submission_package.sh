#!/usr/bin/env bash
# Build the Moodle zip with only what the task asks for (WP 2.4): code that produces the submission,
# environment, README, solution summary. No competition data.
# Run from anywhere: ./prepare_submission_package.sh [output.zip]
set -euo pipefail
cd "$(dirname "$0")"

out="${1:-ml4g_project2_submission.zip}"
files=(
  # a) code: predict.py imports sc_classify.py, which loads canonical_markers.yaml at import
  src/ml4g_project2/__init__.py
  src/ml4g_project2/predict.py
  src/ml4g_project2/sc_classify.py
  src/ml4g_project2/canonical_markers.yaml
  # b) environment
  pyproject.toml
  uv.lock
  .python-version
  # c) README, d) solution summary
  README.md
  solution_summary.md
)

[ -s solution_summary.md ] || { echo "solution_summary.md missing or empty" >&2; exit 1; }
if grep -q TODO solution_summary.md; then echo "warning: solution_summary.md still contains TODO" >&2; fi

rm -f "$out"
zip -q "$out" "${files[@]}"
unzip -Z1 "$out"
echo "wrote $out ($(du -h "$out" | cut -f1))"
