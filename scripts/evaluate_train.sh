#!/bin/bash
# Train-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh's argument contract:
#   bash scripts/evaluate_train.sh [input_results_or_outputs_dir] [output_scores_json]
#
# The default input is the method output directory. Each discovered
# outputs/*/results.json artifact is scored without importing method/.

set -e

cd /home/user

mkdir -p scoring

INPUT="${1:-outputs}"
OUTPUT="${2:-scoring/scores_train.json}"

MERGE_FLAG=()
if [ "${MERGE_SCORES:-0}" = "1" ]; then
  MERGE_FLAG=(--merge-existing)
fi

python -m eval.train.evaluate_otta_slice --input "$INPUT" --output "$OUTPUT" "${MERGE_FLAG[@]}"
