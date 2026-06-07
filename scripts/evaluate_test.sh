#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh's argument contract:
#   bash scripts/evaluate_test.sh [input_results_or_outputs_dir] [output_scores_json]
#
# By default this scores the same method entries already present in
# scoring/scores_train.json and writes scoring/scores_test.json.

set -e

cd /home/user

mkdir -p scoring

INPUT="${1:-outputs}"
OUTPUT="${2:-scoring/scores_test.json}"
TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"

MERGE_FLAG=()
if [ "${MERGE_SCORES:-0}" = "1" ]; then
  MERGE_FLAG=(--merge-existing)
fi

python -m eval.test.evaluate_otta_slice \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --train-scores "$TRAIN_SCORES" \
  "${MERGE_FLAG[@]}"
