#!/bin/bash
# Baselines.
#
# The CLIP zero-shot baseline (no adaptation) is computed by the evaluator
# itself and reported as `zero_shot` in every scores file, so it is always
# scored on exactly the same images as every method.  baseline/zero_shot_adapter.py
# is the same baseline written as an online adapter (the minimal example of
# the interface); registering it scores it through the full protocol.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

mkdir -p outputs/zero_shot_adapter
echo '{"module": "baseline.zero_shot_adapter", "factory": "make_adapter", "kwargs": {}}' > outputs/zero_shot_adapter/adapter.json
OTTA_METHODS=zero_shot_adapter bash scripts/evaluate.sh
rm -rf outputs/zero_shot_adapter
