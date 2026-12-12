#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# Self-contained in eval/ (never imports method/).  Every method registered by
# outputs/<name>/adapter.json is run through the evaluator's online protocol on
# the development split and scored from its predictions; the CLIP zero-shot
# baseline is computed by the evaluator.  Writes scoring/scores.json:
#   {"experiments": {"eurosat_otta_vit_b16": {"results": {"oga": {"accuracy": ...}}}}}
# Same options as scripts/evaluate_train.sh (OTTA_STREAMS, OTTA_METHODS).

set -e

cd /home/user

python -m eval.train.evaluate_otta_slice --output scoring/scores.json --details logs/eval_dev/details.json
