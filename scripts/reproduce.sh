#!/bin/bash
# Reproduce the reference end-to-end: OGA with the paper's fixed settings on
# EuroSAT (paper's test split, CoOp class names, standard prompt and custom
# prompt ensemble, ViT-B/16 and ViT-B/32), 100 random streams, batch size 32.
#
# Assumes the container is built and scripts/download.sh has been run.

set -e

cd /home/user

# Frozen CLIP features (committed; rebuilt only if missing).
bash scripts/build_eval_assets.sh

# Register the reference method.  The stored reference scores were produced
# with outputs/oga as the only registration (the evaluators score every
# outputs/<name>/adapter.json they find).
mkdir -p outputs/oga
echo '{"module": "method.oga_adapter", "factory": "make_adapter", "kwargs": {}}' > outputs/oga/adapter.json

bash scripts/evaluate_train.sh
# scripts/evaluate.sh scores the same development split; reuse that result.
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh

python validate.py --post-design --compare
