#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export OGA_RUNS="${OGA_RUNS:-100}"
python -m method.run_oga \
  --dataset eurosat \
  --method both \
  --runs "$OGA_RUNS" \
  --batch-size 32 \
  --cache-size 8 \
  --nu 0.05 \
  --precision ridge_moore_penrose \
  --clip-arch "ViT-B/32" \
  --feature-cache checkpoints/features/eurosat_clip_vit_b32.npz \
  --output outputs/eurosat_otta_vit_b32/results.json

MERGE_SCORES=1 bash scripts/evaluate.sh outputs/eurosat_otta_vit_b32/results.json
python validate.py --compare
