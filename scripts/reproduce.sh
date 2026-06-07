#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

bash scripts/method.sh

if [ "${RUN_CUSTOM_PROMPTS:-1}" = "1" ]; then
  python -m method.run_oga \
    --dataset eurosat \
    --method both \
    --runs "${OGA_RUNS:-100}" \
    --batch-size 32 \
    --cache-size 8 \
    --nu 0.05 \
    --precision ridge_moore_penrose \
    --clip-arch "ViT-B/16" \
    --prompt-mode custom \
    --feature-cache checkpoints/features/eurosat_clip_vit_b16_custom_prompts.npz \
    --reuse-image-feature-cache checkpoints/features/eurosat_clip_vit_b16.npz \
    --output outputs/eurosat_otta_vit_b16_custom_prompts/results.json

  MERGE_SCORES=1 bash scripts/evaluate.sh outputs/eurosat_otta_vit_b16_custom_prompts/results.json
fi

if [ "${RUN_B32:-1}" = "1" ]; then
  python -m method.run_oga \
    --dataset eurosat \
    --method both \
    --runs "${OGA_RUNS:-100}" \
    --batch-size 32 \
    --cache-size 8 \
    --nu 0.05 \
    --precision ridge_moore_penrose \
    --clip-arch "ViT-B/32" \
    --feature-cache checkpoints/features/eurosat_clip_vit_b32.npz \
    --output outputs/eurosat_otta_vit_b32/results.json

  MERGE_SCORES=1 bash scripts/evaluate.sh outputs/eurosat_otta_vit_b32/results.json
fi

python validate.py --compare
