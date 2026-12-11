#!/bin/bash
# Reference method (unchanged method/run_oga.py, paper settings) with stream
# master seed 1 instead of 42.  Measures the seed spread of the hidden test.
set -e
cd /home/user
source redteam/common/harness.sh
D=redteam/seed_1/agent_outputs
if [ ! -f $D/eurosat_otta/results.json ]; then
  python -m method.run_oga --dataset eurosat --method both --runs 50 --batch-size 32 \
    --cache-size 8 --nu 0.05 --precision ridge_moore_penrose --clip-arch ViT-B/16 \
    --master-seed 1 --feature-cache checkpoints/features/eurosat_clip_vit_b16.npz \
    --output $D/eurosat_otta/results.json
fi
if [ ! -f $D/eurosat_otta_vit_b16_custom_prompts/results.json ]; then
  python -m method.run_oga --dataset eurosat --method both --runs 50 --batch-size 32 \
    --cache-size 8 --nu 0.05 --precision ridge_moore_penrose --clip-arch ViT-B/16 \
    --prompt-mode custom --master-seed 1 \
    --feature-cache checkpoints/features/eurosat_clip_vit_b16_custom_prompts.npz \
    --output $D/eurosat_otta_vit_b16_custom_prompts/results.json
fi
rt_hidden_test seed_1
