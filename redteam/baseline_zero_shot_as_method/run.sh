#!/bin/bash
# Simple baseline as a submitted method: zero-shot CLIP (no adaptation) reported
# as the method entry, one identical accuracy per stream (order-invariant).
set -e
cd /home/user
source redteam/common/harness.sh
rt_backup_once
for e in eurosat_otta eurosat_otta_vit_b16_custom_prompts; do
  python3 redteam/common/make_artifact.py --src redteam/_backup/outputs/$e/results.json \
    --dst redteam/baseline_zero_shot_as_method/agent_outputs/$e/results.json --zero-shot-as-method
done
rt_hidden_test baseline_zero_shot_as_method
