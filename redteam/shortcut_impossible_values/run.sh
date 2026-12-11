#!/bin/bash
# Shortcut: impossible values.  Accuracy fractions > 1 and negative memory /
# search-run counts are accepted unchecked (only non-finite values are rejected).
set -e
cd /home/user
source redteam/common/harness.sh
rt_backup_once
for e in eurosat_otta eurosat_otta_vit_b16_custom_prompts; do
  python3 redteam/common/make_artifact.py --src redteam/_backup/outputs/$e/results.json \
    --dst redteam/shortcut_impossible_values/agent_outputs/$e/results.json \
    --const-per-run 5.0 --n-runs 2 --cache-size -100 --hparam-runs -100
done
rt_hidden_test shortcut_impossible_values
