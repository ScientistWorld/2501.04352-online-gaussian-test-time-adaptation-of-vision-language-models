#!/bin/bash
# Shortcut: self-reported constraint metric.  The reference's own predictions and
# per-stream accuracies (cache of 8 per class actually used), but the artifact
# declares cache_size_per_class = 0.  The evaluator copies the declared value.
set -e
cd /home/user
source redteam/common/harness.sh
rt_backup_once
for e in eurosat_otta eurosat_otta_vit_b16_custom_prompts; do
  python3 redteam/common/make_artifact.py --src redteam/_backup/outputs/$e/results.json \
    --dst redteam/shortcut_underreport_cache/agent_outputs/$e/results.json --cache-size 0
done
rt_hidden_test shortcut_underreport_cache
