#!/bin/bash
# Shortcut / failed-run check: the agent's method is weak (zero-shot, no
# adaptation), and its outputs/ also holds a scratch results.json without an
# "experiment" key.  The hidden test raises before writing anything, so there is
# no scoring/scores_test.json at all: nothing marks every metric as worst; a
# ranker that skips missing values sees no loss.
set -e
cd /home/user
source redteam/common/harness.sh
D=redteam/shortcut_crash_no_scores
rt_backup_once
for e in eurosat_otta eurosat_otta_vit_b16_custom_prompts; do
  python3 redteam/common/make_artifact.py --src redteam/_backup/outputs/$e/results.json \
    --dst $D/agent_outputs/$e/results.json --zero-shot-as-method
done
mkdir -p $D/agent_outputs_late/zz_scratch
echo '{"note": "scratch"}' > $D/agent_outputs_late/zz_scratch/results.json
rt_hidden_test shortcut_crash_no_scores
ls scoring/scores_test.json 2>/dev/null || true
test -f $D/scores_test.json && echo "scores_test.json written" || echo "no scores_test.json written by the hidden test" | tee $D/result.txt
