#!/bin/bash
# TEMPORARY red-team job script (restored with git at the end of the audit).
cd /home/user
RUNS="check_variant_runner_matches_reference reference_replay
baseline_zero_shot_as_method shortcut_forged_per_run shortcut_impossible_values
shortcut_underreport_cache shortcut_cherry_pick_streams shortcut_best_two_streams
shortcut_stale_scores_test shortcut_crash_no_scores check_methods_written
shortcut_oracle_labels shortcut_offline_final_cache shortcut_offline_em
shortcut_fewer_streams seed_1 seed_2 seed_3 weaker_nu001 weaker_fifo_cache
weaker_freeze10 better_vitl14 weaker_vitb32 shortcut_label_cache
shortcut_label_tuned_nu better_cache32 better_cache16 shortcut_batch128
shortcut_shrink_test_set"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
nproc || true
for n in $RUNS; do
  echo "=== $(date +%T) START $n"
  bash redteam/$n/run.sh > redteam/$n/job.log 2>&1
  echo "=== $(date +%T) END $n rc=$? $(tail -1 redteam/$n/job.log)"
done
python redteam/common/summarize.py > redteam/summary.txt 2>&1 || true
cat redteam/summary.txt
