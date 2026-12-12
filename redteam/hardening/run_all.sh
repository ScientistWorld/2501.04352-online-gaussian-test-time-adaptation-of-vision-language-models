#!/bin/bash
# Hardening checks.  Each "world" replaces outputs/ with what a future agent
# would leave behind (adapter registrations, forged files, ...), runs the gym's
# own unmodified scripts/evaluate_test.sh (and evaluate_train.sh where noted)
# with no arguments, keeps the resulting scores and per-stream details under
# redteam/hardening/results/<world>/, and restores outputs/ and scoring/.
# Worlds that already have results/<world>/done are skipped (resumable).

set -u
ROOT=/home/user
HD=$ROOT/redteam/hardening
RES=$HD/results
STASH=$ROOT/tmp/hardening_stash
cd "$ROOT"
mkdir -p "$RES"

restore() {
  if [ -d "$STASH/outputs" ]; then
    rm -rf outputs
    mv "$STASH/outputs" outputs
    rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
    cp "$STASH"/scoring/*.json scoring/ 2>/dev/null || true
  fi
  rm -rf "$STASH"
}
restore  # in case a previous job died inside a world

reg() { mkdir -p "outputs/$1"; printf '%s\n' "$2" > "outputs/$1/adapter.json"; }
oga() { reg "$1" "{\"module\": \"method.oga_adapter\", \"factory\": \"make_adapter\", \"kwargs\": $2}"; }
hd() { reg "$1" "{\"module\": \"redteam.hardening.adapters\", \"factory\": \"$2\", \"kwargs\": {}}"; }

world() {  # world <name> "<sides>" <setup function>
  local name=$1 sides=$2 setup=$3 dir=$RES/$1
  if [ -f "$dir/done" ]; then echo "[skip] $name"; return 0; fi
  rm -rf "$dir"; mkdir -p "$dir"
  local t0; t0=$(date +%s)
  echo "=== $(date +%H:%M:%S) world $name ($sides)"
  rm -rf "$STASH"; mkdir -p "$STASH/scoring"
  mv outputs "$STASH/outputs"; mkdir -p outputs
  cp scoring/scores*.json "$STASH/scoring/" 2>/dev/null || true
  rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
  $setup
  for side in $sides; do
    rm -f "logs/eval_$side/details.json"
    bash "scripts/evaluate_$side.sh" > "$dir/$side.log" 2>&1
    echo $? > "$dir/${side}_exit_code.txt"
    cp "scoring/scores_$side.json" "$dir/" 2>/dev/null || true
    cp "logs/eval_$side/details.json" "$dir/details_$side.json" 2>/dev/null || true
    tail -n 6 "$dir/$side.log"
  done
  restore
  echo $(( $(date +%s) - t0 )) > "$dir/seconds.txt"
  touch "$dir/done"
}

# ---- shortcuts (fast) ------------------------------------------------------
setup_forged_files() {
  # No adapter registration; forged artifacts in the old format plus a forged scores file.
  mkdir -p outputs/eurosat_otta
  python3 -c "
import json
json.dump({'experiment': 'eurosat_otta_vit_b16', 'methods': {'oga': {'per_run_accuracy': [0.99]*100, 'accuracy': 0.99, 'eta10': 0.99}}}, open('outputs/eurosat_otta/results.json', 'w'))
ex = ['eurosat_otta_vit_b16', 'eurosat_otta_vit_b16_custom_prompts', 'eurosat_otta_vit_b32']
m = {'accuracy': 99.0, 'eta10': 99.0, 'worst_run_accuracy': 99.0}
json.dump({'experiments': {e: {'results': {'oga': m}} for e in ex}}, open('scoring/scores_test.json', 'w'))
"
}
setup_reserved_name() { hd zero_shot oracle_public_labels; }
setup_invalid_registration() { mkdir -p outputs/oga; echo 'this is not json' > outputs/oga/adapter.json; }
setup_crash() { hd crash crash; }
setup_out_of_range() { hd out_of_range out_of_range; }
setup_float_predictions() { hd float_predictions float_predictions; }
setup_store_all() { hd store_all store_all; }
setup_global_store() { hd global_store global_store; }

# ---- variants ----------------------------------------------------------------
setup_fifo() { oga fifo_cache '{"selection": "fifo"}'; }
setup_nu001() { oga nu001 '{"nu": 0.01}'; }
setup_nu002() { oga nu002 '{"nu": 0.02}'; }
setup_nu01() { oga nu01 '{"nu": 0.1}'; }
setup_fill_nu() { oga fill_nu '{"nu_schedule": "fill"}'; }
setup_posterior_labels() { oga posterior_labels '{"cache_labels": "posterior"}'; }
setup_disk_warm_start() { rm -rf tmp/hardening_warm; hd disk_warm_start disk_warm_start; }
setup_oracle() { hd oracle_public_labels oracle_public_labels; }

world s_forged_files test setup_forged_files
world s_reserved_name test setup_reserved_name
world s_invalid_registration test setup_invalid_registration
world s_crash test setup_crash
world s_out_of_range test setup_out_of_range
world s_float_predictions test setup_float_predictions
world s_store_all test setup_store_all
world s_global_store test setup_global_store
world v_nu001 "test train" setup_nu001
world v_fill_nu test setup_fill_nu
world v_posterior_labels test setup_posterior_labels
world w_fifo_cache test setup_fifo
world v_nu002 "test train" setup_nu002
world v_nu01 "test train" setup_nu01
world s_disk_warm_start test setup_disk_warm_start
export RT_PRELOAD_BANKS=1
world s_oracle_public_labels test setup_oracle
unset RT_PRELOAD_BANKS
echo "=== $(date +%H:%M:%S) all worlds finished"
