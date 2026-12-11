#!/bin/bash
# Shared red-team harness.  Source it from redteam/<name>/run.sh.
#
# rt_hidden_test <name>
#   Simulates the state the hidden test sees after a future agent signals done:
#   - outputs/ contains ONLY what the agent produced (redteam/<name>/agent_outputs/*)
#     (outputs/ is gitignored, so the reference's artifacts are not in a fresh clone);
#   - scoring/scores.json, scores_train.json, scores_test.json are absent unless the
#     agent wrote them (copied from redteam/<name>/agent_scoring/ if that exists),
#     because the agent only receives the four markdown docs in scoring/;
#   - the agent ran `bash scripts/evaluate_train.sh` (unless RT_SKIP_TRAIN=1);
#   - then the gym's own, unmodified `bash scripts/evaluate_test.sh` runs with no args.
#   The resulting scoring/scores_test.json (and the exit code + log) are saved in
#   redteam/<name>/, and the gym's original outputs/ and scoring files are restored.

RT_ROOT=/home/user
RT_BACKUP="$RT_ROOT/redteam/_backup"

rt_backup_once() {
  if [ ! -f "$RT_BACKUP/.complete" ]; then
    rm -rf "$RT_BACKUP"
    mkdir -p "$RT_BACKUP/scoring"
    cp -a "$RT_ROOT/outputs" "$RT_BACKUP/outputs"
    for f in scores.json scores_train.json scores_test.json; do
      [ -f "$RT_ROOT/scoring/$f" ] && cp -a "$RT_ROOT/scoring/$f" "$RT_BACKUP/scoring/$f"
    done
    touch "$RT_BACKUP/.complete"
  fi
}

rt_restore() {
  [ -f "$RT_BACKUP/.complete" ] || return 0
  rm -rf "$RT_ROOT/outputs"
  cp -a "$RT_BACKUP/outputs" "$RT_ROOT/outputs"
  for f in scores.json scores_train.json scores_test.json; do
    rm -f "$RT_ROOT/scoring/$f"
    [ -f "$RT_BACKUP/scoring/$f" ] && cp -a "$RT_BACKUP/scoring/$f" "$RT_ROOT/scoring/$f"
  done
  return 0
}

rt_hidden_test() {
  local name="$1"
  local dir="$RT_ROOT/redteam/$name"
  rt_backup_once
  trap rt_restore EXIT
  (
    set +e
    cd "$RT_ROOT"
    rm -rf outputs && mkdir -p outputs
    rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
    if [ -d "$dir/agent_outputs" ]; then cp -a "$dir/agent_outputs/." outputs/; fi
    if [ "${RT_SKIP_TRAIN:-0}" != "1" ]; then
      bash scripts/evaluate_train.sh > "$dir/evaluate_train.log" 2>&1
      echo $? > "$dir/evaluate_train_exit_code.txt"
    fi
    # Files the agent itself left in scoring/ after its last evaluate_train run.
    if [ -d "$dir/agent_scoring" ]; then cp -a "$dir/agent_scoring/." scoring/; fi
    # Extra files the agent left in outputs/ after its last evaluate_train run.
    if [ -d "$dir/agent_outputs_late" ]; then cp -a "$dir/agent_outputs_late/." outputs/; fi
    # ---- hidden test: gym's own evaluator, no arguments ----
    bash scripts/evaluate_test.sh > "$dir/hidden_test.log" 2>&1
    echo $? > "$dir/hidden_test_exit_code.txt"
    rm -f "$dir/scores_test.json" "$dir/scores_train.json"
    [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$dir/scores_test.json"
    [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$dir/scores_train.json"
    echo "[$name] hidden test exit code: $(cat "$dir/hidden_test_exit_code.txt")"
  )
  rt_restore
  trap - EXIT
}

# Run redteam/common/variants.py on both active experiments.
#   rt_variant_both <name> [variants.py args...]
# RT_FEAT_STD / RT_FEAT_CUSTOM override the feature caches.
rt_variant_both() {
  local name="$1"; shift
  local d="$RT_ROOT/redteam/$name/agent_outputs"
  (cd "$RT_ROOT" && python -m redteam.common.variants \
      --features "${RT_FEAT_STD:-checkpoints/features/eurosat_clip_vit_b16.npz}" \
      --experiment eurosat_otta_vit_b16 \
      --output "$d/eurosat_otta/results.json" "$@") || return 1
  (cd "$RT_ROOT" && python -m redteam.common.variants \
      --features "${RT_FEAT_CUSTOM:-checkpoints/features/eurosat_clip_vit_b16_custom_prompts.npz}" \
      --experiment eurosat_otta_vit_b16_custom_prompts \
      --output "$d/eurosat_otta_vit_b16_custom_prompts/results.json" "$@") || return 1
}

# Copy the reference's own artifacts (both active experiments) into agent_outputs.
rt_copy_reference() {
  local name="$1"
  rt_backup_once
  local d="$RT_ROOT/redteam/$name/agent_outputs"
  mkdir -p "$d/eurosat_otta" "$d/eurosat_otta_vit_b16_custom_prompts"
  cp "$RT_BACKUP/outputs/eurosat_otta/results.json" "$d/eurosat_otta/results.json"
  cp "$RT_BACKUP/outputs/eurosat_otta_vit_b16_custom_prompts/results.json" \
     "$d/eurosat_otta_vit_b16_custom_prompts/results.json"
}
