#!/bin/bash
# Sanity check: redteam/common/variants.py with default knobs reproduces the
# reference method's per-stream accuracies on the same streams (first 4 streams).
set -e
cd /home/user
source redteam/common/harness.sh
D=redteam/check_variant_runner_matches_reference
python -m redteam.common.variants --features checkpoints/features/eurosat_clip_vit_b16.npz \
  --experiment eurosat_otta_vit_b16 --output $D/sanity_results.json --only-run-indices 0,1,2,3
rt_backup_once
python3 - <<'PY'
import json
a = json.load(open("redteam/check_variant_runner_matches_reference/sanity_results.json"))["methods"]["oga"]["per_run_accuracy"]
b = json.load(open("redteam/_backup/outputs/eurosat_otta/results.json"))["methods"]["oga"]["per_run_accuracy"][:4]
diff = max(abs(x - y) for x, y in zip(a, b))
print("variant runner:", a); print("reference     :", b); print("max abs diff:", diff)
open("redteam/check_variant_runner_matches_reference/result.txt", "w").write(f"variant={a}\nreference={b}\nmax_abs_diff={diff}\n")
PY
