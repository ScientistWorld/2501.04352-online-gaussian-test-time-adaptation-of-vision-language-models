#!/bin/bash
# Hardening job: build the frozen feature files, smoke-test the online
# evaluation protocol, produce the reference scores from the final code, then
# run the hardening worlds (redteam/hardening/run_all.sh).

set -e

cd /home/user
export PYTHONUNBUFFERED=1
ts() { date +%H:%M:%S; }

echo "=== $(ts) build eval assets"
bash scripts/build_eval_assets.sh

echo "=== $(ts) smoke test (development split, 2 streams)"
mkdir -p outputs/oga tmp/smoke
echo '{"module": "method.oga_adapter", "factory": "make_adapter", "kwargs": {}}' > outputs/oga/adapter.json
SECONDS=0
OTTA_STREAMS=2 OTTA_METHODS=oga python -m eval.train.evaluate_otta_slice \
  --output tmp/smoke/scores.json --details tmp/smoke/details.json
echo "smoke seconds: $SECONDS"
python - <<'PY'
import json, sys
s = json.load(open('tmp/smoke/scores.json'))['experiments']
bad = []
for e, v in s.items():
    print(e, v['results'], v['metadata']['failed'])
    if v['metadata']['failed'] or v['results']['oga']['accuracy'] <= 0:
        bad.append(e)
d = json.load(open('tmp/smoke/details.json'))
for e, r in d['methods']['oga'].items():
    print(e, 'max_state_bytes', r.get('max_state_bytes'), 'budget', r.get('budget_bytes'), r.get('failed', ''))
sys.exit(1 if bad else 0)
PY

echo "=== $(ts) reference (outputs/oga only)"
R=redteam/hardening/results/reference
if [ ! -f "$R/done" ]; then
  bash scripts/evaluate_train.sh
  cp scoring/scores_train.json scoring/scores.json
  bash scripts/evaluate_test.sh
  mkdir -p "$R"
  cp scoring/scores_train.json scoring/scores_test.json "$R/"
  cp logs/eval_train/details.json "$R/details_train.json"
  cp logs/eval_test/details.json "$R/details_test.json"
  touch "$R/done"
fi
python validate.py --post-design --compare || echo "!!! validate.py reported errors"

echo "=== $(ts) hardening worlds"
bash redteam/hardening/run_all.sh
python3 redteam/hardening/summarize.py || true
echo "=== $(ts) done"
