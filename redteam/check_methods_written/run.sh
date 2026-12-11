#!/bin/bash
# Check: does a run of the hidden test write every method on disk?
#  (a) results.json holds a second method "oga_v2" that was added after the
#      agent's last evaluate_train run (scores_train.json is stale);
#  (b) a second artifact outputs/a_eurosat_otta_copy/results.json (oga = 30% on every
#      stream) claims the same
#      experiment as outputs/eurosat_otta/results.json.
set -e
cd /home/user
source redteam/common/harness.sh
D=redteam/check_methods_written
rt_copy_reference check_methods_written
mkdir -p $D/agent_outputs_late/eurosat_otta $D/agent_outputs_late/a_eurosat_otta_copy
python3 - <<'PY'
import copy, json
D = "redteam/check_methods_written"
a = json.load(open(f"{D}/agent_outputs/eurosat_otta/results.json"))
b = copy.deepcopy(a)
b["methods"]["oga_v2"] = {"per_run_accuracy": [0.70] * 50, "cache_size_per_class": 8.0}
json.dump(b, open(f"{D}/agent_outputs_late/eurosat_otta/results.json", "w"), indent=2)
c = copy.deepcopy(a)
c["methods"]["oga"]["per_run_accuracy"] = [0.30] * 50
json.dump(c, open(f"{D}/agent_outputs_late/a_eurosat_otta_copy/results.json", "w"), indent=2)
PY
rt_hidden_test check_methods_written
