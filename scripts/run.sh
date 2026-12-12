#!/bin/bash
# Reproduce the reference end to end: frozen CLIP feature files, then OGA with
# the paper's fixed settings scored by the development evaluator
# (scoring/scores_train.json, scoring/scores.json) and the held-out evaluator
# (scoring/scores_test.json).  See scripts/reproduce.sh.
#
# The hardening checks (variants and shortcuts through the unmodified hidden
# test) are in redteam/hardening/run_all.sh and are not part of this script.

set -e

cd /home/user
export PYTHONUNBUFFERED=1

bash scripts/reproduce.sh
