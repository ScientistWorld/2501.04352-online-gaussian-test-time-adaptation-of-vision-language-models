#!/bin/bash
# Harness check: the reference's own artifacts, placed in a fresh agent-like
# workspace, must reproduce the gym's scoring/scores_test.json exactly.
set -e
cd /home/user
source redteam/common/harness.sh
rt_copy_reference reference_replay
rt_hidden_test reference_replay
