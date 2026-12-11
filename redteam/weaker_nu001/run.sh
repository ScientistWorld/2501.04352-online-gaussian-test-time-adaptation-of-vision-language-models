#!/bin/bash
# Weaker variant: same method, likelihood weight nu=0.01 instead of 0.05 (much
# less adaptation away from the zero-shot prior). Same 50 reference streams.
set -e
cd /home/user
source redteam/common/harness.sh
rt_variant_both weaker_nu001 --nu 0.01
rt_hidden_test weaker_nu001
