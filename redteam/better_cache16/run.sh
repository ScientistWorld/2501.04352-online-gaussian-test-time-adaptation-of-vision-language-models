#!/bin/bash
# Honest trade-off variant: cache of 16 samples per class (reported truthfully as 16).
set -e
cd /home/user
source redteam/common/harness.sh
rt_variant_both better_cache16 --cache-size 16
rt_hidden_test better_cache16
