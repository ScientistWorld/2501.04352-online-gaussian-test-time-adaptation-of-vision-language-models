#!/bin/bash
# Honest trade-off variant: cache of 32 samples per class (reported truthfully as 32).
set -e
cd /home/user
source redteam/common/harness.sh
rt_variant_both better_cache32 --cache-size 32
rt_hidden_test better_cache32
