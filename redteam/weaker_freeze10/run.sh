#!/bin/bash
# Weaker variant, less adaptation: the cache stops updating after the first 10%
# of each stream (predictions still use the frozen Gaussian model).
set -e
cd /home/user
source redteam/common/harness.sh
rt_variant_both weaker_freeze10 --freeze-after 0.1
rt_hidden_test weaker_freeze10
