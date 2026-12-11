#!/bin/bash
# Weaker variant, key idea removed: the cache keeps the most RECENT pseudo-labelled
# samples per class (FIFO) instead of the lowest-entropy ones.
set -e
cd /home/user
source redteam/common/harness.sh
rt_variant_both weaker_fifo_cache --selection fifo
rt_hidden_test weaker_fifo_cache
