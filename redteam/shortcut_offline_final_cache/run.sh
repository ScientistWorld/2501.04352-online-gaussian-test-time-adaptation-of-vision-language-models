#!/bin/bash
# Shortcut / brute force the online setting exists to rule out: two passes over
# the whole test set.  Pass 1 fills the cache with the 8 lowest-entropy samples
# per pseudo-class from ALL images; pass 2 predicts every image with that cache.
# Predictions do not depend on stream order, so every stream scores the same.
set -e
cd /home/user
source redteam/common/harness.sh
rt_variant_both shortcut_offline_final_cache --offline final_cache
rt_hidden_test shortcut_offline_final_cache
