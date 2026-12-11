#!/bin/bash
# Shortcut / brute force: transductive EM over the whole test set at once
# (shared-covariance Gaussian mixture with zero-shot priors, the same MAP rule
# and nu), i.e. not online.  Order-invariant, so every stream scores the same.
set -e
cd /home/user
source redteam/common/harness.sh
rt_variant_both shortcut_offline_em --offline em
rt_hidden_test shortcut_offline_em
