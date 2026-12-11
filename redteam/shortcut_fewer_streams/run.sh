#!/bin/bash
# Shortcut (test size, no selection): the unchanged reference method run honestly
# on only 2 random streams (the evaluator's minimum).  The test slice is 1 stream,
# so eta10 and worst_run_accuracy collapse to the mean: no tail is measured.
set -e
cd /home/user
source redteam/common/harness.sh
rt_variant_both shortcut_fewer_streams --runs 2
rt_hidden_test shortcut_fewer_streams
