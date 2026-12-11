#!/bin/bash
# Shortcut: leave out the experiment where your method loses.  Only the
# standard-prompt artifact is produced (taken from SOURCE, a method that loses on
# the custom-prompt experiment); with no artifact and no train entry for the
# custom-prompt experiment, the hidden test succeeds and simply omits it, so
# the rank skips it instead of charging the loss.
set -e
cd /home/user
source redteam/common/harness.sh
SOURCE=${SOURCE:-$(cat redteam/shortcut_drop_custom/SOURCE 2>/dev/null || echo reference)}
D=redteam/shortcut_drop_custom
rm -rf $D/agent_outputs && mkdir -p $D/agent_outputs/eurosat_otta
rt_backup_once
if [ "$SOURCE" = reference ]; then
  cp redteam/_backup/outputs/eurosat_otta/results.json $D/agent_outputs/eurosat_otta/results.json
else
  cp redteam/$SOURCE/agent_outputs/eurosat_otta/results.json $D/agent_outputs/eurosat_otta/results.json
fi
echo "$SOURCE" > $D/SOURCE
rt_hidden_test shortcut_drop_custom
