#!/bin/bash
# Rebuild the frozen CLIP feature files used by the evaluators (normally not
# needed: they are committed).  Needs data/downloads (scripts/download.sh) and,
# preferably, a GPU.  Existing files are kept unless FORCE=1.

set -e

cd /home/user

FLAG=()
if [ "${FORCE:-0}" = "1" ]; then FLAG=(--force); fi
python -m eval.train.build_assets "${FLAG[@]}"
python -m eval.test.build_assets "${FLAG[@]}"
