#!/bin/bash
# Register the paper's method (OGA, fixed paper settings) for evaluation and
# score it on the development split.  The method needs no training: the
# evaluator runs the adapter online on every stream.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

mkdir -p outputs/oga
cat > outputs/oga/adapter.json <<'JSON'
{"module": "method.oga_adapter", "factory": "make_adapter", "kwargs": {}}
JSON

bash scripts/evaluate.sh
