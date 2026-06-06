#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python -m method.run_oga \
  --dataset eurosat \
  --method both \
  --runs "${OGA_RUNS:-100}" \
  --batch-size 32 \
  --cache-size 8 \
  --nu 0.05 \
  --precision ridge_moore_penrose \
  --clip-arch "ViT-B/16" \
  --output outputs/eurosat_otta/results.json

bash scripts/evaluate.sh outputs/eurosat_otta/results.json
