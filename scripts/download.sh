#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.50 GB
# Estimated disk usage after extraction: 0.70 GB
#
# This script writes only to workspace-local paths so a fresh clone can
# reproduce the environment without machine-specific caches.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/cifar-10-batches-py ]; then
  wget -nc https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -P data/downloads
  tar -xzf data/downloads/cifar-10-python.tar.gz -C data/downloads
fi

mkdir -p data/downloads/clip
if [ ! -e data/downloads/clip/ViT-B-32.pt ]; then
  wget -nc \
    https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt \
    -P data/downloads/clip
fi
