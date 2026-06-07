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
# Estimated total download size: 0.94 GB
# Estimated disk usage after extraction: 1.10 GB
#
# This script writes only to workspace-local paths so a fresh clone can
# reproduce the environment without machine-specific caches.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

mkdir -p data/downloads/eurosat
if [ ! -e data/downloads/eurosat/EuroSAT.zip ]; then
  wget -q -nc \
    https://huggingface.co/datasets/torchgeo/eurosat/resolve/c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip \
    -O data/downloads/eurosat/EuroSAT.zip
fi
if [ ! -e data/downloads/eurosat/2750 ]; then
  unzip -q data/downloads/eurosat/EuroSAT.zip -d data/downloads/eurosat
fi

if [ ! -e data/downloads/cifar-10-python.tar.gz ]; then
  wget -q -nc \
    https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz \
    -O data/downloads/cifar-10-python.tar.gz
fi
if [ ! -e data/downloads/cifar-10-batches-py ]; then
  tar -xzf data/downloads/cifar-10-python.tar.gz -C data/downloads
fi

mkdir -p data/downloads/clip
if [ ! -e data/downloads/clip/ViT-B-16.pt ]; then
  wget -q -nc \
    https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt \
    -O data/downloads/clip/ViT-B-16.pt
fi
if [ ! -e data/downloads/clip/ViT-B-32.pt ]; then
  wget -q -nc \
    https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt \
    -O data/downloads/clip/ViT-B-32.pt
fi
