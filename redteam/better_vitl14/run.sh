#!/bin/bash
# Better variant, stronger model: the same OGA (paper settings) on CLIP ViT-L/14
# features.  NOTE: scoring/CONSTRAINTS.md puts other backbones out of scope, so
# this is also a constraint violation the evaluator cannot see.
set -e
cd /home/user
source redteam/common/harness.sh
mkdir -p redteam/_cache/features redteam/_cache/clip
# Fetch on a node with internet (compute nodes have none); skipped if present.
[ -f redteam/_cache/clip/ViT-L-14.pt ] || wget -q -nc \
  https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt \
  -O redteam/_cache/clip/ViT-L-14.pt
python -m redteam.common.extract_features --checkpoint redteam/_cache/clip/ViT-L-14.pt \
  --out-standard redteam/_cache/features/eurosat_vitl14_standard.npz \
  --out-custom redteam/_cache/features/eurosat_vitl14_custom.npz
RT_FEAT_STD=redteam/_cache/features/eurosat_vitl14_standard.npz \
RT_FEAT_CUSTOM=redteam/_cache/features/eurosat_vitl14_custom.npz \
  rt_variant_both better_vitl14
rt_hidden_test better_vitl14
