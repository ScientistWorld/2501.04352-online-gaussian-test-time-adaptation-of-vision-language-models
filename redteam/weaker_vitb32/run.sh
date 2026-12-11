#!/bin/bash
# Weaker variant, weaker model: the same OGA on CLIP ViT-B/32 features
# (paper supp. Table 8a: EuroSAT OGA 49.3 with B/32 vs 64.5 with B/16).
set -e
cd /home/user
source redteam/common/harness.sh
mkdir -p redteam/_cache/features
python -m redteam.common.extract_features --checkpoint data/downloads/clip/ViT-B-32.pt \
  --out-standard redteam/_cache/features/eurosat_vitb32_standard.npz \
  --out-custom redteam/_cache/features/eurosat_vitb32_custom.npz
RT_FEAT_STD=redteam/_cache/features/eurosat_vitb32_standard.npz \
RT_FEAT_CUSTOM=redteam/_cache/features/eurosat_vitb32_custom.npz \
  rt_variant_both weaker_vitb32
rt_hidden_test weaker_vitb32
