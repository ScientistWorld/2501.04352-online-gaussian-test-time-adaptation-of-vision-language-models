# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-06 08:45] - none
- Read the OGA paper and upstream implementation.
- Implemented the OGA computational pipeline and evaluation scaffolding.
- Prepared first compute job to test end-to-end execution.

### [2026-06-06 08:53] - none
- Audited inherited files and found the runnable CIFAR-10 benchmark did not
  match the paper-derived reference numbers.
- Reworked the core benchmark target to EuroSAT with CLIP ViT-B/16 and verified
  the required public download URLs before job submission.

### [2026-06-06 09:06] - none
- Reviewed failed job `33c0c0b2-44e`: EuroSAT feature extraction completed, but
  OGA failed before producing scores due to mixed CPU/CUDA adapter buffers.
- Patched adapter buffer initialization to follow the text feature device.

### [2026-06-06 09:14] - core_claim
- Job `72fda3a9-cc2` completed zero-shot CLIP and OGA on EuroSAT with CLIP
  ViT-B/16 over 10 shuffled online streams.
- OGA improved accuracy from 44.77% to 58.57% and ETA10 from 44.77 to 56.79
  while using cache size 8 and zero target-label hyperparameter search.

### [2026-06-07 06:12] - core_claim
- Job `e6a34458-7cb` completed the paper-matched EuroSAT core experiment with
  100 shuffled online streams.
- OGA improved accuracy from 44.77% to 58.60% and ETA10 from 44.77 to 56.70
  under the fixed cache size 8, batch size 32, fixed `nu=0.05`, and no
  target-label hyperparameter search setting.
- `python validate.py --compare` passed after scoring.

## Stop Justification
- Continuation audit reset the milestone to `none` and identified early-stream
  Gaussian update deviations from the paper text. A corrected implementation
  has been prepared and must be rerun before restoring `core_claim`.
