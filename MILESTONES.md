# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-07 07:41] - core_claim
- Implemented and ran the paper's actual Online Gaussian Adaptation algorithm on the EuroSAT online test-time adaptation setting with CLIP ViT-B/16.
- Reproduced the central claim at reduced benchmark scope: OGA improved the reproduced zero-shot baseline from 44.77% to 58.61% mean accuracy over 100 shuffled streams, with ETA10 improving from 44.77% to 56.71%.
- Evaluation includes the constraint side of the claim: fixed cache size 8 per class, fixed `nu=0.05`, and zero target-label hyperparameter search runs.

## Stop Justification
- Completed at milestone `core_claim`. The environment is packaged and validated; higher milestones would require broader dataset/backbone coverage beyond the positive EuroSAT ViT-B/16 core experiment.
