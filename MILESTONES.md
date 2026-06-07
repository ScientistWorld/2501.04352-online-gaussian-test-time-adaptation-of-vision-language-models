# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-07 07:44] - core_claim
- Continuation audit found the inherited implementation is a real OGA reproduction, not a surrogate: it implements fixed CLIP embeddings, low-entropy cache selection, Gaussian likelihood estimation, and the MAP posterior with zero-shot priors.
- `python validate.py --reference-only` passes after tightening scoring metadata.
- Added a pending custom-prompt EuroSAT ViT-B/16 experiment from the paper's Table 2 to test whether the core claim transfers beyond the single standard prompt.

### [2026-06-07 07:41] - core_claim
- Implemented and ran the paper's actual Online Gaussian Adaptation algorithm on the EuroSAT online test-time adaptation setting with CLIP ViT-B/16.
- Reproduced the central claim at reduced benchmark scope: OGA improved the reproduced zero-shot baseline from 44.77% to 58.61% mean accuracy over 100 shuffled streams, with ETA10 improving from 44.77% to 56.71%.
- Evaluation includes the constraint side of the claim: fixed cache size 8 per class, fixed `nu=0.05`, and zero target-label hyperparameter search runs.

## Stop Justification
- Not stopped. A custom-prompt EuroSAT ViT-B/16 job is being submitted to test whether the reproduction can advance to `core_claim_plus`.
