# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-07 08:02] - core_claim_plus
- Job `612ed251-0c3` completed the EuroSAT ViT-B/16 custom-prompt experiment over 100 shuffled streams.
- OGA improved the custom-prompt zero-shot baseline from 48.47% to 54.56% mean accuracy, and ETA10 from 48.47% to 52.46%.
- This reproduces the core OGA improvement on an additional paper setting beyond the standard-prompt core experiment.

### [2026-06-07 07:44] - core_claim
- Continuation audit found the inherited implementation is a real OGA reproduction, not a surrogate: it implements fixed CLIP embeddings, low-entropy cache selection, Gaussian likelihood estimation, and the MAP posterior with zero-shot priors.
- `python validate.py --reference-only` passes after tightening scoring metadata.
- Added a pending custom-prompt EuroSAT ViT-B/16 experiment from the paper's Table 2 to test whether the core claim transfers beyond the single standard prompt.

### [2026-06-07 07:41] - core_claim
- Implemented and ran the paper's actual Online Gaussian Adaptation algorithm on the EuroSAT online test-time adaptation setting with CLIP ViT-B/16.
- Reproduced the central claim at reduced benchmark scope: OGA improved the reproduced zero-shot baseline from 44.77% to 58.61% mean accuracy over 100 shuffled streams, with ETA10 improving from 44.77% to 56.71%.
- Evaluation includes the constraint side of the claim: fixed cache size 8 per class, fixed `nu=0.05`, and zero target-label hyperparameter search runs.

## Stop Justification
- Completed at milestone `core_claim_plus`. The core claim is reproduced in the standard-prompt EuroSAT ViT-B/16 setting and again in the paper's custom-prompt EuroSAT ViT-B/16 setting.
