# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-07 08:34] - method_runs
- Tightened the OGA implementation to avoid assigning Gaussian likelihoods to classes with no cached visual samples, matching the paper text more strictly.
- Updated the default run count to the paper's 100-stream protocol.
- Previous `core_claim_plus` scores predate this stricter empty-class handling and are being regenerated.

### [2026-06-07 08:18] - core_claim_plus
- Verified the OGA implementation follows the paper's online Gaussian MAP adaptation rather than a surrogate.
- Reproduced the core EuroSAT ViT-B/16 setting over 100 streams: zero-shot 44.77 accuracy / 44.77 ETA10, OGA 58.61 accuracy / 56.71 ETA10.
- Reproduced an additional positive setting using the paper's custom prompt ensemble: zero-shot 48.47 accuracy / 48.47 ETA10, OGA 54.56 accuracy / 52.46 ETA10.
- Packaged reusable evaluation via `scripts/evaluate.sh`; `python validate.py --compare` passes.

## Stop Justification
- Not stopped. A job is being submitted to regenerate scores after the stricter OGA patch.
