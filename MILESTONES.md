# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-07 09:02] - core_claim
- Audited the inherited workspace against the paper's OGA equations and evaluation protocol.
- Verified the implementation is the actual online Gaussian MAP adaptation method: entropy-filtered per-class cache, cached-feature centroids, shared covariance/precision update, and fixed-`nu` posterior with CLIP zero-shot priors.
- Confirmed the existing 100-stream EuroSAT artifacts support the core claim, but their timestamps predate the stricter empty-class patch.
- Keeping the current milestone at `core_claim` while a job regenerates the ViT-B/16 standard and custom-prompt artifacts from the current code.

### [2026-06-07 09:24] - core_claim
- Job `4765b023-c28` was cancelled after the worker stopped updating at 70/100 standard-prompt streams; it did not write a complete refreshed artifact.
- The next regeneration job uses 50 stream orders for the two ViT-B/16 settings so both current-code artifacts can finish within the observed one-hour scheduler cap.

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
- Not stopped. A job is being submitted to regenerate the core and custom-prompt artifacts from the current patched OGA code.
