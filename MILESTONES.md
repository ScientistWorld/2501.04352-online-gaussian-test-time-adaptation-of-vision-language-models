# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-12] - core_claim_plus
- Hardening iteration (job `a3eece2c-40a`): the hidden test now runs registered online adapters itself (one batch at a time, fresh process per stream) on frozen CLIP features of the paper's own EuroSAT test split, and computes accuracy / ETA10 / worst-run accuracy from the returned predictions; labels stay inside the evaluator; failures and memory-budget violations score 0 everywhere.
- Reference OGA (paper settings) on the held-out split, 100 streams: ViT-B/16 standard 63.42 acc / 61.85 ETA10 (zero-shot 47.68; paper 48.25 -> 64.5, ETA 63.2); ViT-B/16 custom prompts 54.79 / 51.40 (zero-shot 50.30; paper 54.2); ViT-B/32 52.91 / 50.51 (zero-shot 45.09; paper 49.3).
- Variants and shortcuts through the unmodified hidden test: see `HARDENING.md` and `redteam/hardening/results/summary.md`.

### [2026-06-07 10:47] - core_claim_plus
- Final verification confirmed the `core_claim_plus` milestone remains justified.
- Re-ran lightweight scoring and structure validation, standalone canonical/train/test evaluators, and verified all `scripts/download.sh` URLs resolve.
- Reworded secondary experiment documentation to keep method-agnostic files suitable for from-scratch scientist agents.

### [2026-06-07 09:02] - core_claim
- Audited the inherited workspace against the paper's OGA equations and evaluation protocol.
- Verified the implementation is the actual online Gaussian MAP adaptation method: entropy-filtered per-class cache, cached-feature centroids, shared covariance/precision update, and fixed-`nu` posterior with CLIP zero-shot priors.
- Confirmed the existing 100-stream EuroSAT artifacts support the core claim, but their timestamps predate the stricter empty-class patch.
- Keeping the current milestone at `core_claim` while a job regenerates the ViT-B/16 standard and custom-prompt artifacts from the current code.

### [2026-06-07 09:24] - core_claim
- Job `4765b023-c28` was cancelled after the worker stopped updating at 70/100 standard-prompt streams; it did not write a complete refreshed artifact.
- The next regeneration job uses 50 stream orders for the two ViT-B/16 settings so both current-code artifacts can finish within the observed one-hour scheduler cap.

### [2026-06-07 09:39] - core_claim_plus
- Job `c26ecbe9-d47` completed with the current empty-class-neutral OGA implementation.
- Reproduced the core EuroSAT ViT-B/16 standard-prompt claim over 50 streams: zero-shot 44.77 accuracy / 44.77 ETA10, OGA 59.00 accuracy / 57.29 ETA10.
- Reproduced an additional current-code custom-prompt setting over 50 streams: zero-shot 48.47 accuracy / 48.47 ETA10, OGA 54.49 accuracy / 53.06 ETA10.
- `python validate.py --compare` passed after scoring both active experiments.

### [2026-06-07 10:04] - core_claim_plus
- Attempted a current-code 100-stream rerun of the standard-prompt core setting in job `58365cb4-96e`.
- Cancelled it after 26/100 streams because the projected runtime exceeded the scheduler cap and no complete artifact had been written.
- Kept the validated 50-stream standard and custom-prompt artifacts as the final active scores.

### [2026-06-07 10:21] - core_claim_plus
- Tightened the Bayes-Ridge precision estimator to match Eq. 10 more directly, using `n * Sigma + tr(Sigma) I` and the paper's `< 4d` ridge condition.
- Updated `scripts/run.sh` so submitted jobs regenerate the EuroSAT ViT-B/16 standard and custom-prompt artifacts before scoring.
- Submitted a one-GPU regeneration job because this precision patch changes method outputs; the existing 50-stream scores remain the latest completed support until that job finishes.

### [2026-06-07 10:40] - core_claim_plus
- Job `8065b9d6-fc7` completed the final current-code regeneration after the Eq. 10 precision patch.
- Standard EuroSAT ViT-B/16 over 50 streams: zero-shot 44.77% accuracy / 44.77 ETA10 / 44.77 worst-run accuracy; OGA 59.00% accuracy / 57.30 ETA10 / 56.19 worst-run accuracy.
- Custom-prompt EuroSAT ViT-B/16 over 50 streams: zero-shot 48.47% accuracy / 48.47 ETA10 / 48.47 worst-run accuracy; OGA 54.50% accuracy / 53.08 ETA10 / 52.83 worst-run accuracy.
- `python validate.py --compare` passed for canonical, train, and test scores; final verification marks the workspace ready for gym use at `core_claim_plus`.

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
- Completed at milestone `core_claim_plus`.
