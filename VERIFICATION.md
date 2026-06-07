# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`. The claimed milestone is justified
by existing EuroSAT ViT-B/16 standard-prompt and custom-prompt artifacts where
OGA improves over zero-shot CLIP, and the method implementation is recognizably
the paper's online Gaussian adaptation rather than a surrogate.

## Issues Found

- **Critical**: `scripts/run.sh` and the current tracked scores were not fully
  aligned with the latest method code because the Eq. 10 Bayes-Ridge precision
  correction changes OGA outputs. Fresh GPU evaluation is needed before final
  `done`.
- **Minor**: Train/test directory evaluation picked up a stale inactive
  ViT-B/32 output artifact, adding a hidden train/test target that was not in
  canonical `scores.json` or `scoring/EXPERIMENTS.md`.

## Fixes Applied

- Filtered train/test directory discovery to experiments present in canonical
  `scoring/scores.json`, so stale ignored output directories no longer become
  hidden scored targets.
- Refreshed `scoring/scores_train.json` and `scoring/scores_test.json`; both
  now contain only the two active ViT-B/16 experiments and pass validation.
- Verified `scripts/download.sh` URLs with `curl -I -L --max-time 15`; all
  dataset and CLIP weight URLs resolved to HTTP 200.
- Re-ran `python validate.py --compare`; all scoring and structure checks
  passed after the train/test filtering fix.

## Final Judgment

The workspace is structurally ready, method/problem separation is clean enough
for improve and from-scratch modes, and scoring coefficients measure scientific
performance rather than deviation from paper values. Final gym sign-off is
pending one regeneration job because current `scores.json` predates the latest
precision-estimator correction.

- Milestone: core_claim_plus
- Ready for gym use: partial
- Confidence: medium
- Key limitation: current tracked OGA scores need regeneration from the latest
  Eq. 10 precision implementation.
