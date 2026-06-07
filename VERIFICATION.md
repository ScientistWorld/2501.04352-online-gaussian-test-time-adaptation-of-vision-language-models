# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`. The claimed milestone is justified
by existing EuroSAT ViT-B/16 standard-prompt and custom-prompt artifacts where
OGA improves over zero-shot CLIP, and the method implementation is recognizably
the paper's online Gaussian adaptation rather than a surrogate.

## Issues Found

- **Critical, resolved**: `scripts/run.sh` and the tracked scores were not
  fully aligned with the latest method code because the Eq. 10 Bayes-Ridge
  precision correction changes OGA outputs. Job `8065b9d6-fc7` regenerated the
  active canonical, train, and test score artifacts from current code.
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
- Submitted and reviewed job `8065b9d6-fc7`, which completed both active
  EuroSAT ViT-B/16 standard/custom OGA reproductions over 50 streams and wrote
  refreshed `scoring/scores.json`, `scoring/scores_train.json`, and
  `scoring/scores_test.json`.
- Re-ran `python validate.py --compare` after the regeneration; validation
  passes for the final score package.

## Final Judgment

The workspace is ready for gym use. Problem and evaluation files are
method-agnostic, `eval/` does not import from `method/`, download paths are
portable, and scoring coefficients measure scientific performance rather than
deviation from paper values. The final regenerated scores support the paper's
core claim and one additional prompt-setting axis.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: active reproduction covers EuroSAT ViT-B/16 standard and
  custom-prompt settings only, not the paper's full 11-dataset evaluation.
