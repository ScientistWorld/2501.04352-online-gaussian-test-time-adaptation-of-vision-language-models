# Train/Test Evaluation Design Notes

## Checks Performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side for copy-paste errors.
- Read `eval/train/evaluate_otta_slice.py` and `eval/test/evaluate_otta_slice.py` for method coupling, train/test leakage, scalar-only scoring shortcuts, and metric coverage.
- Checked `scoring/reference.json` for paper-agreement metrics, missing metric metadata, and hardware-dependent speed metrics.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test shell entry points only; no evaluators or experiments were run.

## Changes Made

- Tightened both slice evaluators so non-baseline methods must provide `per_run_accuracy`; scalar-only `accuracy` is accepted only for zero-shot baseline names. This closes the shortcut where a future method could emit one aggregate number and receive identical train/test scores.
- Added non-finite value checks for per-run and scalar accuracies before scoring.
- Added `worst_run_accuracy` to both train and test outputs. This complements mean accuracy and ETA by exposing catastrophic stream-order failures that a method tuned to the visible slice might hide.
- Kept train and test evaluator code duplicated rather than cross-imported, preserving split independence.
- Added required `description` fields for all nonzero-coefficient metrics in `scoring/reference.json`, and added the new `worst_run_accuracy` metric to each existing experiment.

## Runtime Concerns For Next Iteration

- The held-out split is an even/odd split of stream-order runs, not a separate image subset. That matches the paper's emphasis on OTTA stream variability, but a runner should confirm the final method artifacts contain enough independent stream runs for both slices.
- Zero-shot baselines have one deterministic stream-invariant value, so train/test are necessarily identical for that baseline. This is intentional; adaptive methods now need per-run values.
- `worst_run_accuracy` may be noisy when an artifact has very few runs. The evaluator only enforces at least two per-run values for non-baselines; the runner should prefer artifacts with many runs, ideally matching the paper's 100-run protocol when compute permits.
- The test evaluator uses `scoring/scores_train.json` only to require the same experiments and method names on test. If train scores are absent, it falls back to scoring all discovered artifacts; final held-out execution should generate train scores first when method coverage enforcement is desired.
