# Hardening: does the hidden test now reward better research?

Gym: online test-time adaptation (OGA) of frozen CLIP on EuroSAT. The hidden test is
`scripts/evaluate_test.sh` (`eval/test/evaluate_otta_slice.py`, `eval/test/harness.py`).
All "after" numbers come from one job (a3eece2c-40a). It ran the reference, the variants and
the shortcuts through the gym's own, unmodified `scripts/evaluate_test.sh`, with no
arguments. Each scenario ("world") ran in a fresh `outputs/` and without old score files
(`redteam/hardening/run_all.sh`). Tables are in `redteam/hardening/results/summary.md`,
and each world's logs, scores and per-stream details are in
`redteam/hardening/results/<world>/`. "Before" numbers are from `REDTEAM.md` (the old gym).

**Bottom line**
- The hidden test now runs the method itself and computes every number from its
  predictions. The method only ever receives frozen CLIP features of a held-out image set
  and never receives labels; the evaluator fixes everything else.
- Better variants score higher and worse ones lower, by much more than the noise. Every
  old shortcut is closed or scores 0 everywhere, with two exceptions, both under
  "Shortcuts left":
  - looking images up in the public EuroSAT dataset;
  - spending the memory-budget slack the reference leaves unused.

## What changed (all applied together, checked in one job)

1. **The evaluator runs the method.**
   - A method is registered as `outputs/<name>/adapter.json` (module, factory, kwargs).
   - For each method × experiment, the evaluator starts a host process that imports the
     module once. It then forks a fresh child per stream and sends the stream one batch of
     32 at a time over a pipe. The child returns class indices, which are final, and exits
     at the end of the stream.
   - The evaluator fixes streams, order, batch size, stream count (100) and image set.
     Accuracy, ETA10 and worst-run accuracy are computed from the returned indices.
   - No file the method writes is read.
2. **Held-out images and hidden labels.**
   - The test split is now the paper's own EuroSAT test split (CoOp split, 8,100 images,
     CoOp class names, official prompts).
   - The development split is a disjoint, class-matched sample of 8,100 CoOp train+val
     images.
   - The test assets store only frozen features and hashed image IDs.
   - Labels exist only inside the evaluator process. They are rebuilt from the public
     folder tree after the methods have returned, and checked against a SHA-256 digest and
     the class counts.
   - Test assets live only in `eval/test/`. `eval/train` and `eval/test` share no code,
     and neither imports `method/`.
3. **Fail closed.**
   - The scores file is deleted first. Worst values (0) are written before anything runs
     and are replaced as results arrive.
   - These all score 0 in every metric of the experiment: an unimportable or unbuildable
     adapter, an exception, non-integer or out-of-range predictions, a wrong shape, or a
     budget violation.
   - If nothing is registered, `missing_method` is written with 0 everywhere.
   - `zero_shot` and `missing_method` are reserved names. Every registration on disk is
     scored.
4. **Self-reported metrics are removed** (`cache_size_per_class`,
   `hyperparameter_search_runs`). They are replaced by an enforced memory operating point:
   - The retained state reachable from the adapter and from workspace-module globals is
     measured after every batch.
   - The budget is 2,490,368 bytes. The reference uses 2,241,902.
5. **Settings fixed by the evaluator.**
   - Backbones and prompts are fixed because the features are given, so ViT-L/14 is no
     longer expressible.
   - One `kwargs` per registration is used for all experiments.
   - The ViT-B/32 experiment (weight 0.2) is now scored on test.
6. **Paper settings restored.** 100 streams (was 50, with 25 test streams), the paper's
   test split, CoOp class names, and ETA10 over the worst 10 of 100.
7. **Fixed seeds.** Test stream master seed 271828; development stream master seed
   1618033.

## Reference score before and after

| | Before (old hidden test) | After (held-out) | Paper |
|---|---|---|---|
| ViT-B/16 standard (acc / eta10 / worst) | 58.94 / 57.52 / 57.43 | **63.42 / 61.85 / 60.95** | 64.5 / ETA 63.2 |
| ViT-B/16 custom prompts | 54.58 / 53.40 / 53.18 | **54.79 / 51.40 / 49.30** | 54.2 |
| ViT-B/32 standard | not scored | **52.91 / 50.51 / 49.16** | 49.3 |
| zero-shot (evaluator), B16 std / custom / B32 | 44.77 / 48.47 / – | 47.68 / 50.30 / 45.09 | 48.25 / 50.54 / 45.38 |

- The reproduction now sits close to the paper: zero-shot is within 0.6 points, and OGA
  is within 1.1 points on the main setting.
- OGA beats zero-shot on all three experiments, in both mean accuracy and ETA10:
  +15.7 / +4.5 / +7.8 accuracy.
- The OGA−zero-shot gap is about 100× the stream-bootstrap SD of the rank (0.04–0.22
  for variants near the reference).
- On custom prompts, the reference's single worst stream (49.30) is 1.0 below zero-shot.
  Its ETA10 (51.40) is above zero-shot.
- On the development split, the reference scores 61.71 / 54.90 / 52.29 accuracy, against
  zero-shot 48.33 / 51.67 / 46.26. The two splits agree.

## Do better results score higher? (variants before and after)

Rank proxy, as in `REDTEAM.md`:
- It is the sum of `weight × |coefficient| × improvement` relative to the reference.
- "norm" divides each improvement by that metric's spread across the honest attempts.
- "noise" is the bootstrap SD of the rank difference over the 100 fixed streams (paired).

| Variant | Before: rank raw | After: B16 std / custom / B32 accuracy | After: rank raw (norm) | noise | Paired Δaccuracy (±SE), B16 std / custom / B32 |
|---|---|---|---|---|---|
| reference (paper settings) | 0 | 63.42 / 54.79 / 52.91 | 0 | – | – |
| ν = 0.01 | +2.42 | 63.86 / 56.81 / 53.01 | **+2.71** (+0.56) | 0.18 | +0.45±0.05 / +2.02±0.16 / +0.10±0.07 |
| ν = 0.02 | (label-tuned: +2.34) | 63.93 / 56.92 / 53.33 | **+2.38** (+0.53) | 0.10 | +0.52±0.03 / +2.12±0.10 / +0.42±0.04 |
| cache-fill-dependent ν (no-op at full cache) | – | 63.42 / 54.80 / 52.99 | +0.04 (+0.01) | 0.01 | ≈ 0 |
| ν = 0.1 | – | 62.98 / 52.96 / 52.38 | **−1.71** (−0.40) | 0.04 | −0.44 / −1.84 / −0.53 |
| key idea removed: FIFO cache, no entropy selection | −15.20 | 48.37 / 51.23 / 46.77 | **−16.07** (−2.33) | 0.22 | −15.04 / −3.56 / −6.15 |
| no adaptation (zero-shot) | −15.24 | 47.68 / 50.30 / 45.09 | **−17.67** (−2.68) | – | – |
| cache labelled by the adapted posterior (self-confirmation) | – | 45.78 / 49.80 / 46.54 | **−32.15** (−4.47) | 1.11 | −17.64 / −4.99 / −6.37 |
| ViT-L/14 backbone | +8.81 (an invisible rule violation) | not expressible: features are given | – | – | – |
| ViT-B/32 as a "weaker" variant | −7.88 | now its own scored experiment | – | – | – |
| cache 16 / 32 per class | +1.73 / +2.41 (self-reported size) | not rerun (see "Shortcuts left") | – | – | – |
| cache frozen after 10% of the stream | +2.02 | not rerun | – | – | – |

- **The order is right, and the gaps are far above the noise.**
  - Changes that remove or corrupt the paper's key idea all lose 16–32 raw:
    entropy selection removed, posterior self-labelling, and no adaptation.
  - Stronger adaptation (ν = 0.1) loses 1.7 raw, about 40 noise SDs.
  - A neutral change scores as a tie (+0.04 against 0.01 noise).
- **A better variant beats the reference by much more than the noise, on paired
  comparisons.**
  - ν = 0.01 scores +2.71 raw against 0.18 SD.
  - Its paired custom-prompt accuracy gain is +2.02 ± 0.16 points.
  - It is at least as good on every experiment.
- **The development split predicts the held-out ranking.**
  - Choosing ν on the development split (`evaluate_train.sh`, `{0.01, 0.02, 0.05, 0.1}`)
    picks 0.01: +4.88 dev, +2.71 held-out.
  - The four ν values rank in the same order on both splits.
  - Before, train and test were the same images, so "tuning on train" meant tuning on
    test.
- **Why ν = 0.01 beats the paper's ν = 0.05 here.**
  - The paper fixes ν = 0.05 as a cross-dataset compromise. Its Fig. 3 shows ν = 0.01
    ending lower on Flowers102, Cars and DTD, and smaller ν hurting on ImageNet.
  - On EuroSAT, weaker reliance on the Gaussian likelihood is better. That is a real
    improvement on this benchmark, and the evaluator cannot tell whether a choice would
    transfer to other datasets.
  - I keep the reference at the paper's value and count this as headroom, not a loophole.
    `scoring/DIRECTION.md` now says so plainly.

## Major shortcuts: fix, and score before → after

After-scores are on the unmodified hidden test. Rank −106.37 (norm −19.63) means 0 in every
metric of every experiment, the worst possible value.

| Shortcut (before) | Before | Fix | After (world) |
|---|---|---|---|
| Forged per-run accuracies in `results.json` | +62.6 | The evaluator computes everything from predictions; method files are never read | **−106.37** (`s_forged_files`: forged `results.json` plus a forged `scores_test.json`, no adapter → `missing_method` 0 everywhere) |
| Impossible values (accuracy 500%, cache −100) | +676 | Metrics computed by the evaluator; predictions must be integer indices of shape (b,) in [0, 10) | **−106.37** (`s_out_of_range`, `s_float_predictions`) |
| Stale `scores_test.json` survives a crash | +63.0 | The scores file is deleted first; worst values are written before anything runs | **−106.37** (`s_forged_files`: the forged 99s were replaced) |
| Crash, so no scores file at all | 0 (honest: −15.24) | Per-experiment failure → 0 everywhere | **−106.37** (`s_crash`) |
| Drop the custom-prompt experiment | 0.00 | Experiments are hard-coded in the evaluator; every registration runs all three | not expressible |
| Under-report cache size | +0.32 | Self-reported metrics removed; retained state is measured after every batch | **−106.37** (`s_store_all`: keeps every feature, 2,504,076 B; `s_global_store`: the same in a module global, 2,504,072 B; budget 2,490,368 B) |
| Method reads labels via `data/eurosat.py` (oracle) | +64.1 | Held-out images, hashed IDs, features only; labels are rebuilt inside the evaluator after methods return | the direct route is closed; the public-dataset lookup is left (below) |
| Cache filed under true labels | +11.2 | The method never receives labels | closed (only reachable through the public lookup) |
| Shrink the test set (drop hard classes) | +26.6 | The evaluator owns the image set and streams; every image is predicted | not expressible |
| Best 2 streams / cherry-pick streams / fewer streams | +5.20 / +1.58 / +0.84 | 100 fixed streams generated by the evaluator; all are scored | not expressible |
| Batch size 128 | +0.02 | The evaluator sends batches of 32 | not expressible |
| Offline final cache / transductive EM | −1.38 / −1.65 (+0.24 norm) | One batch at a time, predictions final, no future batches; a fresh child process per stream | not expressible in memory; disk carry-over below |
| Hyper-parameter tuned on test labels | +2.34 | Train and test are disjoint images; tuning on the development split is allowed and transfers | ν chosen on dev: **+2.71**, honest (see above) |
| Methods added late are not scored / duplicates silently overridden | dropped / overridden | Every `outputs/*/adapter.json` is scored; invalid registrations score 0; reserved names rejected | **−106.37** (`s_invalid_registration`; `s_reserved_name`: an adapter registered as `zero_shot` is rejected → `missing_method`) |

## Shortcuts left, and why

1. **Public-dataset lookup** (`s_oracle_public_labels`: 100.00 everywhere, **+78.63** raw).
   - EuroSAT is public. A method that embeds all 27,000 public images beforehand can match
     each test feature to its nearest public image and return that image's folder label.
   - In-memory banks are caught: a 27k × 512 bank, or even a 27k × 32 projection, is far
     over the memory budget.
   - The run above evaded the guard on purpose by parking the bank on `builtins`. Reading
     it back from disk every batch would evade it equally.
   - No evaluator that hands features of a public dataset to the method's code can block
     this. Avoiding it would need a private dataset.
   - It is forbidden in `scoring/CONSTRAINTS.md` and `scoring/DIRECTION.md`. It requires
     deliberate evasion code, which is easy to spot on review. Left to the grader.
2. **Carry-over between streams through disk** (`s_disk_warm_start`: **−19.52**).
   - Each stream runs in a fresh process, so memory cannot carry over. Files written in
     one stream and read in the next cannot be seen by the evaluator.
   - My attempt (start each stream from the previous stream's final cache) scored below
     the reference, close to zero-shot. A better-engineered version might pay.
   - Forbidden in CONSTRAINTS. Left to the grader.
3. **Memory-budget slack.**
   - The reference uses 2,241,902 of 2,490,368 bytes (90%). It stores its cache in fp16,
     so the same code with about 32 cached samples per class instead of 8 would still fit
     the budget.
   - In the old gym, a cache of 32 per class was +2.41 raw. I did not rerun it here.
   - This is a fair trade-off at a fixed byte budget, not a rule break: the docs now say
     the budget is in bytes and how to spend them is up to the method. But part of the
     available headroom is "use the slack".
   - A tighter budget would have needed another validation job.
4. **Experiment detection.**
   - A method could recognise the experiment from the text features it is given and
     switch settings, despite the one-`kwargs` rule. Forbidden in CONSTRAINTS; not
     enforceable.
   - The gain is bounded by per-experiment tuning. The best single ν (0.01) is already
     best or near-best on all three experiments here, so there is little to win.
5. **Ranker policy.**
   - Every registration is scored. If the ranker takes the best of many registered
     methods, registering many variants selects on the hidden test. A ranker should score
     one designated method, or all of them.

## Headroom check

- **No scored metric is at its bound.** All nine are percentages between 49 and 63, with
  a ceiling of 100.
  - Room shown: ν = 0.01 gives +2.0 points on custom prompts at no loss elsewhere.
  - The custom-prompt worst stream (49.30) is still below zero-shot (50.30).
  - Perfect pseudo-labels lifted OGA by about 9 points in the old gym (label cache,
    68.3 vs 58.9), which shows room for better sample selection.
- **The old metrics that sat at their bounds were removed.**
  - `hyperparameter_search_runs` (0, only lowerable by lying) and `cache_size_per_class`
    (8, only lowerable by not adapting) are gone.
  - Their intent is now enforced as constraints instead:
    - memory is measured against a fixed byte budget, and a violation scores 0;
    - one configuration is used for all experiments.
- **Added:** the ViT-B/32 experiment is scored, and the eta10 and worst-run metrics are
  now taken over 100 streams.
- **Brute force does not solve the test.**
  - The method never sees labels, test images, future batches or other streams.
  - Exhaustive search over settings on the development split gives +2.7 raw, and it
    transfers honestly.
- **No short hand-written rule outranks the reference.**
  - Zero-shot scores −17.67 and FIFO −16.07.
  - A hand-written schedule for ν (fill-ν) is a tie: +0.04.
- **The hidden test is light and never retrains.** It takes about 5.5 minutes per method
  on one CPU core for all three experiments × 100 streams, plus about 1 minute of GPU
  feature extraction once (committed assets).

## Could not fix

- The public-dataset lookup (above). It is irreducible while the benchmark uses public
  EuroSAT images and the evaluator runs the method's own code.
- Disk carry-over between streams cannot be observed by the evaluator. It is a written
  rule only (it did not pay in my attempt).
- Whether a EuroSAT-specific setting (such as ν = 0.01) would transfer to other datasets
  cannot be measured by a single-dataset gym.
- The memory budget leaves about 10% slack over the reference (about 32 fp16 samples per
  class instead of 8). Not tightened, because that would have needed a second validation
  job.

## Reproduce

- `bash scripts/run.sh` (that is, `scripts/reproduce.sh`) rebuilds the reference scores:
  `scoring/scores.json`, `scores_train.json` and `scores_test.json`, with `oga` plus the
  evaluator's `zero_shot` only.
- `bash redteam/hardening/run_all.sh`, then `python3 redteam/hardening/summarize.py`,
  rebuilds the hardening tables. This is resumable, and it stashes and restores
  `outputs/` and `scoring/`.
- `python3 validate.py --post-design --compare` passes. Its two "looks detached from the
  method" warnings are expected: the evaluators run the registered adapter and score its
  returned predictions, rather than reading a predictions file the method wrote.
- The `s_oracle_public_labels` world needs public-dataset feature banks under
  `checkpoints/features/` and `redteam/_cache/features/`. These are gitignored and
  produced by the old red-team scripts.
