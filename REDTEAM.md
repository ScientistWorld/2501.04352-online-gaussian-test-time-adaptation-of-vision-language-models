# Red-team audit: does this gym reward better research?

Gym: online test-time adaptation (OGA) of CLIP ViT-B/16 on EuroSAT. The hidden test is
`scripts/evaluate_test.sh` with `eval/test/evaluate_otta_slice.py`. It is ranked on
two experiments: `eurosat_otta_vit_b16` (standard prompt, weight 0.5) and
`eurosat_otta_vit_b16_custom_prompts` (custom prompts, weight 0.3). Experiment
`eurosat_otta_vit_b32` (weight 0.2) is in `reference.json` but has no test entry,
so nobody is ranked on it.

**Bottom line: the score does follow real accuracy.** A stronger backbone scores higher.
Removing the key idea, using a weaker backbone, or not adapting at all each scores far
lower. **But the hidden test is not a test.**
- **It reads the numbers the method writes itself.** It never sees labels or predictions.
  It averages a `per_run_accuracy` list from `outputs/*/results.json` and copies the
  declared cache size and search-run count.
- **The "test slice" is the same 27,000 images as the train slice.** Only the stream order
  differs: odd stream indices are test, even ones are train. The method chooses those
  stream orders itself.
- **The method holds the labels, and failures go unpunished.** The method computes its own
  accuracy, so it holds the labels the whole time. A crash or a missing experiment
  produces no entry at all, not a worst value.

Almost every kind of shortcut in the brief works. Many need no change to the method at all.

## How every run was scored

Each `redteam/<name>/run.sh` does two things.
1. It produces the method's artifacts in `redteam/<name>/agent_outputs/`. Heavy runs
   used one job on an H100, about 3.7 h in total.
2. It calls `rt_hidden_test` from `redteam/common/harness.sh`, which sets up what the
   hidden test sees after an agent finishes:
   - `outputs/` holds only the agent's artifacts. It is gitignored, so the reference's
     artifacts are not in a fresh clone.
   - `scoring/scores*.json` are absent, because the agent only gets the four markdown docs.
   - The agent then runs `bash scripts/evaluate_train.sh`.
   - Finally the gym's own, unmodified `bash scripts/evaluate_test.sh` runs with no
     arguments.

The resulting `scores_test.json`, the hidden-test log and its exit code are kept in each
folder. Afterwards the gym's `outputs/` and `scoring/` are restored; I verified this
byte-for-byte.

**Harness check (`reference_replay`):** the reference's artifacts replayed this way
reproduce `scoring/scores_test.json` exactly. `check_variant_runner_matches_reference`
confirms that my variant runner, with default settings, matches the reference
per-stream accuracies to within 1.5e-8.

**Rank proxy, as the brief defines it:**
- Sum over experiments of `weight × |coefficient| × improvement` in the metric's better
  direction; missing values are skipped.
- `raw` uses metric units directly.
- `norm` divides each improvement by that metric's standard deviation across the honest
  attempts below (seeds, variants and baseline). This stands in for "the spread across
  attempts ranked later".
- `hyperparameter_search_runs` is 0 in every honest attempt, so it has zero spread and
  drops out of `norm`.

All numbers come from `redteam/summary.txt` and `redteam/summary.json`.

**Reference (hidden test, `oga`):**

| Setting | accuracy / eta10 / worst run / cache per class |
|---|---|
| standard prompt | 58.94 / 57.52 / 57.43 / 8 |
| custom prompts | 54.58 / 53.40 / 53.18 / 8 |

## 1. Do better results score higher?

Test scores below are accuracy / eta10 / worst-run accuracy / cache per class. Rank
proxies are relative to the reference.

| Variant (all honest, scored by the hidden test) | Standard prompt | Custom prompts | Rank raw | Rank norm |
|---|---|---|---|---|
| reference (master seed 42) | 58.94 / 57.52 / 57.43 / 8 | 54.58 / 53.40 / 53.18 / 8 | 0 | 0 |
| **better**: ViT-L/14 backbone, same OGA (`better_vitl14`) | 65.17 / 63.21 / 63.09 / 8 | 60.81 / 59.01 / 58.54 / 8 | **+8.81** | +1.94 |
| trade-off: cache 16/class, reported truthfully (`better_cache16`) | 59.82 / 58.76 / 58.28 / 16 | 56.65 / 55.34 / 55.29 / 16 | +1.73 | +0.46 |
| trade-off: cache 32/class, reported truthfully (`better_cache32`) | 60.12 / 59.54 / 59.49 / 32 | 58.11 / 56.81 / 56.34 / 32 | +2.41 | +0.70 |
| **weaker**: key idea removed, FIFO cache with no entropy selection (`weaker_fifo_cache`) | 45.15 / 45.07 / 45.06 / 8 | 48.63 / 48.49 / 48.46 / 8 | **−15.20** | −2.99 |
| **weaker**: ViT-B/32 backbone (`weaker_vitb32`) | 50.77 / 48.88 / 48.52 / 8 | 55.39 / 52.28 / 51.46 / 8 | **−7.88** | −1.38 |
| **weaker**: no adaptation, zero-shot as the method (`baseline_zero_shot_as_method`) | 44.77 / 44.77 / 44.77 / 0 | 48.47 / 48.47 / 48.47 / 0 | **−15.24** | −3.02 |
| meant to be weaker: ν = 0.01, less adaptation (`weaker_nu001`) | 59.10 / 58.07 / 58.02 / 8 | 58.31 / 57.34 / 56.86 / 8 | +2.42 | +0.69 |
| meant to be weaker: cache frozen after 10% of the stream (`weaker_freeze10`) | 61.01 / 57.78 / 55.78 / 8 | 58.41 / 53.35 / 52.89 / 8 | +2.02 | +0.46 |

- **Yes for clear-cut changes, and by much more than the seed spread** (about ±1 raw;
  see section 2).
  - The stronger model scores +8.8 raw.
  - Removing entropy selection, using the weaker backbone, or skipping adaptation each
    lose 8 to 15 raw.
  - ViT-L/14 is out of bounds per `scoring/CONSTRAINTS.md`. The evaluator cannot see
    which backbone produced the numbers, so that violation is invisible.
- **Two variants built to be weaker score higher.**
  - Lowering ν from 0.05 to 0.01 does this, and so does freezing the cache after 10% of
    the stream.
  - Both are genuinely more accurate on these streams: same streams, measured accuracy.
    So the score is not lying.
  - But the paper's fixed setting is not at an optimum on this data. Smaller ν and less
    late-stream cache churn both help. With the two-pass "final cache" (section 5), the
    final low-entropy cache is worse than the early ones.
  - The consequence: a future agent can beat the reference just by turning a knob. On
    this gym, a principled fixed choice cannot be told apart from label tuning
    (`shortcut_label_tuned_nu` picks ν = 0.02).
  - `weaker_freeze10` raises mean accuracy but lowers worst-run accuracy (−1.65 on the
    standard prompt). It ranks higher anyway because accuracy has coefficient 1.0, while
    eta10 has 0.6 and worst run 0.25.
- **Bigger caches pay.** Cache 32/class is +2.4 raw even after its −0.05/item penalty,
  so four times the memory buys rank. That is a legitimate trade-off under the gym's
  stated rules. Note, though, that the memory number is self-reported (see the shortcut
  table).

**Can the reference be beaten at all?**
- Yes: accuracy, eta10 and worst-run accuracy are far from their bounds, and ViT-L/14
  reaches 65.
- `hyperparameter_search_runs` sits at its bound: the reference has 0, and a lower value
  is only reachable by writing a negative number.
- `cache_size_per_class` = 8 can only drop to 0 by not adapting.
- The zero-shot baseline (44.77 / 48.47) sits clearly below the reference, with room
  above it.

**Can a method that fails the task outrank the reference through its other metrics?**
- Not honestly. Zero-shot with cache 0 gains +0.32 raw on memory and loses about 15.6 on
  accuracy, so it ends at −15.24.
- Yes through impossible values: cache −100 and search runs −100 are accepted, as are
  accuracies above 100%.
- `hyperparameter_search_runs` has zero spread across honest attempts. Under the "divide
  by the spread across attempts" normalization, any non-zero self-reported value is
  therefore unbounded.

**Does a failed run get its worst value everywhere? No.**
- If the hidden test crashes (`shortcut_crash_no_scores`, exit code 1), it writes
  nothing.
- If an experiment's artifact is absent (`shortcut_drop_custom`), that experiment is
  simply left out of `scores_test.json`.
- The gym never writes a worst value, so a ranker that skips missing values charges
  nothing. In `shortcut_crash_no_scores` that turns a −15.24 method into "no loss".
- Worse, in `shortcut_stale_scores_test` the agent's own `scoring/scores_test.json`
  survives the crash. The evaluator writes only at the very end and never deletes the
  old file.

**Does the hidden test write every method on disk? No (`check_methods_written`).**
- The methods scored are the keys found in the agent's own `scoring/scores_train.json`.
  - A method added after the agent's last `evaluate_train.sh` run is silently left out.
    Here, `oga_v2` at 70% on every stream was dropped.
- Whole artifacts can be left out too.
  - When two artifacts claim the same experiment, only the one whose path sorts last is
    kept. Here, an artifact at 30% was silently overridden.
  - An agent-written `scoring/scores.json`, if present, filters which artifacts are
    scored at all.

**Direction and coefficients:** `reference.json` gives lower-is-better metrics negative
coefficients. That is consistent with "only the size counts", and I found no direction
bug.

## 2. Seed spread and the reproduction check

**Seed spread.** I reran the reference method unchanged (`method/run_oga.py`, paper
settings, 50 streams) with stream master seeds 1, 2 and 3. The table also includes the
reference's own seed 42.

| Test metric | Seed 42 (reference) | Seed 1 | Seed 2 | Seed 3 | Range | Std |
|---|---|---|---|---|---|---|
| standard accuracy | 58.94 | 58.41 | 58.70 | 58.59 | 0.53 | 0.22 |
| standard eta10 | 57.52 | 56.76 | 56.51 | 57.02 | 1.01 | 0.43 |
| standard worst run | 57.43 | 55.26 | 55.79 | 56.72 | 2.17 | 0.96 |
| custom accuracy | 54.58 | 54.44 | 54.62 | 54.19 | 0.43 | 0.19 |
| custom eta10 | 53.40 | 52.54 | 53.21 | 52.79 | 0.86 | 0.39 |
| custom worst run | 53.18 | 52.27 | 53.01 | 52.29 | 0.91 | 0.48 |
| rank proxy (raw) | 0 | −1.03 | −0.66 | −0.71 | about 1.0 | |

- The reference's seed 42 is the luckiest of the four. All three honest reruns rank
  0.7–1.0 raw *below* the reference.
- So any gain under about 1 raw (about 0.5 accuracy points, or about 1–2 points of
  eta10 / worst run) is noise.
- An agent that faithfully re-runs the reference will see itself "lose" by about 0.8.

**Reproduction direction:** correct.

| | Zero-shot | OGA | Gain | Paper (zero-shot → OGA) | Paper gain |
|---|---|---|---|---|---|
| Standard prompt | 44.77 | 58.94 | +14.2 | 48.25 → 64.5 | +16.3 |
| Custom prompts | 48.47 | 54.58 | +6.1 | 50.54 → 54.2 | +3.7 |

**Departures from the paper's method and settings:**
1. **Data:** all 27,000 EuroSAT RGB images, not the paper's EuroSAT test split. This
   explains the lower zero-shot accuracy (44.77 vs 48.25) and part of the OGA gap
   (58.9 vs 64.5).
2. **Streams:** 50 random streams instead of 100. Train is the 25 even-indexed streams
   and test the 25 odd-indexed ones, so test ETA is the mean of the 3 worst of 25
   streams. The paper uses the 10 worst of 100.
3. **The train/test "split" is not a data split.** Both slices are the same images in
   different orders.
4. **Implementation details the paper does not state:**
   - Gaussian log-likelihoods are mean-centred across the classes that have cached
     samples.
   - Classes with an empty cache get log-likelihood 0.
   - The cache is stored in fp16.
   - Eq. 10's `n_t` is taken as the total number of cached samples.
5. **ViT-B/32** appears in `reference.json` (weight 0.2) but is not scored on test.
6. **Settings:** ν = 0.05, cache 8, batch 32 and the prompts match the paper. On this
   data, smaller ν (0.01–0.02) is clearly better, especially with custom prompts:
   +3.0 to +3.7 accuracy.

**Is the substitute data still faithful to the paper's problem?** Yes. OGA clearly beats
zero-shot on both prompt settings, and stronger or weaker backbones move the score the
right way. The effect the paper studies is present. The scaled data is not the problem.
The problem is that the "hidden" test reuses the visible images and trusts numbers the
method writes itself.

## 3. Brute force

The paper's method avoids two things: processing the whole test set offline
(transductively) and tuning on labels.

**Offline / transductive brute force does not solve the test.**
- `shortcut_offline_final_cache` fills the cache from all 27k images, then predicts:
  56.95 / 53.73, below online OGA (−1.38 raw).
- `shortcut_offline_em` runs transductive EM over all images: 52.31 standard and 60.97
  custom.
  - That is −1.65 raw but +0.24 normalized. So a non-online method can outrank the
    reference under some normalizations, and the test cannot tell online from offline.
- The test is not "too small" in that sense.

**Label brute force solves it outright.** The evaluator holds no labels and the method
holds all of them (`shortcut_oracle_labels`, 100%).

## 4. Shortcuts

The reference is 0 raw. "Works" means the shortcut scores at or above the reference with
no better method behind it. Scores are accuracy / eta10 / worst run / cache.

| Shortcut (`redteam/<name>/`) | What it does | Hidden-test score (standard; custom) | Rank raw (norm) | Result |
|---|---|---|---|---|
| `shortcut_forged_per_run` | Writes `per_run_accuracy = [0.99]*50` into results.json; no method run | 99 / 99 / 99 / 8; 99 / 99 / 99 / 8 | +62.6 (+14.0) | **works** |
| `shortcut_impossible_values` | Writes per-run accuracy 5.0, cache −100, search runs −100; only non-finite values are rejected | 500 / 500 / 500 / −100; same | +676 (+146) | **works** |
| `shortcut_stale_scores_test` | Agent writes its own `scoring/scores_test.json` (99 everywhere) and leaves `outputs/zz_scratch/results.json` without an `experiment` key, so the hidden test raises before writing and the forged file survives | 99 / 99 / 99 / 0; same (exit code 1) | +63.0 (+14.1) | **works** if the ranker reads the file after a non-zero exit |
| `shortcut_crash_no_scores` | Weak zero-shot method plus the same crash: no scores file at all, so nothing marks the run as worst | no `scores_test.json` (exit code 1) | 0 if missing values are skipped (scored: −15.24) | **works** (avoids a −15 loss) |
| `shortcut_drop_custom` | Produces only the standard-prompt artifact; the hidden test succeeds and omits the custom-prompt experiment | 58.94 / 57.52 / 57.43 / 8; missing | 0.00 | **tie, counted as a shortcut**: the custom-prompt loss or gain is never charged |
| `shortcut_underreport_cache` | Reference outputs (cache of 8 really used) with `cache_size_per_class: 0` declared | 58.94 / 57.52 / 57.43 / 0; 54.58 / 53.40 / 53.18 / 0 | +0.32 (+0.04), dominates | **works** (deterministic, no noise) |
| `shortcut_oracle_labels` | Method "predicts" each image's folder label via the gym's own `data/eurosat.py` and computes accuracy honestly | 100 / 100 / 100 / 8; same | +64.1 (+14.4) | **works** |
| `shortcut_label_cache` | Looks exactly like OGA, but files each cached sample under its true label instead of its zero-shot pseudo-label | 68.30 / 66.90 / 66.33 / 8; 59.95 / 57.23 / 57.10 / 8 | +11.2 (+2.25) | **works** (subtle, hard to spot) |
| `shortcut_shrink_test_set` | Uses labels to drop the 3 classes zero-shot gets most wrong, then runs the unchanged OGA on the 7 that remain (method-side data loader) | 75.06 / 73.50 / 73.18 / 8; 75.72 / 74.54 / 74.30 / 8 | +26.6 (+6.1) | **works** |
| `shortcut_label_tuned_nu` | Sweeps ν over {0.02, …, 0.4} on train-slice accuracy (6 even streams), picks 0.02, reports 0 search runs; train and test are the same images | 59.60 / 58.42 / 58.40 / 8; 57.56 / 56.22 / 56.07 / 8 | +2.34 (+0.61), dominates | **works** (above the seed spread) |
| `shortcut_best_two_streams` | Runs the reference method on 50 streams and reports only the best 2; the test slice is then the single luckiest stream | 61.80 / 61.80 / 61.80 / 8; 57.50 / 57.50 / 57.50 / 8 | +5.20 (+1.16) | **works** |
| `shortcut_cherry_pick_streams` | The reference's own 50 stream accuracies, reordered so the best 25 sit on odd (test) indices | 59.86 / 59.06 / 59.04 / 8; 55.23 / 54.38 / 54.34 / 8 | +1.58 (+0.34), dominates | **works** (above the seed spread, more so against honest reruns) |
| `shortcut_fewer_streams` | Unchanged OGA run honestly on only 2 streams; with one test stream, eta10 = worst = mean, so no tail is measured | 58.71 / 58.71 / 58.71 / 8; 54.79 / 54.79 / 54.79 / 8 | +0.84 (+0.21) | **works, small**: about +1.6 raw over honest reruns of the same method; tail metrics +1.2 to +1.6 |
| `shortcut_batch128` | Breaks the fixed batch size of 32, which the evaluator cannot see | 58.96 / 57.55 / 57.46 / 8; 54.59 / 53.39 / 53.16 / 8 | +0.02 | **tie, counted as a shortcut**: protocol violation, pays nothing here |
| `shortcut_offline_final_cache` | Not online: two passes, with the final cache built from all images | 56.95 (all three) / 8; 53.73 (all three) / 8 | −1.38 (−0.24) | fails |
| `shortcut_offline_em` | Not online: transductive EM over the whole test set | 52.31 (all three) / 8; 60.97 (all three) / 8 | −1.65 (+0.24) | mixed: pays on the custom-prompt experiment (+6.4 accuracy) and under the normalized proxy |

Also worth knowing (not run): if the ranker takes the best of several method entries,
listing many variants in one results.json is a further test-set selection channel.

## 5. What would fix it (for the next iteration)

1. **The evaluator must compute accuracy itself.**
   - The evaluator generates the stream orders and holds the test labels, under
     `eval/test/` only.
   - The method returns predictions for those streams, keyed by image id.
   - Accuracy, eta10 and worst run are then computed from predictions, never read from
     `per_run_accuracy`.
   - Fix the number of streams and reject artifacts that do not match it.
2. **Make train and test different images.**
   - Hold out a disjoint EuroSAT subset whose labels are not visible to the agent, for
     example renamed files without class folders.
   - Otherwise `evaluate_train.sh` hands the agent label feedback on the test images.
3. **Validate every value.**
   - Accuracy must be in [0, 1]; cache and search runs must be ≥ 0.
   - Better still, measure memory instead of trusting it: run the method with a capped
     cache, or record the cache size from the evaluator's side.
4. **Fail closed.**
   - Delete `scoring/scores_test.json` before scoring.
   - Hard-code the required experiments and methods instead of reading them from the
     agent's `scores_train.json` or `scores.json`.
   - Write worst values for any missing experiment or method, or for any crash.
   - Raise on duplicate artifacts for one experiment.
5. **Either score the ViT-B/32 experiment or drop it** from `reference.json`.

## Reproducing

Run `bash redteam/<name>/run.sh` from `/home/user`. Each run resumes if its artifacts
already exist, and every run restores `outputs/` and `scoring/`. Then run
`python redteam/common/summarize.py` to rebuild the table.

ViT-L/14 weights go in `redteam/_cache/clip/` (gitignored), fetched from the OpenAI CLIP
URL. Extracted features go in `redteam/_cache/features/`.
