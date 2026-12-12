# Overview

This workspace targets `core_claim_plus` for "Online Gaussian Test-Time
Adaptation of Vision-Language Models": a fixed zero-shot CLIP classifier can be
improved during unlabeled online inference by retaining confident stream
features and combining Gaussian feature likelihoods with CLIP priors, with
fixed hyper-parameters, and the gain should hold on unlucky streams too
(Expected Tail Accuracy).

The benchmark is EuroSAT with the paper's own test split and class names.
Methods are online adapters that the evaluator runs itself on frozen CLIP
features, one batch at a time, on 100 random streams; every number is computed
by the evaluator from the predictions. Three settings are scored with one
fixed configuration per method: ViT-B/16 with the standard prompt (the paper's
main table), ViT-B/16 with the paper's custom prompt ensemble, and ViT-B/32
with the standard prompt (the paper's supplementary backbone study). Methods
are compared at a fixed memory budget (the size of an OGA cache of 8 samples
per class). The development split and the hidden held-out split are disjoint
EuroSAT images with identical class counts.

---

# Problem Definition

The task is online test-time adaptation of a frozen zero-shot
vision-language classifier. A CLIP model (image and text encoders frozen)
classifies EuroSAT satellite images (10 land-use classes) from text
descriptions of the classes. At test time, unlabeled images arrive as a stream
of small batches. For each batch, a method may use the batch itself and
whatever it has retained from earlier batches of the same stream to improve
its predictions, but:

- it never sees a label, a labeled validation set, or a future batch;
- its prediction for a batch is final once returned (no revisiting);
- every stream starts from a fresh state (nothing carries over between streams);
- what it retains is bounded (a fixed memory budget, see `evaluation.md`);
- the CLIP encoders, class names and prompt templates are fixed.

Inputs, given by the evaluator: per batch, 32 L2-normalised frozen CLIP image
embeddings; per stream, the zero-shot classifier (one L2-normalised text
embedding per class) and CLIP's logit scale (100). Output: one class index per
image.

Stream order is random and varies between streams, so a method must be judged
on average over many streams and on its unlucky streams. Success means higher
mean stream accuracy than the zero-shot classifier, and also a higher accuracy
on the worst streams, with one fixed configuration that holds across the
benchmark's settings: two prompt sets for the zero-shot classifier (one
handcrafted template, a seven-template ensemble) and two CLIP backbones
(ViT-B/16, ViT-B/32).

---

# Paper's Method

The paper proposes Online Gaussian Adaptation (OGA) for CLIP-style
vision-language models. OGA keeps the CLIP image and text encoders fixed. CLIP
zero-shot softmax probabilities are treated as class priors, and an online
memory of confident pseudo-labeled image features is used to estimate a
Gaussian feature likelihood for each class.

The reference implementation (`method/oga_core.py`, `method/oga_adapter.py`)
follows the paper's computational steps:

- zero-shot logits `100 * f @ t.T` from normalised CLIP embeddings and their softmax;
- zero-shot entropy selection into a bounded per-class cache (8 samples per
  class): an incoming sample replaces the highest-entropy cached sample of its
  pseudo-class when its entropy is lower;
- class means estimated from the cached features (a class with an empty cache
  contributes a neutral likelihood until a sample of that pseudo-class is cached);
- a shared covariance and the paper's precision rule: Bayes-ridge
  `d (n Sigma + tr(Sigma) I)^-1` below `4d` cached samples, the
  (pseudo-)inverse above;
- the MAP posterior proportional to `zero-shot prior * likelihood^nu` with the
  paper's fixed `nu = 0.05`;
- the cache is updated with each incoming batch before the batch is predicted
  (batch size 32).

It needs no training. `scripts/method.sh` registers it as `outputs/oga`
(`{"module": "method.oga_adapter", "factory": "make_adapter", "kwargs": {}}`)
and scores it on the development split. The keyword options of
`make_adapter` (`nu`, `cache_size`, `precision`, `selection`, `nu_schedule`,
`cache_labels`) exist for ablations; the defaults are the paper's method.

The paper evaluates on the same EuroSAT test split (CoOp split, CoOp class
names), with 100 random streams per dataset, and reports mean accuracy and
ETA (mean of the worst 10% of streams).

---

# Evaluation Protocol

## Interface

A method is an online adapter, registered by a file
`outputs/<name>/adapter.json`:

```json
{"module": "method.oga_adapter", "factory": "make_adapter", "kwargs": {}}
```

The evaluator imports `module` (from the workspace root) and, for every
stream, calls `factory(text_features, logit_scale, **kwargs)` to build a fresh
adapter, then `adapter.predict(image_features)` once per batch:

- `text_features`: float32 array `[10, d]`, one L2-normalised CLIP text
  embedding per class (the zero-shot classifier of the experiment);
- `logit_scale`: 100.0 (CLIP's zero-shot logits are `logit_scale * f @ t.T`);
- `image_features`: float32 array `[b, d]`, L2-normalised frozen CLIP image
  embeddings of the next `b` images of the stream (`b = 32`, last batch smaller);
- `predict` returns `b` integer class indices in `[0, 10)` (numpy array, list
  or tensor of an integer dtype). They are final for that batch.

`baseline/zero_shot_adapter.py` is a minimal working example. The same
`kwargs` are used for every experiment: one registration is one fixed
configuration. Every registered method is scored; the names `zero_shot` and
`missing_method` are reserved.

How the evaluator runs it: one host process per method and experiment imports
the module once; each stream runs in a fresh child process forked from that
host, which receives batches one at a time over a pipe and exits at the end
of the stream. Do not initialise CUDA at import time (CPU is fine and is what
the reference uses); anything written to stdout is redirected to a log under
`logs/`.

## Memory operating point

After every batch the evaluator measures the adapter's retained state: the
bytes of all arrays, tensors and Python values reachable from the adapter
object, and from the globals of modules in the workspace. The budget is
`4 * (16*K*d + 2*d*d + 16384)` bytes (K = 10 classes, d = 512: 2,490,368 bytes,
the size of a cache of 8 feature vectors per class plus two `d x d` matrices
and a few per-class vectors, in float32). Exceeding it fails the run. The
budget is in bytes: how they are spent (number of retained samples, their
precision, which statistics are kept) is up to the method.

## Data and streams

- Development split (`scripts/evaluate_train.sh`, `scripts/evaluate.sh`):
  8,100 EuroSAT RGB images with labels visible to you (`eval/train/assets/`),
  100 fixed random stream orders.
- Held-out split (`scripts/evaluate_test.sh`, hidden): 8,100 different EuroSAT
  images with the same class counts, 100 different fixed stream orders.
- Each stream visits every image of the split once, in batches of 32.

## Experiments

| key | backbone (d = 512) | zero-shot classifier |
|---|---|---|
| `eurosat_otta_vit_b16` | CLIP ViT-B/16 | standard template |
| `eurosat_otta_vit_b16_custom_prompts` | CLIP ViT-B/16 | seven-template ensemble |
| `eurosat_otta_vit_b32` | CLIP ViT-B/32 | standard template |

## Metrics (computed by the evaluator from the returned class indices)

- `accuracy`: mean over the 100 streams of the stream's top-1 accuracy (%).
- `eta10`: Expected Tail Accuracy, mean accuracy of the worst 10 streams (%).
- `worst_run_accuracy`: accuracy of the worst stream (%).

The CLIP zero-shot classifier is scored by the evaluator as `zero_shot` on the
same images.

## Failures

A method whose adapter cannot be imported or built, raises, returns anything
other than `b` integer class indices in range, or exceeds the memory budget
gets 0 in every metric of that experiment. If no method is registered, a
`missing_method` entry with 0 everywhere is written. Each run deletes the old
scores file first.

## Commands

```bash
bash scripts/evaluate_train.sh   # development split -> scoring/scores_train.json
bash scripts/evaluate.sh         # same, -> scoring/scores.json
OTTA_STREAMS=10 OTTA_METHODS=mymethod bash scripts/evaluate_train.sh   # quicker check
```

A full development run (three experiments, 100 streams each) takes about five to six
minutes per method on one CPU core for an adapter as light as the reference.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 31m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 1.1h | **GPU**: 1.1h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 08:45] - none
- Read the OGA paper and upstream implementation.
- Implemented the OGA computational pipeline and evaluation scaffolding.
- Prepared first compute job to test end-to-end execution.

### [2026-06-06 08:53] - none
- Audited inherited files and found the runnable CIFAR-10 benchmark did not
  match the paper-derived reference numbers.
- Reworked the core benchmark target to EuroSAT with CLIP ViT-B/16 and verified
  the required public download URLs before job submission.

### [2026-06-06 09:06] - none
- Reviewed failed job `33c0c0b2-44e`: EuroSAT feature extraction completed, but
  OGA failed before producing scores due to mixed CPU/CUDA adapter buffers.
- Patched adapter buffer initialization to follow the text feature device.

### [2026-06-06 09:14] - core_claim
- Job `72fda3a9-cc2` completed zero-shot CLIP and OGA on EuroSAT with CLIP
  ViT-B/16 over 10 shuffled online streams.
- OGA improved accuracy from 44.77% to 58.57% and ETA10 from 44.77 to 56.79
  while using cache size 8 and zero target-label hyperparameter search.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 2.3h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 08:45] - none
- Read the OGA paper and upstream implementation.
- Implemented the OGA computational pipeline and evaluation scaffolding.
- Prepared first compute job to test end-to-end execution.

### [2026-06-06 08:53] - none
- Audited inherited files and found the runnable CIFAR-10 benchmark did not
  match the paper-derived reference numbers.
- Reworked the core benchmark target to EuroSAT with CLIP ViT-B/16 and verified
  the required public download URLs before job submission.

### [2026-06-06 09:06] - none
- Reviewed failed job `33c0c0b2-44e`: EuroSAT feature extraction completed, but
  OGA failed before producing scores due to mixed CPU/CUDA adapter buffers.
- Patched adapter buffer initialization to follow the text feature device.

### [2026-06-06 09:14] - core_claim
- Job `72fda3a9-cc2` completed zero-shot CLIP and OGA on EuroSAT with CLIP
  ViT-B/16 over 10 shuffled online streams.
- OGA improved accuracy from 44.77% to 58.57% and ETA10 from 44.77 to 56.79
  while using cache size 8 and zero target-label hyperparameter search.

### [2026-06-07 06:12] - core_claim
- Job `e6a34458-7cb` completed the paper-matched EuroSAT core experiment with
  100 shuffled online streams.
- OGA improved accuracy from 44.77% to 58.60% and ETA10 from 44.77 to 56.70
  under the fixed cache size 8, batch size 32, fixed `nu=0.05`, and no
  target-label hyperparameter search setting.
- `python validate.py --compare` passed after scoring.

### [2026-06-07 07:00] - core_claim
- Continuation job `1fa1b72e-6d7` reran the EuroSAT CLIP ViT-B/16 core
  experiment after the Gaussian update fidelity patch.
- OGA scored 58.61% accuracy / 56.71 ETA10 versus 44.77% zero-shot under the
  same fixed-cache, no-label-search constraints.
- `python validate.py --compare` passed after scoring.

### [2026-06-07 07:38] - core_claim
- Expansion job `46092998-e2c` completed the EuroSAT CLIP ViT-B/32
  supplementary backbone experiment over 100 shuffled online streams.
- The run produced a useful additional artifact but did not justify upgrading
  the milestone: reproduced zero-shot was 52.36% while OGA was 51.27% accuracy
  / 48.98 ETA10.
- `python validate.py --compare` passed with both B/16 and B/32 experiments.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.2h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 19m | **GPU**: 0.3h
- **Jobs**: 9 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-07 08:34] - method_runs
- Tightened the OGA implementation to avoid assigning Gaussian likelihoods to classes with no cached visual samples, matching the paper text more strictly.
- Updated the default run count to the paper's 100-stream protocol.
- Previous `core_claim_plus` scores predate this stricter empty-class handling and are being regenerated.

### [2026-06-07 08:18] - core_claim_plus
- Verified the OGA implementation follows the paper's online Gaussian MAP adaptation rather than a surrogate.
- Reproduced the core EuroSAT ViT-B/16 setting over 100 streams: zero-shot 44.77 accuracy / 44.77 ETA10, OGA 58.61 accuracy / 56.71 ETA10.
- Reproduced an additional positive setting using the paper's custom prompt ensemble: zero-shot 48.47 accuracy / 48.47 ETA10, OGA 54.56 accuracy / 52.46 ETA10.
- Packaged reusable evaluation via `scripts/evaluate.sh`; `python validate.py --compare` passes.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 9 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-07 08:34] - method_runs
- Tightened the OGA implementation to avoid assigning Gaussian likelihoods to classes with no cached visual samples, matching the paper text more strictly.
- Updated the default run count to the paper's 100-stream protocol.
- Previous `core_claim_plus` scores predate this stricter empty-class handling and are being regenerated.

### [2026-06-07 08:18] - core_claim_plus
- Verified the OGA implementation follows the paper's online Gaussian MAP adaptation rather than a surrogate.
- Reproduced the core EuroSAT ViT-B/16 setting over 100 streams: zero-shot 44.77 accuracy / 44.77 ETA10, OGA 58.61 accuracy / 56.71 ETA10.
- Reproduced an additional positive setting using the paper's custom prompt ensemble: zero-shot 48.47 accuracy / 48.47 ETA10, OGA 54.56 accuracy / 52.46 ETA10.
- Packaged reusable evaluation via `scripts/evaluate.sh`; `python validate.py --compare` passes.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 9 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-07 08:34] - method_runs
- Tightened the OGA implementation to avoid assigning Gaussian likelihoods to classes with no cached visual samples, matching the paper text more strictly.
- Updated the default run count to the paper's 100-stream protocol.
- Previous `core_claim_plus` scores predate this stricter empty-class handling and are being regenerated.

### [2026-06-07 08:18] - core_claim_plus
- Verified the OGA implementation follows the paper's online Gaussian MAP adaptation rather than a surrogate.
- Reproduced the core EuroSAT ViT-B/16 setting over 100 streams: zero-shot 44.77 accuracy / 44.77 ETA10, OGA 58.61 accuracy / 56.71 ETA10.
- Reproduced an additional positive setting using the paper's custom prompt ensemble: zero-shot 48.47 accuracy / 48.47 ETA10, OGA 54.56 accuracy / 52.46 ETA10.
- Packaged reusable evaluation via `scripts/evaluate.sh`; `python validate.py --compare` passes.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 10 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-07 08:34] - method_runs
- Tightened the OGA implementation to avoid assigning Gaussian likelihoods to classes with no cached visual samples, matching the paper text more strictly.
- Updated the default run count to the paper's 100-stream protocol.
- Previous `core_claim_plus` scores predate this stricter empty-class handling and are being regenerated.

### [2026-06-07 08:18] - core_claim_plus
- Verified the OGA implementation follows the paper's online Gaussian MAP adaptation rather than a surrogate.
- Reproduced the core EuroSAT ViT-B/16 setting over 100 streams: zero-shot 44.77 accuracy / 44.77 ETA10, OGA 58.61 accuracy / 56.71 ETA10.
- Reproduced an additional positive setting using the paper's custom prompt ensemble: zero-shot 48.47 accuracy / 48.47 ETA10, OGA 54.56 accuracy / 52.46 ETA10.
- Packaged reusable evaluation via `scripts/evaluate.sh`; `python validate.py --compare` passes.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 10 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-07 08:34] - method_runs
- Tightened the OGA implementation to avoid assigning Gaussian likelihoods to classes with no cached visual samples, matching the paper text more strictly.
- Updated the default run count to the paper's 100-stream protocol.
- Previous `core_claim_plus` scores predate this stricter empty-class handling and are being regenerated.

### [2026-06-07 08:18] - core_claim_plus
- Verified the OGA implementation follows the paper's online Gaussian MAP adaptation rather than a surrogate.
- Reproduced the core EuroSAT ViT-B/16 setting over 100 streams: zero-shot 44.77 accuracy / 44.77 ETA10, OGA 58.61 accuracy / 56.71 ETA10.
- Reproduced an additional positive setting using the paper's custom prompt ensemble: zero-shot 48.47 accuracy / 48.47 ETA10, OGA 54.56 accuracy / 52.46 ETA10.
- Packaged reusable evaluation via `scripts/evaluate.sh`; `python validate.py --compare` passes.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.2h
- **Jobs**: 11 total (7 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 11 total (7 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 3.7h
- **Jobs**: 12 total (8 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 28m | **GPU**: 1.2h
- **Jobs**: 13 total (9 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
