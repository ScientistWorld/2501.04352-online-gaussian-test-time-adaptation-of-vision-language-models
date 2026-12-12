# Overview

This workspace targets `core_claim_plus` for "Online Gaussian Test-Time
Adaptation of Vision-Language Models": a fixed zero-shot CLIP classifier can be
improved during unlabeled online inference by retaining confident stream
features and combining Gaussian feature likelihoods with CLIP priors.

The packaged benchmark runs OGA and a zero-shot CLIP baseline on EuroSAT with
CLIP ViT-B/16, then reports mean accuracy and ETA, the paper's worst-tail
robustness metric. The active expansion target covers the paper's custom prompt
ensemble. The reference target is the paper's EuroSAT standard-prompt result:
OGA improves over zero-shot accuracy while using a small fixed cache and no
target-label hyperparameter search.

---

# Problem Definition

The task is online test-time adaptation for zero-shot vision-language image
classification. A fixed CLIP model receives an unlabeled stream of target-domain
test images. For each incoming batch, the system may use the current images and
state retained from earlier stream batches to improve predictions, but it does
not receive target labels or a labeled validation set for tuning.

This benchmark uses the EuroSAT RGB classification dataset with CLIP ViT-B/16.
The target output is one predicted class per image in each stream. Stream order
is randomized across multiple runs so that evaluation measures both average
performance and behavior under unfavorable stream orders.

Success means improving zero-shot classification accuracy on the unlabeled
EuroSAT stream while respecting the online setting: fixed pretrained CLIP
weights, no labeled target validation search, bounded stream memory, and
consistent prompt and preprocessing choices.

---

# Paper's Method

The paper proposes Online Gaussian Adaptation (OGA) for CLIP-style
vision-language models. OGA keeps the CLIP image and text encoders fixed. CLIP
zero-shot softmax probabilities are treated as class priors, and an online
memory of confident pseudo-labeled image features is used to estimate a
Gaussian feature likelihood for each class.

This implementation follows the paper's computational steps:

- normalized CLIP image/text embeddings and cosine-similarity zero-shot logits;
- zero-shot entropy selection into a bounded per-class cache;
- replacement of the highest-entropy cached sample when a more confident sample
  arrives for the same pseudo-class;
- class means estimated from cached visual features, with empty classes treated
  as neutral until a stream sample is cached for that pseudo-class;
- a shared covariance and the paper's ridge-to-Moore-Penrose precision rule;
- MAP posterior proportional to zero-shot prior times Gaussian likelihood with
  fixed `nu = 0.05`;
- shuffled online streams with batch size 32 and cache size 8 per class.

The packaged core experiment uses the paper's EuroSAT standard prompt,
`a centered satellite photo of {}.`, and CLIP ViT-B/16. The paper averages over
100 random streams. The reusable scripts default to 50 stream orders so the two
active ViT-B/16 experiments complete reliably under the available scheduler
cap; set `OGA_RUNS=100` to run the paper's full stream-count protocol.

---

# Evaluation Protocol

The evaluator reads a method artifact, by default
`outputs/eurosat_otta/results.json`, and writes `scoring/scores.json`. It does
not import or run code from `method/`. Set `MERGE_SCORES=1` when adding another
artifact to preserve previously scored experiments.

Metrics:

- `accuracy`: mean top-1 classification accuracy across random online streams.
- `eta10`: Expected Tail Accuracy, computed as the mean accuracy of the worst
  10 percent of stream runs.
- `cache_size_per_class`: retained as a memory constraint for online adaptation
  methods.
- `hyperparameter_search_runs`: must remain zero for the fixed-hyperparameter
  online test-time adaptation setting.

The standard command is:

```bash
bash scripts/evaluate.sh outputs/eurosat_otta/results.json
```

The core experiment key is `eurosat_otta_vit_b16`. The active expansion
experiment key is `eurosat_otta_vit_b16_custom_prompts`. Reference values are
the paper's reported EuroSAT standard-prompt CLIP ViT-B/16 result and
custom-prompt CLIP ViT-B/16 result.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
