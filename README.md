# Overview

This workspace reproduces the core claim of "Online Gaussian Test-Time
Adaptation of Vision-Language Models": a fixed zero-shot CLIP classifier can be
improved during unlabeled online inference by retaining confident stream
features and combining Gaussian feature likelihoods with CLIP priors.

The packaged benchmark runs OGA and a zero-shot CLIP baseline on EuroSAT with
CLIP ViT-B/16, then reports mean accuracy and ETA, the paper's worst-tail
robustness metric. The reference target is the paper's EuroSAT standard-prompt
result: OGA improves over zero-shot accuracy while using a small fixed cache and
no target-label hyperparameter search.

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
- class means estimated from cached features and initialized by text features;
- a shared covariance and the paper's ridge-to-Moore-Penrose precision rule;
- MAP posterior proportional to zero-shot prior times Gaussian likelihood with
  fixed `nu = 0.05`;
- shuffled online streams with batch size 32 and cache size 8 per class.

The packaged core experiment uses the paper's EuroSAT standard prompt,
`a centered satellite photo of {}.`, and CLIP ViT-B/16. The paper averages over
100 random streams; this workspace is configured to run fewer streams by
default for a first compute pass, while preserving the same online protocol and
algorithm.

---

# Evaluation Protocol

The evaluator reads a method artifact, by default
`outputs/eurosat_otta/results.json`, and writes `scoring/scores.json`. It does
not import or run code from `method/`.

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

The experiment key is `eurosat_otta_vit_b16`. Reference values are the paper's
reported EuroSAT standard-prompt CLIP ViT-B/16 numbers.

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


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
