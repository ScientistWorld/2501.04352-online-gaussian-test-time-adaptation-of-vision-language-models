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
