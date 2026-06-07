# Progress

## What Works

- Implemented OGA's cache update, Gaussian precision estimation, and MAP
  posterior in `method/oga_core.py`.
- Audited the inherited workspace and found that the previous runnable
  benchmark used CIFAR-10 while the reference numbers described a different
  paper setting.
- Re-aligned the core benchmark to the paper's EuroSAT standard-prompt
  experiment with CLIP ViT-B/16.
- Implemented method-independent evaluation in `eval/evaluate_otta.py`.

## Results

- Job `33c0c0b2-44e` encoded EuroSAT with CLIP ViT-B/16 successfully and wrote
  `checkpoints/features/eurosat_clip_vit_b16.npz`.
- The same job failed before scoring because OGA adapter buffers were split
  across CPU and CUDA after moving cached features to the GPU. This is fixed in
  `method/oga_core.py`.
- Job `72fda3a9-cc2` completed the EuroSAT core experiment over 10 shuffled
  streams. Zero-shot CLIP scored 44.77% accuracy / 44.77 ETA10. OGA scored
  58.57% accuracy / 56.79 ETA10 with cache size 8 and zero hyperparameter
  search runs. This supports the paper's core claim that OGA improves zero-shot
  online test-time classification under the fixed-cache, no-label setting.
- Job `e6a34458-7cb` reran the same EuroSAT setting over the paper's 100
  shuffled streams. Zero-shot CLIP scored 44.77% accuracy / 44.77 ETA10. OGA
  scored 58.60% accuracy / 56.70 ETA10 with standard deviation 1.06 points.
  The reproduced OGA result is below the paper's 64.5% EuroSAT number but
  clearly supports the core claim: the paper's actual online Gaussian MAP
  adaptation improves the fixed zero-shot CLIP classifier without target-label
  hyperparameter search.

## Remaining

- Higher milestones would require reproducing more paper axes, such as the
  full 11-dataset table, custom prompt ensemble, few-shot atop CoOp/TaskRes, or
  ablations for cache size, precision estimator, and batch size.

## Issues

- The shared dataset/model directories were not writable during this turn, so
  EuroSAT and CLIP ViT-B/16 were downloaded into `data/downloads/`. The
  committed `scripts/download.sh` contains the verified public fetches needed
  to repopulate those files on a fresh clone.
- Job `33c0c0b2-44e` exposed a device-placement bug in the adapter state. The
  feature cache from that job is valid and will be reused by the next job.

## Deviations from Paper

- Only the EuroSAT standard-prompt slice of the paper's 11-dataset evaluation
  is reproduced. The dataset, CLIP backbone, prompt, cache size, batch size,
  fixed `nu`, 100-stream protocol, and OGA algorithmic steps match the paper's
  EuroSAT setting.
