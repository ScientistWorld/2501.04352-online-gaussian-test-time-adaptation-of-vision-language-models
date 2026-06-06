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

- No compute-node result yet after the EuroSAT correction. The next submitted
  job runs zero-shot CLIP and OGA over 10 shuffled EuroSAT streams and writes
  `scoring/scores.json`.

## Remaining

- Submit the EuroSAT smoke reproduction job and inspect the resulting scores.
- If OGA does not improve over zero-shot or the job fails, fix the pipeline and
  resubmit before claiming `core_claim`.
- Increase the stream count toward the paper's 100-run protocol if the smoke
  job succeeds and budget remains.

## Issues

- The shared dataset/model directories were not writable during this turn, so
  EuroSAT and CLIP ViT-B/16 were downloaded into `data/downloads/`. The
  committed `scripts/download.sh` contains the verified public fetches needed
  to repopulate those files on a fresh clone.

## Deviations from Paper

- Paper: EuroSAT results are averaged over 100 shuffled streams. Current job:
  10 streams for the first compute-node validation. Reason: smoke-test the
  corrected environment before spending more GPU time. The dataset, CLIP
  backbone, prompt, cache size, batch size, fixed `nu`, and OGA algorithmic
  steps match the paper's EuroSAT setting.
