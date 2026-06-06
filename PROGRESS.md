# Progress

## What Works

- Implemented OGA's cache update, Gaussian precision estimation, and MAP
  posterior in `method/oga_core.py`.
- Implemented a scaled CLIP ViT-B/32 + CIFAR-10 OTTA benchmark that writes a
  reusable method artifact to `outputs/cifar10_otta/results.json`.
- Implemented method-independent evaluation in `eval/evaluate_otta.py`.

## Results

- No compute-node result yet. The next submitted job runs zero-shot CLIP and
  OGA over 20 shuffled CIFAR-10 test streams and writes `scoring/scores.json`.

## Remaining

- Submit the smoke reproduction job and inspect the resulting scores.
- If OGA does not improve over zero-shot or the job fails, fix the pipeline and
  resubmit before claiming `core_claim`.

## Issues

- The full paper benchmark uses 11 larger datasets and CLIP ViT-B/16. To fit the
  first reproduction pass, this workspace uses CIFAR-10 and ViT-B/32.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

- Paper: CLIP ViT-B/16 on ImageNet, SUN397, Aircraft, EuroSAT, StanfordCars,
  Food101, Oxford Pets, Flower102, Caltech101, DTD, and UCF101 with 100
  streams. Substitution: CLIP ViT-B/32 on CIFAR-10 with 20 streams for the first
  job. Reason: accessible shared resources and a fast first compute-node
  validation. The OGA algorithmic steps, fixed `nu`, cache size, batch size, and
  ETA evaluation are preserved.
