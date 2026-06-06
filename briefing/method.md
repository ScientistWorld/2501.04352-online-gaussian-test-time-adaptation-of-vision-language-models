# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
# Method

The paper proposes Online Gaussian Adaptation (OGA) for CLIP-style
vision-language models. OGA keeps the CLIP image and text encoders fixed. For
each test image, CLIP zero-shot softmax probabilities are treated as class
priors. The method stores low-entropy zero-shot pseudo-labeled image features in
a bounded per-class cache, estimates class means and a shared covariance from
cached features, and uses the resulting Gaussian likelihoods in a MAP posterior.

This implementation follows the paper's computational steps:

- normalized CLIP image/text embeddings and cosine-similarity zero-shot logits;
- zero-shot entropy selection into a per-class cache;
- replacement of the highest-entropy cached sample when a more confident sample
  arrives for the same pseudo-class;
- class means estimated from cached features, initialized by text features;
- shared covariance with the paper's ridge-to-Moore-Penrose precision rule;
- posterior proportional to zero-shot prior times Gaussian likelihood raised by
  the fixed weight `nu = 0.05`;
- online shuffled streams with batch size 32 and cache size 8 per class.

The paper uses CLIP ViT-B/16 and 11 larger datasets. This workspace uses
CLIP ViT-B/32 and CIFAR-10 to fit the available resources while preserving the
algorithm and online evaluation procedure.
