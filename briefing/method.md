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
