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
