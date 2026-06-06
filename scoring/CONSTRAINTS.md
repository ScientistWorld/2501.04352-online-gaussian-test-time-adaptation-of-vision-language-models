# Scientist Constraints

## Model

Use CLIP ViT-B/32 with the OpenAI pretrained weights loaded from
`data/downloads/clip/ViT-B-32.pt`. The benchmark is about online adaptation of a
fixed VLM embedding space, not changing the underlying model scale.

## Data

Use only the CIFAR-10 test split available at
`data/downloads/cifar-10-batches-py` for scoring. Do not add labeled target
examples, external training data, or alternative test images.

## Evaluation

Use the same class names, prompt template, batch size, random stream seed
generation, and scoring interface. Do not tune hyperparameters on CIFAR-10 test
labels or use the test labels before computing final metrics.

## Compliance Checklist

- [ ] CLIP backbone is OpenAI ViT-B/32 from `data/downloads/clip/ViT-B-32.pt`
- [ ] Scoring uses only the CIFAR-10 test split
- [ ] No labeled target validation set or label-based hyperparameter search is used
- [ ] Output artifact is evaluated by `scripts/evaluate.sh`
- [ ] `accuracy` and `eta10` are both reported
