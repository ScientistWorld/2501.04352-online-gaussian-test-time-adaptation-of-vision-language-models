# Scientist Constraints

## Model

Use OpenAI CLIP ViT-B/16 weights loaded from
`data/downloads/clip/ViT-B-16.pt`. The benchmark is about online adaptation of
a fixed vision-language embedding space, not changing the underlying model
scale.

## Data

Use only the EuroSAT RGB images extracted under `data/downloads/eurosat/2750`
for scoring. Do not add labeled target examples, external training data, or
alternative test images.

## Evaluation

Use the same class names, prompt template, batch size, random stream seed
generation, and scoring interface. Do not tune hyperparameters on EuroSAT
labels or use labels before computing final metrics.

## Compliance Checklist

- [ ] CLIP backbone is OpenAI ViT-B/16 from `data/downloads/clip/ViT-B-16.pt`
- [ ] Scoring uses only the EuroSAT RGB dataset
- [ ] No labeled target validation set or label-based hyperparameter search is used
- [ ] Output artifact is evaluated by `scripts/evaluate.sh`
- [ ] `accuracy` and `eta10` are both reported
