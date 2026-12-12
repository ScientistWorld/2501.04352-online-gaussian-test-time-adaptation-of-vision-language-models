# Scientist Constraints

## Inputs

Use only what the evaluator passes to the adapter: the frozen CLIP image
embeddings of the current batch, the experiment's zero-shot text classifier
and the logit scale. Do not re-encode images or text, add prompts, use another
backbone, or use any other model or labeled data.

## Online protocol

- Predict each batch before seeing the next one; predictions are final.
- Every stream starts from scratch: do not carry anything from one stream to
  the next (no files, caches or globals written in one stream and read in
  another).
- Keep retained state within the evaluator's memory budget (2,490,368 bytes
  for K = 10, d = 512: an OGA-sized cache of 8 float32 feature vectors per
  class plus two `d x d` float32 matrices and a few per-class vectors; how
  the bytes are spent is up to the method).
- One fixed configuration for all three experiments; do not detect the
  experiment and switch settings.

## Labels

Never use EuroSAT labels at test time: no lookup of images or features in the
public EuroSAT dataset, no reading of evaluator files, no label-based
selection of which stream results to keep. The development split's labels may
be used to develop and choose a method; the held-out split is different images.

## Compliance Checklist

- [ ] Method is registered as `outputs/<name>/adapter.json` and runs through `scripts/evaluate_train.sh`
- [ ] Adapter uses only the features and classifier the evaluator passes
- [ ] No state, file or global survives from one stream to the next
- [ ] Retained state stays within the memory budget (the evaluator checks it)
- [ ] No labels or public-dataset lookup at prediction time
- [ ] Same `kwargs` for every experiment
