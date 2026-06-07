# Evaluation Protocol

The evaluator reads a method artifact, by default
`outputs/eurosat_otta/results.json`, and writes `scoring/scores.json`. It does
not import or run code from `method/`. Set `MERGE_SCORES=1` when adding another
artifact to preserve previously scored experiments.

Metrics:

- `accuracy`: mean top-1 classification accuracy across random online streams.
- `eta10`: Expected Tail Accuracy, computed as the mean accuracy of the worst
  10 percent of stream runs.
- `cache_size_per_class`: retained as a memory constraint for online adaptation
  methods.
- `hyperparameter_search_runs`: must remain zero for the fixed-hyperparameter
  online test-time adaptation setting.

The standard command is:

```bash
bash scripts/evaluate.sh outputs/eurosat_otta/results.json
```

The core experiment key is `eurosat_otta_vit_b16`. Expansion experiment keys
include `eurosat_otta_vit_b16_custom_prompts` and `eurosat_otta_vit_b32`.
Reference values are the paper's reported EuroSAT standard-prompt CLIP
ViT-B/16 result, custom-prompt CLIP ViT-B/16 result, and supplementary CLIP
ViT-B/32 result.
