# Evaluation Targets

## Primary: eurosat_otta_vit_b16

Tests whether an online adaptation method improves zero-shot image
classification on unlabeled EuroSAT streams using CLIP ViT-B/16.

- **Metric**: `accuracy` (higher is better)
- **How to run**: `bash scripts/evaluate.sh outputs/eurosat_otta/results.json`

## Constraint: eurosat_otta_vit_b16

Tests whether gains are achieved under the online benchmark constraints:
fixed hyperparameters, no labeled target validation search, bounded memory, and
robust performance across unlucky stream orders.

- **Metric**: `eta10` (higher is better)
- **Metric**: `cache_size_per_class` (lower is better for a fixed-accuracy comparison)
- **Metric**: `hyperparameter_search_runs` (lower is better)
- **How to run**: `bash scripts/evaluate.sh outputs/eurosat_otta/results.json`

## Secondary: eurosat_otta_vit_b16_custom_prompts

Tests whether the same EuroSAT online adaptation claim transfers from the
single handcrafted prompt to an alternate multi-template prompt setting.

- **Metric**: `accuracy` (higher is better)
- **Metric**: `eta10` (higher is better, reproduced only)
- **Metric**: `cache_size_per_class` (lower is better for a fixed-accuracy comparison)
- **Metric**: `hyperparameter_search_runs` (lower is better)
- **How to run**: `MERGE_SCORES=1 bash scripts/evaluate.sh outputs/eurosat_otta_vit_b16_custom_prompts/results.json`
