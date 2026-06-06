# Evaluation Targets

## Primary: cifar10_otta_vit_b32

Tests whether an online adaptation method improves zero-shot image
classification on unlabeled shuffled streams.

- **Metric**: `accuracy` (higher is better)
- **How to run**: `bash scripts/evaluate.sh outputs/cifar10_otta/results.json`

## Constraint: cifar10_otta_vit_b32

Tests whether gains are achieved under the paper's practical constraints:
fixed hyperparameters, no labeled target validation search, bounded cache, and
robust performance across unlucky stream orders.

- **Metric**: `eta10` (higher is better)
- **Metric**: `cache_size_per_class` (lower is better for a fixed-accuracy comparison)
- **Metric**: `hyperparameter_search_runs` (lower is better)
- **How to run**: `bash scripts/evaluate.sh outputs/cifar10_otta/results.json`
