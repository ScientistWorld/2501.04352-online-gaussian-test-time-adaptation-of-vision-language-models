# Evaluation Targets

All numbers are computed by the evaluator from per-batch predictions on 100
fixed random streams of 8,100 EuroSAT images (`scripts/evaluate_train.sh` on
the development split; the hidden held-out split is scored by
`scripts/evaluate_test.sh`). One registration (`outputs/<name>/adapter.json`)
is one fixed configuration, used for every experiment.

## Primary: eurosat_otta_vit_b16 (weight 0.5)

Online adaptation of frozen CLIP ViT-B/16 with the standard EuroSAT prompt.

- **Metric**: `accuracy` (higher is better), coefficient 1.0

## Constraint / robustness: all experiments

The gain must not come from favourable stream orders: the paper's Expected
Tail Accuracy and the worst stream are scored alongside the mean.

- **Metric**: `eta10` (higher is better), coefficient 0.6
- **Metric**: `worst_run_accuracy` (higher is better), coefficient 0.25

Enforced constraints (a violation scores 0 in every metric of the experiment):
online processing (one batch at a time, predictions final, fresh state per
stream), retained state within the memory budget of an 8-samples-per-class
cache, valid class indices for every image, one configuration for all
experiments.

## Secondary: eurosat_otta_vit_b16_custom_prompts (weight 0.3)

Same as the primary experiment with the paper's custom prompt ensemble.

- **Metrics**: `accuracy` (1.0), `eta10` (0.6), `worst_run_accuracy` (0.25)

## Secondary: eurosat_otta_vit_b32 (weight 0.2)

Same as the primary experiment with frozen CLIP ViT-B/32 features (the paper's
supplementary backbone study, same fixed hyper-parameters).

- **Metrics**: `accuracy` (1.0), `eta10` (0.6), `worst_run_accuracy` (0.25)
