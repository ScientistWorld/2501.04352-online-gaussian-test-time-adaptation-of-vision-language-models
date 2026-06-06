# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation Protocol

The evaluator reads method artifacts from `outputs/cifar10_otta/results.json`.
It does not import or run code from `method/`.

Metrics:

- `accuracy`: mean top-1 classification accuracy across random online streams.
- `eta10`: Expected Tail Accuracy, computed as the mean accuracy of the worst
  10 percent of stream runs.
- `cache_size_per_class`: retained as a resource constraint for cache-based
  online adaptation methods.
- `hyperparameter_search_runs`: must remain zero for the fixed-hyperparameter
  OTTA setting.

The standard command is:

```bash
bash scripts/evaluate.sh outputs/cifar10_otta/results.json
```

This writes `scoring/scores.json` with the same experiment key used in
`scoring/reference.json`.
