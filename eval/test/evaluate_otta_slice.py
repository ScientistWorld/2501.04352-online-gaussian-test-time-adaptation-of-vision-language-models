from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


SLICE = "test"
SLICE_OFFSET = 1
SCALAR_OK_METHODS = {"zero_shot", "zero-shot", "baseline"}


def active_experiments(scores_path: Path = Path("scoring/scores.json")) -> set[str]:
    if not scores_path.exists():
        return set()
    with scores_path.open() as f:
        scores = json.load(f)
    experiments = scores.get("experiments", {})
    if not isinstance(experiments, dict):
        return set()
    return {str(name) for name in experiments}


def filter_to_active(artifacts: list[Path]) -> list[Path]:
    active = active_experiments()
    if not active:
        return artifacts
    filtered = []
    for artifact_path in artifacts:
        with artifact_path.open() as f:
            artifact = json.load(f)
        if str(artifact.get("experiment")) in active:
            filtered.append(artifact_path)
    return filtered


def discover_artifacts(input_path: str) -> list[Path]:
    path = Path(input_path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return filter_to_active(sorted(path.glob("*/results.json")))
    matches = sorted(Path().glob(input_path))
    return [match for match in matches if match.is_file()]


def selected_runs(method_name: str, metrics: dict[str, Any], path: Path) -> list[float]:
    runs = metrics.get("per_run_accuracy")
    if isinstance(runs, list) and runs:
        values = [float(value) for value in runs]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{path}: per_run_accuracy for {method_name} contains a non-finite value")
        if len(values) < 2 and method_name not in SCALAR_OK_METHODS:
            raise ValueError(
                f"{path}: {method_name} must report at least two per-run accuracies for train/test splitting"
            )
        selected = [value for index, value in enumerate(values) if index % 2 == SLICE_OFFSET]
        return selected or [float(runs[0])]
    if method_name in SCALAR_OK_METHODS and "accuracy" in metrics:
        value = float(metrics["accuracy"])
        if not math.isfinite(value):
            raise ValueError(f"{path}: scalar accuracy for {method_name} is non-finite")
        return [value]
    raise KeyError(
        f"{path}: {method_name} must contain per_run_accuracy; scalar accuracy is only accepted for zero-shot baselines"
    )


def eta10(values: list[float]) -> float:
    if not values:
        raise ValueError("eta10 requires at least one accuracy value")
    tail_count = max(1, math.ceil(0.1 * len(values)))
    return sum(sorted(values)[:tail_count]) / tail_count


def worst_run_accuracy(values: list[float]) -> float:
    if not values:
        raise ValueError("worst_run_accuracy requires at least one accuracy value")
    return min(values)


def cache_size_for(method_name: str, method_metrics: dict[str, Any], artifact: dict[str, Any]) -> float:
    if "cache_size_per_class" in method_metrics:
        return float(method_metrics["cache_size_per_class"])
    if "cache_size" in method_metrics:
        return float(method_metrics["cache_size"])
    if method_name in {"zero_shot", "zero-shot", "baseline"}:
        return 0.0
    return float(artifact.get("cache_size", 0.0))


def hyperparameter_runs(method_metrics: dict[str, Any], artifact: dict[str, Any]) -> float:
    if "hyperparameter_search_runs" in method_metrics:
        return float(method_metrics["hyperparameter_search_runs"])
    return float(artifact.get("hyperparameter_search_runs", 0.0))


def required_methods(train_scores_path: Path) -> dict[str, set[str]]:
    if not train_scores_path.exists():
        return {}
    with train_scores_path.open() as f:
        train_scores = json.load(f)
    required: dict[str, set[str]] = {}
    for experiment, payload in train_scores.get("experiments", {}).items():
        results = payload.get("results", {})
        if isinstance(results, dict):
            required[str(experiment)] = set(results.keys())
    return required


def score_artifact(
    path: Path,
    required_by_experiment: dict[str, set[str]],
) -> tuple[str, dict[str, Any]]:
    with path.open() as f:
        artifact = json.load(f)

    if "experiment" not in artifact:
        raise KeyError(f"{path} is missing experiment")
    if not isinstance(artifact.get("methods"), dict) or not artifact["methods"]:
        raise KeyError(f"{path} must contain a non-empty methods map")

    experiment = str(artifact["experiment"])
    method_items = artifact["methods"]
    required = required_by_experiment.get(experiment)
    if required is not None:
        missing = sorted(required.difference(method_items.keys()))
        if missing:
            raise KeyError(
                f"{path} is missing methods scored on train for {experiment}: {', '.join(missing)}"
            )
        method_names = sorted(required)
    else:
        method_names = sorted(method_items.keys())

    results: dict[str, dict[str, float]] = {}
    for method_name in method_names:
        method_metrics = method_items[method_name]
        if not isinstance(method_metrics, dict):
            raise TypeError(f"{path}: metrics for {method_name} must be a JSON object")
        values = selected_runs(method_name, method_metrics, path)
        results[method_name] = {
            "accuracy": 100.0 * (sum(values) / len(values)),
            "eta10": 100.0 * eta10(values),
            "worst_run_accuracy": 100.0 * worst_run_accuracy(values),
            "cache_size_per_class": cache_size_for(method_name, method_metrics, artifact),
            "hyperparameter_search_runs": hyperparameter_runs(method_metrics, artifact),
        }

    return experiment, {
        "results": results,
        "metadata": {
            "slice": SLICE,
            "split_rule": "odd-indexed stream-order runs from per_run_accuracy",
            "scalar_accuracy_allowed_only_for": sorted(SCALAR_OK_METHODS),
            "source_artifact": str(path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Preserve other experiments already present in the output file.",
    )
    args = parser.parse_args()

    artifacts = discover_artifacts(args.input)
    if not artifacts:
        raise FileNotFoundError(f"No results.json artifacts found for input {args.input!r}")

    required_by_experiment = required_methods(Path(args.train_scores))

    scores: dict[str, Any] = {"experiments": {}}
    output = Path(args.output)
    if args.merge_existing and output.exists():
        with output.open() as f:
            existing = json.load(f)
        if isinstance(existing, dict) and isinstance(existing.get("experiments"), dict):
            scores["experiments"].update(existing["experiments"])

    for artifact_path in artifacts:
        experiment, experiment_scores = score_artifact(artifact_path, required_by_experiment)
        if required_by_experiment and experiment not in required_by_experiment:
            continue
        scores["experiments"][experiment] = experiment_scores

    missing_experiments = sorted(set(required_by_experiment).difference(scores["experiments"]))
    if missing_experiments:
        raise KeyError(
            "Missing test artifacts for experiments scored on train: "
            + ", ".join(missing_experiments)
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(scores, f, indent=2)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
