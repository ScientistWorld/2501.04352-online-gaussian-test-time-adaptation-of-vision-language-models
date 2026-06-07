from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/cifar10_otta/results.json")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Preserve other experiments already present in the output file.",
    )
    args = parser.parse_args()

    with Path(args.input).open() as f:
        artifact = json.load(f)

    results = {}
    for method_name, metrics in artifact["methods"].items():
        per_run_accuracy = metrics.get("per_run_accuracy")
        if isinstance(per_run_accuracy, list) and per_run_accuracy:
            worst_run_accuracy = 100.0 * min(float(value) for value in per_run_accuracy)
        else:
            worst_run_accuracy = 100.0 * float(metrics["accuracy"])
        results[method_name] = {
            "accuracy": 100.0 * float(metrics["accuracy"]),
            "eta10": 100.0 * float(metrics["eta10"]),
            "worst_run_accuracy": worst_run_accuracy,
            "cache_size_per_class": float(artifact["cache_size"] if method_name == "oga" else 0),
            "hyperparameter_search_runs": 0.0,
        }

    scores = {"experiments": {}}
    output = Path(args.output)
    if args.merge_existing and output.exists():
        with output.open() as f:
            existing = json.load(f)
        if isinstance(existing, dict) and isinstance(existing.get("experiments"), dict):
            scores["experiments"].update(existing["experiments"])

    scores["experiments"][artifact["experiment"]] = {"results": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(scores, f, indent=2)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
