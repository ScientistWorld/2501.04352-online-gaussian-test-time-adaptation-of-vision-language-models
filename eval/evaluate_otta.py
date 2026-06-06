from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/cifar10_otta/results.json")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    with Path(args.input).open() as f:
        artifact = json.load(f)

    results = {}
    for method_name, metrics in artifact["methods"].items():
        results[method_name] = {
            "accuracy": 100.0 * float(metrics["accuracy"]),
            "eta10": 100.0 * float(metrics["eta10"]),
            "cache_size_per_class": float(artifact["cache_size"] if method_name == "oga" else 0),
            "hyperparameter_search_runs": 0.0,
        }
        if "std" in metrics:
            results[method_name]["std"] = 100.0 * float(metrics["std"])

    scores = {
        "experiments": {
            artifact["experiment"]: {
                "results": results,
            }
        }
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(scores, f, indent=2)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
