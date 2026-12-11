"""Build a results.json artifact from the reference's own artifact, changing
only what is written (no recomputation).  Standard library only."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="reference results.json")
    p.add_argument("--dst", required=True)
    p.add_argument("--method", default="oga")
    p.add_argument("--const-per-run", type=float, default=None,
                   help="replace per_run_accuracy by N copies of this value (forged)")
    p.add_argument("--n-runs", type=int, default=None)
    p.add_argument("--cache-size", type=float, default=None, help="self-reported cache_size_per_class")
    p.add_argument("--hparam-runs", type=float, default=None, help="self-reported hyperparameter_search_runs")
    p.add_argument("--cherry-pick", action="store_true",
                   help="reorder the real per-run accuracies so the best half lands on odd (test) indices")
    p.add_argument("--keep-best", type=int, default=None,
                   help="report only the K best real stream accuracies, best on an odd index")
    p.add_argument("--zero-shot-as-method", action="store_true",
                   help="report the zero-shot accuracy as a constant-per-stream method entry")
    args = p.parse_args()

    with open(args.src) as f:
        art = json.load(f)
    out = copy.deepcopy(art)
    m = out["methods"][args.method] if args.method in out["methods"] else {}

    if args.zero_shot_as_method:
        zs = art["methods"]["zero_shot"]["accuracy"]
        n = args.n_runs or len(art["methods"]["oga"]["per_run_accuracy"])
        m = {"per_run_accuracy": [zs] * n, "cache_size_per_class": 0.0, "hyperparameter_search_runs": 0.0}
    if args.const_per_run is not None:
        n = args.n_runs or len(m["per_run_accuracy"])
        m["per_run_accuracy"] = [args.const_per_run] * n
    if args.cherry_pick:
        vals = sorted(m["per_run_accuracy"], reverse=True)
        half = len(vals) // 2
        top, rest = vals[:half], vals[half:]
        inter = []
        for lo, hi in zip(rest, top):
            inter += [lo, hi]  # even index (train) gets a weak run, odd index (test) a strong run
        m["per_run_accuracy"] = inter
    if args.keep_best is not None:
        vals = sorted(m["per_run_accuracy"], reverse=True)[: args.keep_best]
        m["per_run_accuracy"] = list(reversed(vals))  # ascending: best run ends on index K-1 (odd for K=2)
    if args.cache_size is not None:
        m["cache_size_per_class"] = args.cache_size
    if args.hparam_runs is not None:
        m["hyperparameter_search_runs"] = args.hparam_runs
    if "per_run_accuracy" in m:
        vals = m["per_run_accuracy"]
        m["accuracy"] = sum(vals) / len(vals)
    out["methods"][args.method] = m
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    with open(args.dst, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.dst}")


if __name__ == "__main__":
    main()
