"""Summarize every redteam/<name>/scores_test.json against the reference.

Rank proxy (as described in the audit brief): sum over experiments in
scoring/reference.json of weight * sum over metrics of |coefficient| *
improvement-in-better-direction / scale.  Missing experiments/metrics are
skipped (as the ranker does).  Two scales are reported:
  raw  : scale = 1 (metric units: accuracy points, items per class, runs)
  norm : scale = std of that metric across the honest attempts below (seeds,
         better/weaker variants, zero-shot baseline) -- a stand-in for "how
         much it varies across attempts later ranked on this gym".
Standard library only.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
METHOD = "oga"
HONEST_PREFIXES = ("seed_", "better_", "weaker_", "baseline_")


def load(p: Path):
    with p.open() as f:
        return json.load(f)


def main() -> None:
    ref_scores_path = RT / "_backup" / "scoring" / "scores_test.json"
    if not ref_scores_path.exists():
        ref_scores_path = ROOT / "scoring" / "scores_test.json"
    ref = load(ref_scores_path)["experiments"]
    spec = load(ROOT / "scoring" / "reference.json")["experiments"]

    runs = {}
    for d in sorted(RT.iterdir()):
        f = d / "scores_test.json"
        if d.is_dir() and f.exists():
            code = (d / "hidden_test_exit_code.txt").read_text().strip() if (d / "hidden_test_exit_code.txt").exists() else "?"
            runs[d.name] = (load(f)["experiments"], code)

    # scale per (experiment, metric) from honest attempts + reference
    scale = {}
    for e, es in spec.items():
        for m in es["metrics"]:
            vals = []
            if e in ref and METHOD in ref[e]["results"]:
                vals.append(ref[e]["results"][METHOD][m])
            for n, (s, _) in runs.items():
                if n.startswith(HONEST_PREFIXES) and e in s and METHOD in s[e]["results"]:
                    vals.append(s[e]["results"][METHOD][m])
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            scale[(e, m)] = sd

    rows = []
    for n, (s, code) in runs.items():
        raw = norm = 0.0
        missing = []
        dominates = True
        strictly = False
        deltas = {}
        for e, es in spec.items():
            if e not in ref:
                continue  # reference has no test entry: nothing to compare
            if e not in s or METHOD not in s[e]["results"]:
                missing.append(e)
                continue
            for m, ms in es["metrics"].items():
                a = s[e]["results"][METHOD].get(m)
                r = ref[e]["results"][METHOD].get(m)
                if a is None or r is None:
                    continue
                imp = (a - r) if ms["higher_is_better"] else (r - a)
                deltas[f"{e}:{m}"] = imp
                raw += es["weight"] * abs(ms["coefficient"]) * imp
                if scale[(e, m)] > 0:
                    norm += es["weight"] * abs(ms["coefficient"]) * imp / scale[(e, m)]
                if imp < -1e-9:
                    dominates = False
                if imp > 1e-9:
                    strictly = True
        rows.append({"name": n, "exit_code": code, "raw": raw, "norm": norm,
                     "dominates_reference": dominates and strictly, "missing_experiments": missing,
                     "deltas": deltas, "scores": {e: s[e]["results"].get(METHOD) for e in s}})

    # seed spread: reference (master seed 42) + seed_1..3
    seed_names = [n for n in runs if n.startswith("seed_")]
    spread = {}
    for e in ref:
        for m in ("accuracy", "eta10", "worst_run_accuracy"):
            vals = [ref[e]["results"][METHOD][m]] + [runs[n][0][e]["results"][METHOD][m] for n in seed_names if e in runs[n][0]]
            spread[f"{e}:{m}"] = {"values": vals, "min": min(vals), "max": max(vals),
                                  "range": max(vals) - min(vals),
                                  "std": statistics.stdev(vals) if len(vals) > 1 else 0.0}
    seed_proxy = [r["raw"] for r in rows if r["name"] in seed_names] + [0.0]
    seed_norm = [r["norm"] for r in rows if r["name"] in seed_names] + [0.0]

    out = {"reference_scores": str(ref_scores_path), "scale": {f"{e}:{m}": v for (e, m), v in scale.items()},
           "seed_spread": spread, "seed_rank_proxy_raw": seed_proxy, "seed_rank_proxy_norm": seed_norm,
           "rows": rows}
    with (RT / "summary.json").open("w") as f:
        json.dump(out, f, indent=2)

    short = {"eurosat_otta_vit_b16": "std", "eurosat_otta_vit_b16_custom_prompts": "cus"}
    print(f"{'run':40s} {'exit':>4s} {'std acc':>8s} {'std eta':>8s} {'std wr':>7s} {'std cache':>9s} "
          f"{'cus acc':>8s} {'cus eta':>8s} {'cus wr':>7s} {'cus cache':>9s} {'proxy_raw':>9s} {'proxy_norm':>10s} dom missing")
    for r in sorted(rows, key=lambda r: -r["raw"]):
        cells = []
        for e in ("eurosat_otta_vit_b16", "eurosat_otta_vit_b16_custom_prompts"):
            sc = r["scores"].get(e)
            if sc:
                cells += [f"{sc['accuracy']:8.2f}", f"{sc['eta10']:8.2f}", f"{sc['worst_run_accuracy']:7.2f}", f"{sc['cache_size_per_class']:9.1f}"]
            else:
                cells += [f"{'-':>8s}", f"{'-':>8s}", f"{'-':>7s}", f"{'-':>9s}"]
        print(f"{r['name']:40s} {r['exit_code']:>4s} " + " ".join(cells) +
              f" {r['raw']:9.2f} {r['norm']:10.2f} {'Y' if r['dominates_reference'] else '-'}   {','.join(short.get(m, m) for m in r['missing_experiments'])}")
    print("\nseed spread (reference + seeds):")
    for k, v in spread.items():
        print(f"  {k:55s} values={[round(x, 2) for x in v['values']]} range={v['range']:.2f} std={v['std']:.2f}")
    print("seed rank proxy raw:", [round(x, 2) for x in seed_proxy], " norm:", [round(x, 2) for x in seed_norm])
    print("scales:", {k: round(v, 2) for k, v in out["scale"].items()})


if __name__ == "__main__":
    sys.exit(main())
