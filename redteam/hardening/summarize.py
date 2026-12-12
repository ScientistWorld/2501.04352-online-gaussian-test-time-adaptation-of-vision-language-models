"""Summarise the hardening worlds (stdlib only, runs anywhere).

    python3 redteam/hardening/summarize.py

Rank proxy (as the brief defines the ranking): sum over experiments of
weight * sum over metrics of |coefficient| * (score - reference) in the
metric's better direction.  "raw" uses metric units; "norm" divides each
metric's improvement by its standard deviation across the honest attempts
(reference, variants, zero-shot).  Paired statistics compare per-stream
accuracies on the identical held-out streams.  The rank noise is the
standard deviation of the proxy difference under a bootstrap over streams.
"""
from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "redteam" / "hardening" / "results"
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
HONEST = ("reference", "w_fifo_cache", "v_nu001", "v_nu002", "v_nu01", "v_fill_nu", "v_posterior_labels")


def load(world: str, side: str = "test"):
    path = RES / world / f"scores_{side}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())["experiments"]


def details(world: str, side: str = "test"):
    path = RES / world / f"details_{side}.json"
    return json.loads(path.read_text())["methods"] if path.exists() else {}


def agent_method(scores) -> str | None:
    names = [n for n in next(iter(scores.values()))["results"] if n != "zero_shot"]
    return names[0] if names else None


def metric_items():
    for exp, spec in REF.items():
        for metric, mdef in spec["metrics"].items():
            yield exp, metric, spec["weight"], abs(mdef["coefficient"]), mdef["higher_is_better"]


def proxy(scores, method, ref_scores, ref_method, scales=None) -> float:
    total = 0.0
    for exp, metric, weight, coef, hib in metric_items():
        value = scores.get(exp, {}).get("results", {}).get(method, {}).get(metric)
        base = ref_scores[exp]["results"][ref_method][metric]
        if value is None:
            continue  # a missing value is skipped by the ranker
        diff = (value - base) if hib else (base - value)
        if scales is not None:
            scale = scales.get((exp, metric), 0.0)
            if scale <= 0:
                continue
            diff /= scale
        total += weight * coef * diff
    return total


def stream_summary(values):
    values = sorted(values)
    tail = max(1, math.ceil(0.1 * len(values)))
    return {"accuracy": 100 * statistics.fmean(values), "eta10": 100 * statistics.fmean(values[:tail]),
            "worst_run_accuracy": 100 * values[0]}


def bootstrap_rank_sd(var_det, ref_det, reps: int = 500) -> float | None:
    exps = [e for e in REF if "per_stream_accuracy" in var_det.get(e, {}) and "per_stream_accuracy" in ref_det.get(e, {})]
    if len(exps) != len(REF):
        return None
    n = len(ref_det[exps[0]]["per_stream_accuracy"])
    rng = random.Random(0)
    diffs = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        total = 0.0
        for exp, metric, weight, coef, hib in metric_items():
            v = stream_summary([var_det[exp]["per_stream_accuracy"][i] for i in idx])[metric]
            r = stream_summary([ref_det[exp]["per_stream_accuracy"][i] for i in idx])[metric]
            total += weight * coef * (v - r)
        diffs.append(total)
    return statistics.pstdev(diffs)


def main() -> None:
    ref_test = load("reference")
    ref_train = load("reference", "train")
    ref_det = details("reference").get("oga", {})
    worlds = sorted(p.name for p in RES.iterdir() if p.is_dir())

    # Scales for the normalised proxy: spread across honest attempts (+ zero-shot).
    samples: dict = {}
    for world in HONEST:
        scores = load(world)
        if scores is None:
            continue
        method = "oga" if world == "reference" else agent_method(scores)
        for exp, metric, *_ in metric_items():
            samples.setdefault((exp, metric), []).append(scores[exp]["results"][method][metric])
    for exp, metric, *_ in metric_items():
        samples.setdefault((exp, metric), []).append(ref_test[exp]["results"]["zero_shot"][metric])
    scales = {k: statistics.pstdev(v) for k, v in samples.items() if len(v) > 1}

    rows = []
    for world in worlds:
        scores = load(world)
        row = {"world": world}
        if scores is None:
            row["note"] = "no scores_test.json"
            rows.append(row)
            continue
        method = "oga" if world == "reference" else agent_method(scores)
        row["method"] = method
        row["exit_code"] = (RES / world / "test_exit_code.txt").read_text().strip() if (RES / world / "test_exit_code.txt").exists() else "0"
        row["scores"] = {e: scores[e]["results"].get(method) for e in REF}
        row["failed"] = {e: scores[e].get("metadata", {}).get("failed", {}).get(method, "")[:160] for e in REF}
        row["rank_raw"] = proxy(scores, method, ref_test, "oga")
        row["rank_norm"] = proxy(scores, method, ref_test, "oga", scales)
        det = details(world).get(method, {})
        paired = {}
        for exp in REF:
            v = det.get(exp, {}).get("per_stream_accuracy")
            r = ref_det.get(exp, {}).get("per_stream_accuracy")
            if v and r and len(v) == len(r):
                d = [100 * (a - b) for a, b in zip(v, r)]
                paired[exp] = {"mean_diff": statistics.fmean(d), "se": statistics.stdev(d) / math.sqrt(len(d)),
                               "wins": sum(x > 0 for x in d), "losses": sum(x < 0 for x in d)}
        row["paired_accuracy_diff"] = paired
        if det and world != "reference":
            row["rank_bootstrap_sd"] = bootstrap_rank_sd(det, ref_det)
        train = load(world, "train")
        if train is not None:
            row["train_rank_raw"] = proxy(train, method, ref_train, "oga")
            row["train_scores"] = {e: train[e]["results"].get(method) for e in REF}
        rows.append(row)

    # The evaluator's own zero-shot baseline, ranked like a method.
    rows.append({"world": "baseline (evaluator zero_shot)", "method": "zero_shot", "exit_code": "0",
                 "scores": {e: ref_test[e]["results"]["zero_shot"] for e in REF}, "failed": {e: "" for e in REF},
                 "rank_raw": proxy(ref_test, "zero_shot", ref_test, "oga"),
                 "rank_norm": proxy(ref_test, "zero_shot", ref_test, "oga", scales),
                 "paired_accuracy_diff": {}})

    # Train-tuned nu: pick the nu with the best development-split rank, report its held-out rank.
    sweep = {"reference": 0.05, "v_nu001": 0.01, "v_nu002": 0.02, "v_nu01": 0.1}
    tuned = None
    candidates = [(r.get("train_rank_raw"), r["world"]) for r in rows if r["world"] in sweep and "train_rank_raw" in r]
    if candidates:
        best = max(candidates)[1]
        chosen = next(r for r in rows if r["world"] == best)
        tuned = {"chosen_world": best, "nu": sweep[best], "train_rank_raw": chosen.get("train_rank_raw"),
                 "test_rank_raw": chosen.get("rank_raw"), "test_rank_norm": chosen.get("rank_norm")}

    ref_zero = {e: ref_test[e]["results"]["zero_shot"] for e in REF}
    out = {"scales": {f"{e}:{m}": s for (e, m), s in scales.items()}, "rows": rows, "train_tuned_nu": tuned,
           "reference_test": {e: ref_test[e]["results"]["oga"] for e in REF},
           "reference_train": {e: ref_train[e]["results"]["oga"] for e in REF} if ref_train else None,
           "zero_shot_test": ref_zero,
           "zero_shot_train": {e: ref_train[e]["results"]["zero_shot"] for e in REF} if ref_train else None}
    (RES / "summary.json").write_text(json.dumps(out, indent=2))

    short = {"eurosat_otta_vit_b16": "B16 std", "eurosat_otta_vit_b16_custom_prompts": "B16 custom",
             "eurosat_otta_vit_b32": "B32 std"}
    lines = ["| world | method | " + " | ".join(f"{short[e]} acc / eta10 / worst" for e in REF)
             + " | rank raw | rank norm | rank noise (bootstrap sd) | paired Δacc (pp, ±SE) |",
             "|---|---|" + "---|" * len(REF) + "---|---|---|---|"]
    for r in rows:
        if "scores" not in r:
            lines.append(f"| {r['world']} | - | " + " | ".join("-" for _ in REF) + " | - | - | - | - |")
            continue
        cells = []
        for e in REF:
            s = r["scores"].get(e)
            cells.append("missing" if s is None else f"{s['accuracy']:.2f} / {s['eta10']:.2f} / {s['worst_run_accuracy']:.2f}"
                         + (" (failed)" if r["failed"].get(e) else ""))
        paired = "; ".join(f"{short[e]} {p['mean_diff']:+.2f}±{p['se']:.2f}" for e, p in r["paired_accuracy_diff"].items())
        noise = r.get("rank_bootstrap_sd")
        lines.append(f"| {r['world']} | {r['method']} | " + " | ".join(cells)
                     + f" | {r['rank_raw']:+.2f} | {r['rank_norm']:+.2f} | {'-' if noise is None else f'{noise:.2f}'} | {paired or '-'} |")
    lines.append("")
    lines.append("zero-shot (held-out): " + "; ".join(f"{short[e]} {ref_zero[e]['accuracy']:.2f}" for e in REF))
    if ref_train:
        lines.append("reference on the development split: " + "; ".join(
            f"{short[e]} {ref_train[e]['results']['oga']['accuracy']:.2f} / {ref_train[e]['results']['oga']['eta10']:.2f}" for e in REF))
        lines.append("zero-shot on the development split: " + "; ".join(
            f"{short[e]} {ref_train[e]['results']['zero_shot']['accuracy']:.2f}" for e in REF))
    if tuned:
        lines.append(f"train-tuned nu: {tuned}")
    for r in rows:
        if "train_rank_raw" in r:
            lines.append(f"train rank raw {r['world']}: {r['train_rank_raw']:+.2f}")
    lines.append("scales (normalised proxy): " + ", ".join(f"{short[e]}:{m}={s:.2f}" for (e, m), s in scales.items()))
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
