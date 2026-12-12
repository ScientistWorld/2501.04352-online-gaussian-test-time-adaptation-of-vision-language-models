"""Held-out evaluation of online test-time adaptation methods on EuroSAT.

    python -m eval.test.evaluate_otta_slice      (via scripts/evaluate_test.sh)

Every method on disk is scored: a method is registered by a file
``outputs/<name>/adapter.json`` = {"module": ..., "factory": ..., "kwargs": {...}}.
The evaluator runs each adapter itself (eval/test/harness.py) on the held-out
EuroSAT split, on streams it generates, one batch at a time, and computes every
number from the returned class indices.  Nothing the method writes is read.

Fail-closed: the old scores file is deleted first, every method x experiment
starts at its worst value (0) and keeps it unless its run completes and passes
every check (valid class indices for every image, retained state within the
memory budget).  If no method is registered, a ``missing_method`` entry with
worst values is written.  The zero-shot baseline is computed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets"

EXPERIMENTS = {
    "eurosat_otta_vit_b16": ("vit_b16", "text_standard"),
    "eurosat_otta_vit_b16_custom_prompts": ("vit_b16", "text_custom"),
    "eurosat_otta_vit_b32": ("vit_b32", "text_standard"),
}
METRICS = ("accuracy", "eta10", "worst_run_accuracy")
N_STREAMS = 100
BATCH_SIZE = 32
MASTER_SEED = 271828
LOGIT_SCALE = 100.0
TAIL_FRACTION = 0.10
CLASS_FOLDERS = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]
BASELINE = "zero_shot"
MISSING = "missing_method"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

STREAM, BATCH, END, QUIT = 1, 2, 3, 4
READY, ACK, PRED, DONE, ERROR, EXITED = 10, 11, 12, 13, 19, 20
_HDR = struct.Struct("<BQ")


def memory_budget_bytes(num_classes: int, dim: int) -> int:
    """Retained-state budget: an OGA-sized state at the paper's cache size.

    Room for 8 cached d-dim vectors per class, two d x d statistics, 8 further
    per-class d-vectors and 16384 scalars, all counted as float32.
    """
    return 4 * (16 * num_classes * dim + 2 * dim * dim + 16384)


def worst() -> dict[str, float]:
    return {metric: 0.0 for metric in METRICS}


class RunFailed(Exception):
    pass


# ------------------------------------------------------------------ protocol


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining:
        chunk = os.read(fd, min(remaining, 1 << 20))
        if not chunk:
            raise RunFailed("adapter process closed the protocol pipe")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _send(fd: int, kind: int, payload: bytes = b"") -> None:
    view = memoryview(_HDR.pack(kind, len(payload)) + payload)
    try:
        while view:
            view = view[os.write(fd, view):]
    except (BrokenPipeError, OSError) as exc:
        raise RunFailed(f"adapter process is gone ({exc})") from None


def _recv(fd: int, expected: int) -> bytes:
    kind, length = _HDR.unpack(_read_exact(fd, _HDR.size))
    if length > (1 << 30):
        raise RunFailed("malformed reply from adapter process")
    payload = _read_exact(fd, length) if length else b""
    if kind == ERROR:
        raise RunFailed("adapter raised:\n" + payload.decode(errors="replace")[-3000:])
    if kind == EXITED and expected != EXITED:
        (status,) = struct.unpack("<q", payload)
        raise RunFailed(f"adapter process exited mid-stream (status {status})")
    if kind != expected:
        raise RunFailed(f"unexpected reply {kind} (wanted {expected})")
    return payload


# ------------------------------------------------------------------ helpers


def stream_orders(num_images: int) -> list[np.ndarray]:
    rng = np.random.default_rng(MASTER_SEED)
    seeds = rng.choice(10_000 * N_STREAMS, size=N_STREAMS, replace=False)
    return [np.random.default_rng(int(seed)).permutation(num_images) for seed in seeds]


def discover_methods() -> dict[str, dict | str]:
    methods: dict[str, dict | str] = {}
    for path in sorted((ROOT / "outputs").glob("*/adapter.json")):
        name = path.parent.name
        if name in (BASELINE, MISSING) or not NAME_RE.match(name):
            print(f"[eval] ignoring registration with reserved or invalid name: {path}", file=sys.stderr)
            continue
        try:
            spec = json.loads(path.read_text())
            if not isinstance(spec, dict):
                raise ValueError("adapter.json must hold a JSON object")
            module = spec.get("module")
            factory = spec.get("factory", "make_adapter")
            kwargs = spec.get("kwargs", {})
            if not isinstance(module, str) or not MODULE_RE.match(module):
                raise ValueError("'module' must be a dotted Python module path")
            if not isinstance(factory, str) or not IDENT_RE.match(factory):
                raise ValueError("'factory' must be a Python identifier")
            if not isinstance(kwargs, dict):
                raise ValueError("'kwargs' must be a JSON object")
            methods[name] = {"module": module, "factory": factory, "kwargs": kwargs}
        except Exception as exc:  # an unreadable registration is a failed method
            methods[name] = f"invalid registration: {exc}"
    return methods


def load_features() -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for backbone in sorted({b for b, _ in EXPERIMENTS.values()}):
        with np.load(ASSETS / f"test_features_{backbone}.npz") as data:
            out[backbone] = {
                "image": np.ascontiguousarray(data["image_features"].astype("<f4")),
                "text_standard": np.ascontiguousarray(data["text_standard"].astype("<f4")),
                "text_custom": np.ascontiguousarray(data["text_custom"].astype("<f4")),
            }
    return out


def build_labels() -> np.ndarray:
    """Rebuild the held-out labels from the public EuroSAT folder tree."""
    spec = json.loads((ASSETS / "test_ids.json").read_text())
    base_root = ROOT / "data" / "downloads" / "eurosat"
    base = None
    for candidate in (base_root / "2750", base_root, base_root / "EuroSAT" / "2750", base_root / "EuroSAT"):
        if all((candidate / folder).is_dir() for folder in CLASS_FOLDERS):
            base = candidate
            break
    if base is None:
        raise FileNotFoundError("EuroSAT RGB folders not found under data/downloads/eurosat")
    lookup = {}
    for label, folder in enumerate(CLASS_FOLDERS):
        for path in (base / folder).glob("*.jpg"):
            lookup[hashlib.sha1(f"{folder}/{path.name}".encode()).hexdigest()[:16]] = label
    labels = np.asarray([lookup[i] for i in spec["ids"]], dtype=np.int64)
    digest = hashlib.sha256("".join(map(str, labels.tolist())).encode()).hexdigest()
    counts = np.bincount(labels, minlength=len(CLASS_FOLDERS)).tolist()
    if digest != spec["label_digest_sha256"] or counts != spec["class_counts"]:
        raise RuntimeError("held-out labels do not match their recorded digest")
    return labels


def summarize(per_stream: np.ndarray) -> dict[str, float]:
    values = np.sort(per_stream)
    tail = max(1, math.ceil(TAIL_FRACTION * len(values)))
    return {
        "accuracy": float(100.0 * values.mean()),
        "eta10": float(100.0 * values[:tail].mean()),
        "worst_run_accuracy": float(100.0 * values[0]),
    }


def run_adapter(spec: dict, image: np.ndarray, text: np.ndarray, orders: list[np.ndarray], log_path: Path):
    """Run one adapter over every stream; return (predictions [S, N], max state bytes)."""
    num_images, dim = image.shape
    num_classes = text.shape[0]
    budget = memory_budget_bytes(num_classes, dim)
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "PYTHONHASHSEED": "0", "PYTHONPATH": str(ROOT)})
    log_path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({"num_classes": num_classes, "dim": dim, "logit_scale": LOGIT_SCALE}).encode()
    stream_msg = struct.pack("<I", len(header)) + header + text.tobytes()
    predictions = np.full((len(orders), num_images), -1, dtype=np.int16)
    max_state = 0
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "eval.test.harness", "--module", spec["module"],
             "--factory", spec["factory"], "--kwargs", json.dumps(spec["kwargs"])],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0,
        )
        fin, fout = proc.stdout.fileno(), proc.stdin.fileno()
        try:
            _recv(fin, READY)
            for s, order in enumerate(orders):
                _send(fout, STREAM, stream_msg)
                _recv(fin, ACK)
                for start in range(0, num_images, BATCH_SIZE):
                    idx = order[start : start + BATCH_SIZE]
                    _send(fout, BATCH, image[idx].tobytes())
                    reply = _recv(fin, PRED)
                    (state,) = struct.unpack("<q", reply[:8])
                    pred = np.frombuffer(reply[8:], dtype="<i8")
                    if pred.shape[0] != idx.shape[0]:
                        raise RunFailed(f"stream {s}: {pred.shape[0]} predictions for {idx.shape[0]} images")
                    if pred.min() < 0 or pred.max() >= num_classes:
                        raise RunFailed(f"stream {s}: class index outside [0, {num_classes})")
                    if state > budget:
                        raise RunFailed(f"stream {s}: retained state {state} bytes exceeds the budget of {budget} bytes")
                    max_state = max(max_state, state)
                    predictions[s, idx] = pred
                _send(fout, END)
                _recv(fin, DONE)
                (status,) = struct.unpack("<q", _recv(fin, EXITED))
                if status != 0:
                    raise RunFailed(f"stream {s}: adapter process exit status {status}")
            _send(fout, QUIT)
            proc.wait()
        except RunFailed:
            raise
        except Exception as exc:
            raise RunFailed(f"{type(exc).__name__}: {exc}") from None
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if (predictions < 0).any():
        raise RunFailed("some images received no prediction")
    return predictions, max_state


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def scores_payload(results: dict, failures: dict, num_images: int) -> dict:
    experiments = {}
    for exp in EXPERIMENTS:
        experiments[exp] = {
            "results": results[exp],
            "metadata": {
                "slice": "test",
                "images": num_images,
                "streams": N_STREAMS,
                "batch_size": BATCH_SIZE,
                "failed": failures.get(exp, {}),
            },
        }
    return {"experiments": experiments}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--details", default="logs/eval_test/details.json")
    args = parser.parse_args()
    output = ROOT / args.output
    details_path = ROOT / args.details
    output.unlink(missing_ok=True)

    methods = discover_methods()
    if not methods:
        methods = {MISSING: "no outputs/<name>/adapter.json registration found"}
    names = [BASELINE] + sorted(methods)
    ids = json.loads((ASSETS / "test_ids.json").read_text())["ids"]
    results = {exp: {name: worst() for name in names} for exp in EXPERIMENTS}
    failures: dict[str, dict[str, str]] = {exp: {} for exp in EXPERIMENTS}
    write_json(output, scores_payload(results, failures, len(ids)))

    features = load_features()
    orders = stream_orders(len(ids))
    labels = None
    details: dict = {"streams": N_STREAMS, "batch_size": BATCH_SIZE, "methods": {}}
    for name in sorted(methods):
        spec = methods[name]
        details["methods"][name] = {}
        for exp, (backbone, text_key) in EXPERIMENTS.items():
            image, text = features[backbone]["image"], features[backbone][text_key]
            record: dict = {}
            try:
                if not isinstance(spec, dict):
                    raise RunFailed(spec)
                predictions, max_state = run_adapter(
                    spec, image, text, orders, ROOT / "logs" / "eval_test" / f"{name}.{exp}.log")
                if labels is None:
                    labels = build_labels()
                per_stream = (predictions == labels[None, :]).mean(axis=1)
                results[exp][name] = summarize(per_stream)
                record = {"per_stream_accuracy": per_stream.tolist(), "max_state_bytes": max_state,
                          "budget_bytes": memory_budget_bytes(text.shape[0], image.shape[1])}
            except RunFailed as exc:
                results[exp][name] = worst()
                failures[exp][name] = str(exc)[:2000]
                record = {"failed": str(exc)[:4000]}
            details["methods"][name][exp] = record
            print(f"[eval/test] {name} {exp}: {results[exp][name]}"
                  + (f" FAILED: {failures[exp][name][:300]}" if name in failures[exp] else ""), flush=True)
            write_json(output, scores_payload(results, failures, len(ids)))
            write_json(details_path, details)

    if labels is None:
        labels = build_labels()
    for exp, (backbone, text_key) in EXPERIMENTS.items():
        image, text = features[backbone]["image"], features[backbone][text_key]
        zero_shot = np.argmax(image @ text.T, axis=1)
        results[exp][BASELINE] = summarize(np.asarray([(zero_shot == labels).mean()]))
    write_json(output, scores_payload(results, failures, len(ids)))
    write_json(details_path, details)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
