"""Adapter host process for the development evaluator (not imported by anything else).

The evaluator starts one host per (method, experiment):

    python -m eval.train.harness --module M --factory F --kwargs JSON

The host imports the registered module once and then, for every stream, forks
a fresh child.  The child builds the adapter from the frozen text classifier,
receives the stream one batch of image features at a time, returns one class
index per image before the next batch is sent, and exits at the end of the
stream, so no state survives from one stream to the next.  After every batch
the child reports the retained state of the adapter (bytes reachable from the
adapter object and from the globals of workspace modules) so the evaluator can
enforce the memory operating point.

Framing on the protocol pipes: uint8 kind + uint64 payload length + payload.
"""
from __future__ import annotations

import argparse
import collections
import functools
import importlib
import json
import os
import struct
import sys
import traceback
import types

import numpy as np

STREAM, BATCH, END, QUIT = 1, 2, 3, 4
READY, ACK, PRED, DONE, ERROR, EXITED = 10, 11, 12, 13, 19, 20
_HDR = struct.Struct("<BQ")
_MAX_PAYLOAD = 1 << 30
_MAX_OBJECTS = 2_000_000
_HUGE = 1 << 62


def read_exact(fd: int, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining:
        chunk = os.read(fd, min(remaining, 1 << 20))
        if not chunk:
            raise EOFError("protocol pipe closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def send(fd: int, kind: int, payload: bytes = b"") -> None:
    write_all(fd, _HDR.pack(kind, len(payload)) + payload)


def recv(fd: int) -> tuple[int, bytes]:
    kind, length = _HDR.unpack(read_exact(fd, _HDR.size))
    if length > _MAX_PAYLOAD:
        raise ValueError(f"oversized message ({length} bytes)")
    return kind, (read_exact(fd, length) if length else b"")


# ---------------------------------------------------------------- state size

_ROOT = os.path.realpath(os.getcwd())
_EVAL = os.path.join(_ROOT, "eval")
_user_cache: tuple[int, list] = (-1, [])


def _is_user_file(path: str) -> bool:
    real = os.path.realpath(path)
    if "site-packages" in real or "dist-packages" in real:
        return False
    return real.startswith(_ROOT + os.sep) and not real.startswith(_EVAL + os.sep)


def _user_modules() -> list:
    global _user_cache
    if _user_cache[0] != len(sys.modules):
        mods = []
        for module in list(sys.modules.values()):
            path = getattr(module, "__file__", None)
            if isinstance(path, str) and _is_user_file(path):
                mods.append(module)
        _user_cache = (len(sys.modules), mods)
    return _user_cache[1]


def _ndarray_bytes(array: np.ndarray, storages: set) -> int:
    base = array
    while isinstance(base.base, np.ndarray):
        base = base.base
    key = ("cpu", base.__array_interface__["data"][0], base.nbytes)
    if key in storages:
        return 0
    storages.add(key)
    return int(base.nbytes)


def _tensor_bytes(tensor, storages: set) -> int:
    try:
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr(), storage.nbytes())
        size = int(storage.nbytes())
    except Exception:
        key = ("tensor", id(tensor), 0)
        size = int(tensor.numel() * tensor.element_size())
    if key in storages:
        return 0
    storages.add(key)
    return size


def state_bytes(adapter) -> int:
    """Bytes of state reachable from the adapter and from workspace-module globals."""
    torch = sys.modules.get("torch")
    tensor_type = getattr(torch, "Tensor", None) if torch is not None else None
    user_mods = _user_modules()
    user_names = {m.__name__ for m in user_mods}
    stack: list = [adapter]
    for module in user_mods:
        for key, value in vars(module).items():
            if key.startswith("__") or isinstance(value, types.ModuleType):
                continue
            stack.append(value)
    seen: set = set()
    storages: set = set()
    total = 0
    while stack:
        obj = stack.pop()
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        if len(seen) > _MAX_OBJECTS:
            return _HUGE
        if obj is None or isinstance(obj, (bool, float, complex)):
            total += 8
        elif isinstance(obj, int):
            total += max(8, (obj.bit_length() + 7) // 8)
        elif isinstance(obj, (str, bytes, bytearray)):
            total += len(obj)
        elif isinstance(obj, memoryview):
            total += obj.nbytes
        elif isinstance(obj, np.ndarray):
            total += _ndarray_bytes(obj, storages)
            if obj.dtype == object:
                stack.extend(obj.ravel().tolist())
        elif isinstance(obj, np.generic):
            total += obj.nbytes
        elif tensor_type is not None and isinstance(obj, tensor_type):
            total += _tensor_bytes(obj, storages)
            extra = getattr(obj, "__dict__", None)
            if extra:
                stack.extend(extra.values())
        elif isinstance(obj, dict):
            stack.extend(obj.keys())
            stack.extend(obj.values())
            extra = getattr(obj, "__dict__", None)
            if extra:
                stack.extend(extra.values())
        elif isinstance(obj, (list, tuple, set, frozenset, collections.deque)):
            stack.extend(obj)
            extra = getattr(obj, "__dict__", None)
            if extra:
                stack.extend(extra.values())
        elif isinstance(obj, types.ModuleType):
            continue
        elif isinstance(obj, type):
            if getattr(obj, "__module__", None) in user_names:
                stack.extend(v for k, v in vars(obj).items() if not k.startswith("__"))
        elif isinstance(obj, types.FunctionType):
            for cell in obj.__closure__ or ():
                try:
                    stack.append(cell.cell_contents)
                except ValueError:
                    pass
            if obj.__defaults__:
                stack.extend(obj.__defaults__)
            if obj.__kwdefaults__:
                stack.extend(obj.__kwdefaults__.values())
        elif isinstance(obj, types.MethodType):
            stack.append(obj.__self__)
            stack.append(obj.__func__)
        elif isinstance(obj, functools.partial):
            stack.extend((obj.func, obj.args, obj.keywords))
        else:
            try:
                cls = type(obj)
                if getattr(cls, "__module__", None) in user_names:
                    stack.append(cls)
                extra = getattr(obj, "__dict__", None)
                if isinstance(extra, dict):
                    stack.append(extra)
                for klass in cls.__mro__:
                    slots = klass.__dict__.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for slot in slots:
                        if slot in ("__dict__", "__weakref__"):
                            continue
                        try:
                            stack.append(getattr(obj, slot))
                        except AttributeError:
                            pass
            except Exception:
                pass
    return total


# ------------------------------------------------------------- child stream


def _as_class_indices(predictions, expected: int) -> np.ndarray:
    if hasattr(predictions, "detach"):
        predictions = predictions.detach().cpu().numpy()
    array = np.asarray(predictions)
    if array.dtype.kind not in "iu":
        raise TypeError(f"predictions must be integer class indices, got dtype {array.dtype}")
    if array.shape != (expected,):
        raise ValueError(f"predictions must have shape ({expected},), got {array.shape}")
    return array.astype("<i8")


def _run_stream(fin: int, fout: int, factory, kwargs: dict, payload: bytes) -> int:
    (header_len,) = struct.unpack("<I", payload[:4])
    header = json.loads(payload[4 : 4 + header_len].decode())
    num_classes, dim = int(header["num_classes"]), int(header["dim"])
    text = np.frombuffer(payload[4 + header_len :], dtype="<f4").reshape(num_classes, dim).copy()
    adapter = factory(text, float(header["logit_scale"]), **kwargs)
    send(fout, ACK)
    while True:
        kind, body = recv(fin)
        if kind == END:
            send(fout, DONE)
            return 0
        if kind != BATCH:
            raise RuntimeError(f"unexpected message {kind} inside a stream")
        features = np.frombuffer(body, dtype="<f4").reshape(-1, dim).copy()
        predictions = _as_class_indices(adapter.predict(features), features.shape[0])
        send(fout, PRED, struct.pack("<q", state_bytes(adapter)) + predictions.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--factory", default="make_adapter")
    parser.add_argument("--kwargs", default="{}")
    args = parser.parse_args()

    # Keep the protocol on private descriptors; stray prints go to stderr.
    fin, fout = os.dup(0), os.dup(1)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.dup2(2, 1)
    sys.path.insert(0, _ROOT)
    try:
        module = importlib.import_module(args.module)
        factory = getattr(module, args.factory)
        kwargs = json.loads(args.kwargs)
        if not isinstance(kwargs, dict):
            raise TypeError("kwargs must be a JSON object")
    except BaseException:
        send(fout, ERROR, traceback.format_exc()[-4000:].encode())
        return 1
    send(fout, READY)
    while True:
        kind, payload = recv(fin)
        if kind == QUIT:
            return 0
        if kind != STREAM:
            send(fout, ERROR, f"unexpected message {kind}".encode())
            return 1
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                code = _run_stream(fin, fout, factory, kwargs, payload)
            except BaseException:
                try:
                    send(fout, ERROR, traceback.format_exc()[-4000:].encode())
                except BaseException:
                    pass
            finally:
                try:
                    sys.stdout.flush()
                    sys.stderr.flush()
                finally:
                    os._exit(code)
        _, status = os.waitpid(pid, 0)
        send(fout, EXITED, struct.pack("<q", status))


if __name__ == "__main__":
    sys.exit(main())
