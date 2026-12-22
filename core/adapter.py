"""Adapter loader for MOSS Ref Fast (TA wiring).

Reads both `moss-ref-fast/1` and `snapref-moss/1` / `snapref-moss-train/1`
safetensors (float32, bfloat16, or FP8 with per-row scale).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
from collections import OrderedDict

import torch

from . import lora as L

FORMATS = ("moss-ref-fast/1", "snapref-moss-train/1", "snapref-moss/1")
SCALE_SUFFIX = "_scale"
MAX_HEADER = 100 * 1024 * 1024
KEEP_ON_CPU = 2

_lock = threading.Lock()
_loaded: "OrderedDict[tuple, Adapter]" = OrderedDict()


class AdapterError(ValueError):
    pass


def read_meta(path: str) -> dict:
    with open(path, "rb") as handle:
        head = handle.read(8)
        if len(head) != 8:
            raise AdapterError("not a safetensors file (no header)")
        (size,) = struct.unpack("<Q", head)
        if size > MAX_HEADER:
            raise AdapterError(f"header too large ({size} bytes)")
        raw = handle.read(size)
    if len(raw) != size:
        raise AdapterError("header cut short")
    header = json.loads(raw)
    meta = (header.get("__metadata__") or {}) if isinstance(header, dict) else {}
    text = meta.get("moss_ref_fast") or meta.get("snapref")
    if not text:
        raise AdapterError("no moss_ref_fast / snapref metadata in header")
    out = json.loads(text)
    if not isinstance(out, dict):
        raise AdapterError("adapter metadata is not a JSON object")
    return out


def check_meta(meta: dict, name: str = "the file") -> None:
    fmt = meta.get("format")
    if fmt not in FORMATS:
        raise AdapterError(f"{name}: unsupported format {fmt!r} (expected {', '.join(FORMATS)})")
    if meta.get("wiring") != "TA":
        raise AdapterError(f"{name}: unsupported wiring {meta.get('wiring')!r} (expected 'TA')")
    for key in ("layers", "rank", "alpha", "dim", "heads"):
        if key not in meta:
            raise AdapterError(f"{name}: missing metadata key '{key}'")


class Adapter:
    def __init__(self, path: str):
        from safetensors import safe_open

        self.path = path
        self.name = os.path.basename(path)
        self.meta = read_meta(path)
        check_meta(self.meta, self.name)
        self.read, self.draw, self.lam, self.role = {}, {}, None, None
        self.stored = set()
        with safe_open(path, framework="pt") as f:
            keys = set(f.keys())
            for k in sorted(keys):
                if k.endswith(SCALE_SUFFIX) and k[:-len(SCALE_SUFFIX)] in keys:
                    continue
                t = f.get_tensor(k)
                if k.startswith(("read.", "draw.")):
                    self.stored.add(str(t.dtype).replace("torch.", ""))
                    if k + SCALE_SUFFIX in keys:
                        t = (t.float() * f.get_tensor(k + SCALE_SUFFIX).float()).to(torch.bfloat16)
                if k.startswith("read."):
                    self.read[k[5:]] = t
                elif k.startswith("draw."):
                    self.draw[k[5:]] = t
                elif k == "lam":
                    self.lam = t.float()
                elif k == "role":
                    self.role = t.float()
        m = self.meta
        self.layers = int(m["layers"])
        self.heads = int(m["heads"])
        self.dim = int(m["dim"])
        self.scale = float(m["alpha"]) / float(m["rank"])
        self._check_tensors()
        stat = os.stat(path)
        self.token = hashlib.sha1(f"{os.path.realpath(path)}|{stat.st_mtime_ns}|{stat.st_size}".encode()).hexdigest()
        self._device = None

    def _check_tensors(self) -> None:
        if self.lam is None or tuple(self.lam.shape) != (self.layers, self.heads):
            raise AdapterError(f"{self.name}: invalid lam shape")
        for side, state, targets in (("read", self.read, L.READ_TARGETS), ("draw", self.draw, L.DRAW_TARGETS)):
            missing = [
                f"{side}.layers.{i}.{t}.{ab}"
                for i in range(self.layers)
                for t in targets
                for ab in "AB"
                if f"layers.{i}.{t}.{ab}" not in state
            ]
            if missing:
                raise AdapterError(f"{self.name}: {len(missing)} missing tensors (first: {missing[0]})")

    def on(self, device, dtype):
        key = (str(device), dtype)
        d = self._device
        if d is None or d[0] != key:
            self._device = None
            d = (
                key,
                L.Bank(self.read, self.layers, L.READ_TARGETS, self.scale, device, dtype),
                L.Bank(self.draw, self.layers, L.DRAW_TARGETS, self.scale, device, dtype),
                None if self.role is None else self.role.to(device),
            )
            self._device = d
        return d[1], d[2], d[3]

    def release(self) -> None:
        self._device = None


def load(path: str) -> Adapter:
    stat = os.stat(path)
    key = (os.path.realpath(path), stat.st_mtime_ns, stat.st_size)
    with _lock:
        ad = _loaded.get(key)
        if ad is not None:
            _loaded.move_to_end(key)
            return ad
        for old in [k for k in _loaded if k[0] == key[0]]:
            _loaded.pop(old).release()
        ad = Adapter(path)
        _loaded[key] = ad
        while len(_loaded) > KEEP_ON_CPU:
            _loaded.popitem(last=False)[1].release()
        return ad


def release_all(except_token: str | None = None) -> None:
    with _lock:
        for ad in _loaded.values():
            if ad.token != except_token:
                ad.release()
