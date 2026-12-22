"""Low-rank side increments for MOSS Ref Fast (TA wiring).

Applied alongside frozen base weights (never merged into weights), so BF16 and
INT8 ConvRot MOSS-Image checkpoints work identically and FFN fused kernels stay intact.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

READ_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
DRAW_TARGETS = ("q", "o")


class Delta:
    __slots__ = ("A", "B", "scale")

    def __init__(self, A: torch.Tensor, B: torch.Tensor, scale: float):
        self.A = A
        self.B = B
        self.scale = float(scale)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
        return h if self.scale == 1.0 else h * self.scale


def fused_slice(target: str, dim: int) -> slice:
    i = ("q", "k", "v").index(target)
    return slice(i * dim, (i + 1) * dim)


def add_delta(
    out: torch.Tensor,
    x: torch.Tensor,
    lora: Optional[Delta],
    rows=None,
    tokens: Optional[slice] = None,
    feat: Optional[slice] = None,
    x_selected: bool = False,
) -> torch.Tensor:
    if lora is None:
        return out
    tok = tokens if tokens is not None else slice(None)
    fs = feat if feat is not None else slice(None)
    if rows is None or isinstance(rows, slice):
        rs = rows if rows is not None else slice(None)
        delta = lora(x if x_selected else x[rs, tok])
        if delta.numel() == 0:
            return out
        out[rs, tok, fs] += delta.to(out.dtype)
        return out
    ridx = torch.as_tensor(rows, dtype=torch.long, device=out.device)
    if ridx.numel() == 0:
        return out
    delta = lora(x if x_selected else x.index_select(0, ridx)[:, tok])
    sub = out.index_select(0, ridx)
    sub[:, tok, fs] += delta.to(out.dtype)
    out.index_copy_(0, ridx, sub)
    return out


class Bank:
    def __init__(self, state: Dict[str, torch.Tensor], layers: int, targets, scale: float, device, dtype):
        self.targets = tuple(targets)
        self.layers = []
        for i in range(layers):
            d = {}
            for t in self.targets:
                A = state[f"layers.{i}.{t}.A"]
                B = state[f"layers.{i}.{t}.B"]
                d[t] = Delta(A.to(device=device, dtype=dtype), B.to(device=device, dtype=dtype), scale)
            self.layers.append(d)

    def layer(self, i: int) -> Dict[str, Delta]:
        return self.layers[i] if i < len(self.layers) else {}

    @property
    def nbytes(self) -> int:
        return sum(
            d.A.numel() * d.A.element_size() + d.B.numel() * d.B.element_size()
            for lay in self.layers
            for d in lay.values()
        )
