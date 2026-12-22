"""Attention & RoPE primitives for MOSS Ref Fast (TA additive read).

RoPE layout of MOSS-Image (split-half):
  Pair j of a head is elements (j, j + D/2), running axis by axis over (r, f, h, w),
  each axis with axes_dim[a] / 2 frequencies theta ** (-2i / axes_dim[a]).
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F


def heads_split(t: torch.Tensor, heads: int) -> torch.Tensor:
    """(B, N, H*D) -> (B, H, N, D)."""
    B, N, _ = t.shape
    return t.view(B, N, heads, -1).transpose(1, 2)


def heads_merge(t: torch.Tensor) -> torch.Tensor:
    """(B, H, N, D) -> (B, N, H*D)."""
    B, H, N, D = t.shape
    return t.transpose(1, 2).reshape(B, N, H * D)


def read_additive(
    q_t: torch.Tensor,
    k_r: torch.Tensor,
    v_r: torch.Tensor,
    lam: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Isolated softmax over reference keys alone, scaled per head by lam (H,).
    At lam = 0 returns exact zeros so base model behavior is completely preserved.
    """
    if bias is None:
        r = F.scaled_dot_product_attention(q_t, k_r, v_r)
    else:
        m = bias.to(device=q_t.device, dtype=q_t.dtype).reshape(1, 1, 1, -1)
        r = F.scaled_dot_product_attention(q_t, k_r, v_r, attn_mask=m)
    return r * lam.reshape(1, -1, 1, 1).to(r.dtype)


def pair_frequencies(axes_dim: Sequence[int], theta: float = 10000.0):
    omegas, axis = [], []
    for a, d in enumerate(axes_dim):
        i = torch.arange(d // 2, dtype=torch.float64)
        omegas.append(float(theta) ** (-2.0 * i / d))
        axis.append(torch.full((d // 2,), a, dtype=torch.long))
    return torch.cat(omegas), torch.cat(axis)


def axis_pairs(axes_dim: Sequence[int], axis: int) -> slice:
    start = sum(d // 2 for d in axes_dim[:axis])
    return slice(start, start + axes_dim[axis] // 2)


def rotate_pairs(a: torch.Tensor, b: torch.Tensor, shift: float, omega: torch.Tensor):
    work = torch.float64 if a.dtype == torch.float64 else torch.float32
    ang = float(shift) * omega
    c = torch.cos(ang).to(device=a.device, dtype=work)
    s = torch.sin(ang).to(device=a.device, dtype=work)
    a, b = a.to(work), b.to(work)
    return a * c - b * s, a * s + b * c
