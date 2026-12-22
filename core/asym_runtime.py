"""Fast Shared-Softmax (`moss-asym-dual/1` & legacy `asym`) runtime for MOSS-Image.

Supports two asymmetric shared-softmax formats seamlessly:
  1. `moss-asym-dual/1` (MOSS Ref Fast v2 — primary recommended architecture):
     - Separate `ref` LoRA (q,k,v,o,ffn) + `role` (t=0 time-embedding offset) + `r_kbias` (r-axis key bias).
     - Separate `tgt` LoRA ONLY on image tokens [:hw]'s (q,k,v,o) — target FFN & text tokens 100% untouched!
     - Non-overlapping shifted reference RoPE (`h_shift = 0.5*(H+rH) + h_gap`, `f_shift = text_len`):
       `ref_kv` is encoded ONCE via `dm.preprocess_refs` at `(f=0, h=centered)`, `r_kbias` is folded into
       `K_ref`'s r-axis dims once, and `K_ref`'s `(f, h)` frequency pairs are rotated in 0.1 ms whenever
       `text_len` or target `H` changes!
     - Shared softmax `[K_self (img+txt), K_ref]` inside a single native `MM.attention` (Flash/Sage fast-path),
       with 100% untouched fused INT8 ConvRot `situ` FFN during denoising.
  2. Legacy `arch="asym"` single-LoRA (`diffusion_model.layers.<i>.proj.<t>.lora_{A,B}.weight`) for backward
     compatibility with older checkpoints.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import types
import uuid
import weakref
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open

from . import attn as A
from .lora import Delta, add_delta, fused_slice

DUAL_FORMAT = "moss-asym-dual/1"
REF_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
TGT_TARGETS = ("q", "k", "v", "o")

DUAL_ENC_KEY = "moss_asym_dual_encode"
DUAL_RUN_KEY = "moss_asym_dual_run"
LEGACY_ENC_KEY = "moss_ref_asym_encode"
LEGACY_RUN_KEY = "moss_ref_asym_run"
WRAPPER_KEY = "moss_ref_asym_fast"
WRAPPER_TYPE = "diffusion_model"
_DROP_FOR_ENCODE = (
    DUAL_RUN_KEY,
    DUAL_ENC_KEY,
    LEGACY_RUN_KEY,
    LEGACY_ENC_KEY,
    "cond_or_uncond",
    "uuids",
    "optimized_attention_override",
    "patches_replace",
)
log = logging.getLogger("moss_ref_fast")


def _strip_prefix(key: str) -> str:
    for pref in ("diffusion_model.", "transformer.", "model.diffusion_model."):
        if key.startswith(pref):
            return key[len(pref):]
    return key


def is_dual_asym(path: str) -> bool:
    try:
        with safe_open(path, "pt") as f:
            raw_meta = (f.metadata() or {}).get("moss_ref_adapter")
            if raw_meta:
                md = json.loads(raw_meta)
                if md.get("format") == DUAL_FORMAT or md.get("arch") == "asym_dual":
                    return True
            keys = set(f.keys())
            return "ref.layers.0.q.A" in keys and "tgt.layers.0.q.A" in keys
    except Exception:
        return False


def _comfy_ops():
    import comfy.ldm.moss_image.model as MM
    import comfy.ops as cops
    return MM, cops


def _in_window(model_sampling, sigma, end: float) -> bool:
    if end >= 1.0:
        return True
    if end <= 0.0:
        return False
    s = float(sigma.flatten()[0])
    return s >= model_sampling.percent_to_sigma(end) - 1e-5


def _model_token(dm) -> str:
    tok = dm.__dict__.get("_moss_ref_asym_token")
    if tok is None:
        tok = uuid.uuid4().hex
        dm._moss_ref_asym_token = tok
    return tok


def _split_cond_rows(cond_or_uncond: Sequence[int], B: int) -> Tuple[List[int], List[int]]:
    cu = list(cond_or_uncond or [0])
    if not cu or B % len(cu) != 0:
        return list(range(B)), []
    per = B // len(cu)
    cond = [j * per + r for j, c in enumerate(cu) if c == 0 for r in range(per)]
    uncond = [j * per + r for j, c in enumerate(cu) if c != 0 for r in range(per)]
    return cond, uncond


# =====================================================================================
# 1. MOSS Ref Fast v2 (`moss-asym-dual/1`): Dual-Stream Shared-Softmax + Shifted RoPE
# =====================================================================================


class AsymDualAdapter:
    def __init__(self, path: str):
        self.path = path
        self.name = os.path.basename(path)
        self.meta: dict = {}
        self.ref_entries: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
        self.tgt_entries: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
        self.role: Optional[torch.Tensor] = None
        self.r_kbias: Optional[torch.Tensor] = None

        with safe_open(path, "pt") as f:
            raw_meta = (f.metadata() or {}).get("moss_ref_adapter")
            if raw_meta:
                try:
                    self.meta = json.loads(raw_meta)
                except Exception:
                    pass
            keys = set(f.keys())
            self.layers = int(self.meta.get("layers", 42))
            self.rank = int(self.meta.get("rank", 64))
            self.alpha = float(self.meta.get("alpha", self.rank))
            self.scale = self.alpha / max(1, self.rank)
            self.h_gap = float(self.meta.get("h_gap", 4.0))

            for i in range(self.layers):
                rd = {}
                for t in REF_TARGETS:
                    ka, kb = f"ref.layers.{i}.{t}.A", f"ref.layers.{i}.{t}.B"
                    if ka in keys and kb in keys:
                        rd[t] = (f.get_tensor(ka).clone(), f.get_tensor(kb).clone())
                if rd:
                    self.ref_entries[i] = rd
                td = {}
                for t in TGT_TARGETS:
                    ka, kb = f"tgt.layers.{i}.{t}.A", f"tgt.layers.{i}.{t}.B"
                    if ka in keys and kb in keys:
                        td[t] = (f.get_tensor(ka).clone(), f.get_tensor(kb).clone())
                if td:
                    self.tgt_entries[i] = td
            if "role" in keys:
                self.role = f.get_tensor("role").float().clone()
            if "r_kbias" in keys:
                self.r_kbias = f.get_tensor("r_kbias").float().clone()

        if not self.ref_entries or not self.tgt_entries:
            raise ValueError(f"[MOSS Ref Fast / asym_dual] incomplete ref/tgt weights in {path}")
        stat = os.stat(path)
        self.token = hashlib.sha1(f"{os.path.realpath(path)}|{stat.st_mtime_ns}|{stat.st_size}".encode()).hexdigest()
        self._ref_dev = None
        self._tgt_dev = None

    def ref_on(self, device, dtype) -> Tuple[List[Dict[str, Delta]], Optional[torch.Tensor]]:
        """Reference stream always runs at trained 1.0 scale so cached K/V stays valid across strength tweaks."""
        key = (str(device), dtype)
        if self._ref_dev is None or self._ref_dev[0] != key:
            layers: List[Dict[str, Delta]] = [{} for _ in range(self.layers)]
            for li, td in self.ref_entries.items():
                for t, (A_w, B_w) in td.items():
                    layers[li][t] = Delta(A_w.to(device=device, dtype=dtype), B_w.to(device=device, dtype=dtype), self.scale)
            role_d = None if self.role is None else self.role.to(device=device)
            self._ref_dev = (key, layers, role_d)
        return self._ref_dev[1], self._ref_dev[2]

    def tgt_on(self, device, dtype, strength: float = 1.0) -> List[Dict[str, Delta]]:
        key = (str(device), dtype, float(strength))
        if self._tgt_dev is None or self._tgt_dev[0] != key:
            sc = self.scale * float(strength)
            layers: List[Dict[str, Delta]] = [{} for _ in range(self.layers)]
            for li, td in self.tgt_entries.items():
                for t, (A_w, B_w) in td.items():
                    layers[li][t] = Delta(A_w.to(device=device, dtype=dtype), B_w.to(device=device, dtype=dtype), sc)
            self._tgt_dev = (key, layers)
        return self._tgt_dev[1]


class AsymDualCache:
    """Holds post-RoPE reference K/V `(1, layers, 2, R, D)` encoded once at `(f=0, h=centered)` and rotates
    both `f` (axis=1) and `h` (axis=2) pairs on demand without re-encoding or accumulating rounding error."""

    def __init__(
        self,
        kv: torch.Tensor,
        ref_hw: Tuple[int, int],
        heads: int,
        axes_dim: Sequence[int],
        r_kbias: Optional[torch.Tensor] = None,
        theta: float = 10000.0,
    ):
        self.kv = kv
        self.ref_h, self.ref_w = int(ref_hw[0]), int(ref_hw[1])
        self.heads = int(heads)
        self.axes_dim = tuple(int(d) for d in axes_dim)
        self.total = int(kv.shape[3])
        head_dim = kv.shape[-1] // self.heads
        self.P = head_dim // 2  # 64

        omega, _ = A.pair_frequencies(self.axes_dim, float(theta))
        self.r_pairs = A.axis_pairs(self.axes_dim, 0)  # 0..16
        self.f_pairs = A.axis_pairs(self.axes_dim, 1)  # 16..32
        self.h_pairs = A.axis_pairs(self.axes_dim, 2)  # 32..48
        self.omega_f = omega[self.f_pairs]
        self.omega_h = omega[self.h_pairs]

        # Keep clean r-axis base so changing `strength` updates r_kbias cleanly without re-encoding!
        k_view = self.kv[:, :, 0].unflatten(-1, (self.heads, 2 * self.P))
        rp = self.r_pairs
        self._r0 = (k_view[..., rp].clone(), k_view[..., self.P + rp.start : self.P + rp.stop].clone())
        self._r_kbias = None if r_kbias is None else r_kbias.detach().to(device=kv.device, dtype=torch.float32)
        self._applied_strength: Optional[float] = None

        fp = self.f_pairs
        hp = self.h_pairs
        self._f0 = (k_view[..., fp].clone(), k_view[..., self.P + fp.start : self.P + fp.stop].clone())
        self._h0 = (k_view[..., hp].clone(), k_view[..., self.P + hp.start : self.P + hp.stop].clone())
        self.f_shift = 0.0
        self.h_shift = 0.0

        if self._r_kbias is not None:
            self.apply_kbias_strength(1.0)

    def apply_kbias_strength(self, strength: float) -> None:
        if self._r_kbias is None:
            return
        strength = float(strength)
        if self._applied_strength == strength:
            return
        k_view = self.kv[:, :, 0].unflatten(-1, (self.heads, 2 * self.P))
        rp = self.r_pairs
        r_half = rp.stop - rp.start  # 16
        b = (self._r_kbias * strength).to(dtype=k_view.dtype)  # (layers, heads, 32)
        # k_view has shape (1, layers, R, heads, 128) -> broadcast b as (1, layers, 1, heads, 16)
        b0 = b[:, :, :r_half].unsqueeze(0).unsqueeze(2)
        b1 = b[:, :, r_half:].unsqueeze(0).unsqueeze(2)
        k_view[..., rp] = self._r0[0] + b0
        k_view[..., self.P + rp.start : self.P + rp.stop] = self._r0[1] + b1
        self._applied_strength = strength

    def rotate_to(self, f_shift: float, h_shift: float) -> None:
        if self.total == 0:
            return
        f_shift = float(f_shift)
        h_shift = float(h_shift)
        k_view = self.kv[:, :, 0].unflatten(-1, (self.heads, 2 * self.P))

        if f_shift != self.f_shift:
            fp = self.f_pairs
            fa = k_view[..., fp]
            fb = k_view[..., self.P + fp.start : self.P + fp.stop]
            fa0, fb0 = self._f0
            for i in range(self.kv.shape[1]):
                ra, rb = A.rotate_pairs(fa0[:, i], fb0[:, i], f_shift, self.omega_f)
                fa[:, i] = ra.to(fa.dtype)
                fb[:, i] = rb.to(fb.dtype)
            self.f_shift = f_shift

        if h_shift != self.h_shift:
            hp = self.h_pairs
            ha = k_view[..., hp]
            hb = k_view[..., self.P + hp.start : self.P + hp.stop]
            ha0, hb0 = self._h0
            for i in range(self.kv.shape[1]):
                ra, rb = A.rotate_pairs(ha0[:, i], hb0[:, i], h_shift, self.omega_h)
                ha[:, i] = ra.to(ha.dtype)
                hb[:, i] = rb.to(hb.dtype)
            self.h_shift = h_shift

    def layer_kv(self, i: int, batch: int) -> torch.Tensor:
        """Returns `(batch, 2, R, D)` view suitable for `MM.attention(..., ref_kv=...)`."""
        kv_i = self.kv[:, i]  # (1, 2, R, D)
        return kv_i if batch == 1 else kv_i.expand(batch, -1, -1, -1)


class _AsymStore:
    def __init__(self):
        self.key = None
        self.val = None

    def get(self, key):
        return self.val if self.key == key else None

    def put(self, key, val):
        self.key = key
        self.val = val

    def clear(self):
        self.key = None
        self.val = None


STORE = _AsymStore()


def install(dm) -> None:
    for i, block in enumerate(dm.layers):
        if block.__dict__.get("_mra_installed"):
            block._mra_index = i
            continue
        block._mra_prev = block.__dict__.get("forward")
        block._mra_index = i
        block.forward = types.MethodType(_patched_forward, block)
        block._mra_installed = True


def _stock(block, x, mod, pe, to, ref, ref_kv, kv_out, mask):
    prev = block.__dict__.get("_mra_prev")
    if prev is not None:
        return prev(x, mod, pe, to, ref, ref_kv, kv_out, mask)
    return type(block).forward(block, x, mod, pe, to, ref, ref_kv, kv_out, mask)


def _dual_encode_forward(block, ctx, x, mod, pe, to, ref, ref_kv, kv_out, mask):
    """Reference t=0 encoding pass: full `ref` LoRA on (q, k, v, o, ffn_up_gate, ffn_down)."""
    MM, cops = ctx["ops"]
    layers = ctx["layers"]
    i = block._mra_index
    lo = layers[i] if i < len(layers) else {}
    if not lo:
        return _stock(block, x, mod, pe, to, ref, ref_kv, kv_out, mask)

    y = MM.modulate(x, block.norm1, mod, 0, ref)
    if block.fused_qkv:
        qkv = block.proj["qkv"](y)
        D = qkv.shape[-1] // 3
        for t in ("q", "k", "v"):
            qkv = add_delta(qkv, y, lo.get(t), feat=fused_slice(t, D))
        q, k, v = qkv.chunk(3, dim=-1)
    else:
        q = add_delta(block.proj["q"](y), y, lo.get("q"))
        k = add_delta(block.proj["k"](y), y, lo.get("k"))
        v = add_delta(block.proj["v"](y), y, lo.get("v"))
    del y

    out = MM.attention(q, k, v, block.q_norm, block.k_norm, pe, block.num_heads, block.comfy_attention, to, ref_kv, kv_out, mask)
    del q, k, v
    o = add_delta(block.proj["o"](out), out, lo.get("o"))
    x = MM.residual(x, o, mod, 2, ref)
    del out, o

    y = MM.modulate(x, block.norm2, mod, 3, ref)
    u = add_delta(block.proj["ffn_up_gate"](y), y, lo.get("ffn_up_gate"))
    del y
    f = cops.linear_input_act(block.proj["ffn_down"], u, "situ")
    if lo.get("ffn_down") is not None:
        situ_fn = getattr(cops, "INPUT_ACT_EAGER", {}).get("situ")
        if situ_fn is not None:
            act = situ_fn(u)
        else:
            h, g = u.chunk(2, dim=-1)
            act = MM.situ(h, g)
        f = add_delta(f, act, lo.get("ffn_down"))
    return MM.residual(x, f, mod, 5, ref)


def _dual_run_forward(block, ctx, x, mod, pe, to, ref, ref_kv, kv_out, mask):
    """Target denoising pass: `tgt` LoRA ONLY on image tokens [:hw]'s (q,k,v,o) + shared softmax + untouched FFN!"""
    MM, cops = ctx["ops"]
    layers = ctx["layers"]
    cache: AsymDualCache = ctx["cache"]
    hw: int = ctx["hw"]
    ref_in_uncond: bool = ctx["ref_in_uncond"]
    i = block._mra_index
    lo = layers[i] if i < len(layers) else {}

    B = x.shape[0]
    cond_rows, uncond_rows = _split_cond_rows(to.get("cond_or_uncond") or [0], B)
    read_all = ref_in_uncond or len(uncond_rows) == 0
    if not read_all and len(cond_rows) == 0:
        # Pure negative call when fidelity=1.0 -> 100% stock base model!
        return _stock(block, x, mod, pe, to, ref, ref_kv, kv_out, mask)

    rows_arg = None if read_all else cond_rows
    img_tok = slice(0, hw)

    y = MM.modulate(x, block.norm1, mod, 0, ref)
    if block.fused_qkv:
        qkv = block.proj["qkv"](y)
        if lo:
            D = qkv.shape[-1] // 3
            for t in ("q", "k", "v"):
                qkv = add_delta(qkv, y, lo.get(t), rows=rows_arg, tokens=img_tok, feat=fused_slice(t, D))
        q, k, v = qkv.chunk(3, dim=-1)
    else:
        q = add_delta(block.proj["q"](y), y, lo.get("q"), rows=rows_arg, tokens=img_tok)
        k = add_delta(block.proj["k"](y), y, lo.get("k"), rows=rows_arg, tokens=img_tok)
        v = add_delta(block.proj["v"](y), y, lo.get("v"), rows=rows_arg, tokens=img_tok)
    del y

    if read_all:
        kv_i = cache.layer_kv(i, B)
        out = MM.attention(q, k, v, block.q_norm, block.k_norm, pe, block.num_heads, block.comfy_attention, to, kv_i, kv_out, mask)
    else:
        # Mixed cond + uncond batch with ref_in_uncond=False: uncond runs pure self-attn, cond reads ref_kv
        out = MM.attention(q, k, v, block.q_norm, block.k_norm, pe, block.num_heads, block.comfy_attention, to, None, kv_out, mask)
        c_idx = torch.as_tensor(cond_rows, dtype=torch.long, device=x.device)
        kv_c = cache.layer_kv(i, len(cond_rows))
        mask_c = mask.index_select(0, c_idx) if (mask is not None and mask.shape[0] == B) else mask
        out_c = MM.attention(
            q.index_select(0, c_idx),
            k.index_select(0, c_idx),
            v.index_select(0, c_idx),
            block.q_norm,
            block.k_norm,
            pe,
            block.num_heads,
            block.comfy_attention,
            to,
            kv_c,
            None,
            mask_c,
        )
        out = out.clone()
        out.index_copy_(0, c_idx, out_c)
    del q, k, v

    o = block.proj["o"](out)
    if lo:
        o = add_delta(o, out, lo.get("o"), rows=rows_arg, tokens=img_tok)
    x = MM.residual(x, o, mod, 2, ref)
    del out, o

    # FFN: 100% untouched native base / DMD2 INT8 ConvRot fused `situ` fast-path!
    y = MM.modulate(x, block.norm2, mod, 3, ref)
    y = block.proj["ffn_up_gate"](y)
    return MM.residual(x, cops.linear_input_act(block.proj["ffn_down"], y, "situ"), mod, 5, ref)


class AsymDualReader:
    def __init__(
        self,
        adapter: AsymDualAdapter,
        ref_latent: torch.Tensor,
        strength: float = 1.0,
        uncond_scale: float = 1.0,
        ref_end: float = 1.0,
        cache_enabled: bool = True,
        sampling=None,
        base_model=None,
    ):
        self.adapter = adapter
        self.ref_latent = ref_latent.detach().to("cpu")
        self.strength = float(strength)
        # uncond_scale > 0 (i.e. fidelity < 1.0) -> both cond and uncond read ref (Anima Ref Fast default);
        # uncond_scale == 0 (fidelity == 1.0) -> only cond reads ref (CFG amplifies reference too).
        self.ref_in_uncond = float(uncond_scale) > 0.0
        self.ref_end = min(1.0, max(0.0, float(ref_end)))
        self.cache_enabled = bool(cache_enabled)
        self.sampling = sampling
        self._base = None if base_model is None else weakref.ref(base_model)
        t = self.ref_latent.float().contiguous()
        self.ref_digest = hashlib.sha1(t.numpy().tobytes() + str(tuple(t.shape)).encode()).hexdigest()

    def _weights_uuid(self):
        base = self._base() if self._base is not None else None
        return getattr(base, "current_weight_patches_uuid", None)

    def _get_or_encode_cache(self, dm, device, dtype, transformer_options) -> AsymDualCache:
        key = ("dual", self.adapter.token, self.ref_digest, _model_token(dm), self._weights_uuid(), str(device), dtype)
        cache: Optional[AsymDualCache] = STORE.get(key) if self.cache_enabled else None
        if cache is None:
            t0 = time.perf_counter()
            ref_layers, role = self.adapter.ref_on(device, dtype)
            ops = _comfy_ops()
            to_enc = {k: v for k, v in (transformer_options or {}).items() if k not in _DROP_FOR_ENCODE}
            to_enc[DUAL_ENC_KEY] = {"layers": ref_layers, "ops": ops}
            hook = None
            if role is not None:
                def add_role(module, args, out):
                    return out + role.to(device=out.device, dtype=out.dtype)
                hook = dm.time_embedding.register_forward_hook(add_role)
            ref = self.ref_latent.to(device=device, dtype=dtype)
            try:
                with torch.no_grad():
                    kv = dm.preprocess_refs([ref], to_enc)
            finally:
                if hook is not None:
                    hook.remove()
            rH, rW = int(ref.shape[-2]), int(ref.shape[-1])
            heads = dm.layers[0].num_heads
            cache = AsymDualCache(kv, (rH, rW), heads, dm.rope_axes_dim, r_kbias=self.adapter.r_kbias)
            if self.cache_enabled:
                STORE.put(key, cache)
            mb = kv.numel() * kv.element_size() / 2**20
            log.info(
                "[MOSS Ref Fast v2] %s: ref K/V encoded (%dx%d tokens) in %.2fs (%.0f MB)",
                self.adapter.name,
                rW,
                rH,
                time.perf_counter() - t0,
                mb,
            )
        cache.apply_kbias_strength(self.strength)
        return cache

    def wrapper(self, executor, x, timestep, context, transformer_options={}, **kwargs):
        if self.strength == 0.0 or self.ref_end <= 0.0:
            return executor(x, timestep, context, transformer_options, **kwargs)
        if self.ref_end < 1.0 and self.sampling is not None and not _in_window(self.sampling, timestep, self.ref_end):
            return executor(x, timestep, context, transformer_options, **kwargs)

        cu = list((transformer_options or {}).get("cond_or_uncond") or [0])
        if 0 not in cu and not self.ref_in_uncond:
            return executor(x, timestep, context, transformer_options, **kwargs)

        dm = executor.class_obj
        install(dm)
        cache = self._get_or_encode_cache(dm, x.device, x.dtype, transformer_options)

        _, _, H, W = x.shape
        text_len = int(context.shape[1])
        h_shift = 0.5 * float(H + cache.ref_h) + self.adapter.h_gap
        cache.rotate_to(f_shift=float(text_len), h_shift=h_shift)

        tgt_layers = self.adapter.tgt_on(x.device, x.dtype, self.strength)
        to = dict(transformer_options or {})
        to[DUAL_RUN_KEY] = {
            "layers": tgt_layers,
            "ops": _comfy_ops(),
            "cache": cache,
            "hw": int(H * W),
            "ref_in_uncond": self.ref_in_uncond,
        }
        # Note: we do NOT pass `ref_kv` into `executor(...)` so `MOSSImage._forward` keeps native
        # T2I `f_offset = 0` (text at 0..L-1, target image at f=L), matching training 100%!
        return executor(x, timestep, context, to, **kwargs)

    def patch(self, model_patcher):
        m = model_patcher.clone()
        if self._base is None:
            self._base = weakref.ref(m.model)
        install(m.model.diffusion_model)
        if m.wrappers.get(WRAPPER_TYPE, {}).get(WRAPPER_KEY):
            m.remove_wrappers_with_key(WRAPPER_TYPE, WRAPPER_KEY)
        m.add_wrapper_with_key(WRAPPER_TYPE, WRAPPER_KEY, self.wrapper)
        w = m.wrappers[WRAPPER_TYPE]
        m.wrappers[WRAPPER_TYPE] = {WRAPPER_KEY: w.pop(WRAPPER_KEY), **w}
        return m


# =====================================================================================
# 2. Legacy Single-LoRA `asym` (`moss_ref_adapter_*`) — kept for backward compatibility
# =====================================================================================


class AsymAdapter:
    """Loads legacy single-LoRA `moss_ref_adapter` (`arch="asym"`) safetensors."""

    def __init__(self, path: str):
        self.path = path
        self.name = os.path.basename(path)
        self.entries: Dict[int, Dict[str, tuple[torch.Tensor, torch.Tensor, float]]] = {}
        self.meta: dict = {}
        with safe_open(path, "pt") as f:
            raw_meta = (f.metadata() or {}).get("moss_ref_adapter")
            if raw_meta:
                try:
                    self.meta = json.loads(raw_meta)
                except Exception:
                    pass
            keys = set(f.keys())
            for k in sorted(keys):
                if k.endswith(".lora_A.weight"):
                    base = k[: -len(".lora_A.weight")]
                    kb = f"{base}.lora_B.weight"
                    ka_alpha = f"{base}.alpha"
                elif k.endswith(".lora_down.weight"):
                    base = k[: -len(".lora_down.weight")]
                    kb = f"{base}.lora_up.weight"
                    ka_alpha = f"{base}.alpha"
                else:
                    continue
                if kb not in keys:
                    continue
                short = _strip_prefix(base)
                parts = short.split(".")
                if len(parts) < 4 or parts[0] != "layers" or parts[2] != "proj":
                    continue
                li = int(parts[1])
                target = parts[3]
                if target not in REF_TARGETS:
                    continue
                A_w = f.get_tensor(k).clone()
                B_w = f.get_tensor(kb).clone()
                rank = int(A_w.shape[0])
                alpha = float(f.get_tensor(ka_alpha)) if ka_alpha in keys else float(self.meta.get("alpha", rank))
                scale = alpha / max(1, rank)
                self.entries.setdefault(li, {})[target] = (A_w, B_w, scale)
        if not self.entries:
            raise ValueError(f"[MOSS Ref Asym] no matching LoRA weights in {path}")
        stat = os.stat(path)
        self.token = hashlib.sha1(f"{os.path.realpath(path)}|{stat.st_mtime_ns}|{stat.st_size}".encode()).hexdigest()
        self._device = None

    def on(self, device, dtype, strength: float = 1.0) -> List[Dict[str, Delta]]:
        key = (str(device), dtype, float(strength))
        if self._device is None or self._device[0] != key:
            max_l = max(self.entries.keys()) + 1
            layers: List[Dict[str, Delta]] = [{} for _ in range(max_l)]
            for li, td in self.entries.items():
                for t, (A_w, B_w, sc) in td.items():
                    layers[li][t] = Delta(A_w.to(device=device, dtype=dtype), B_w.to(device=device, dtype=dtype), sc * float(strength))
            self._device = (key, layers)
        return self._device[1]


class AsymReader:
    def __init__(
        self,
        adapter: AsymAdapter,
        ref_latent: torch.Tensor,
        strength: float = 1.0,
        uncond_scale: float = 1.0,
        ref_end: float = 1.0,
        cache_enabled: bool = True,
        sampling=None,
        base_model=None,
    ):
        self.adapter = adapter
        self.ref_latent = ref_latent.detach().to("cpu")
        self.strength = float(strength)
        self.uncond_scale = min(1.0, max(0.0, float(uncond_scale)))
        self.ref_end = min(1.0, max(0.0, float(ref_end)))
        self.cache_enabled = bool(cache_enabled)
        self.sampling = sampling
        self._base = None if base_model is None else weakref.ref(base_model)
        t = self.ref_latent.float().contiguous()
        self.ref_digest = hashlib.sha1(t.numpy().tobytes() + str(tuple(t.shape)).encode()).hexdigest()

    def _weights_uuid(self):
        base = self._base() if self._base is not None else None
        return getattr(base, "current_weight_patches_uuid", None)

    def wrapper(self, executor, x, timestep, context, transformer_options={}, **kwargs):
        if self.strength == 0.0 or self.ref_end <= 0.0:
            return executor(x, timestep, context, transformer_options, **kwargs)
        if self.ref_end < 1.0 and self.sampling is not None and not _in_window(self.sampling, timestep, self.ref_end):
            return executor(x, timestep, context, transformer_options, **kwargs)
        dm = executor.class_obj
        install(dm)
        layers = self.adapter.on(x.device, x.dtype, self.strength)
        ops = _comfy_ops()
        key = ("legacy", self.adapter.token, self.strength, self.ref_digest, _model_token(dm), self._weights_uuid(), str(x.device), x.dtype)
        kv = STORE.get(key) if self.cache_enabled else None
        if kv is None:
            t0 = time.perf_counter()
            to_enc = {k: v for k, v in (transformer_options or {}).items() if k not in _DROP_FOR_ENCODE}
            to_enc[LEGACY_ENC_KEY] = {"layers": layers, "ops": ops}
            ref = self.ref_latent.to(device=x.device, dtype=x.dtype)
            with torch.no_grad():
                kv = dm.preprocess_refs([ref], to_enc)
            if self.cache_enabled:
                STORE.put(key, kv)
            mb = kv.numel() * kv.element_size() / 2**20
            log.info("[MOSS Ref Fast / legacy-asym] %s: ref K/V encoded in %.2fs (%.0f MB)", self.adapter.name, time.perf_counter() - t0, mb)
        to = dict(transformer_options or {})
        to[LEGACY_RUN_KEY] = {"layers": layers, "ops": ops}
        return executor(x, timestep, context, to, ref_kv=kv, **kwargs)

    def patch(self, model_patcher):
        m = model_patcher.clone()
        if self._base is None:
            self._base = weakref.ref(m.model)
        install(m.model.diffusion_model)
        if m.wrappers.get(WRAPPER_TYPE, {}).get(WRAPPER_KEY):
            m.remove_wrappers_with_key(WRAPPER_TYPE, WRAPPER_KEY)
        m.add_wrapper_with_key(WRAPPER_TYPE, WRAPPER_KEY, self.wrapper)
        w = m.wrappers[WRAPPER_TYPE]
        m.wrappers[WRAPPER_TYPE] = {WRAPPER_KEY: w.pop(WRAPPER_KEY), **w}
        return m


# =====================================================================================
# Unified Block Dispatcher
# =====================================================================================


def _patched_forward(self, x, mod, pe, transformer_options={}, ref=None, ref_kv=None, kv_out=None, mask=None):
    to = transformer_options
    if to:
        dual_enc = to.get(DUAL_ENC_KEY)
        if dual_enc is not None:
            return _dual_encode_forward(self, dual_enc, x, mod, pe, to, ref, ref_kv, kv_out, mask)
        dual_run = to.get(DUAL_RUN_KEY)
        if dual_run is not None:
            return _dual_run_forward(self, dual_run, x, mod, pe, to, ref, ref_kv, kv_out, mask)
        leg_ctx = to.get(LEGACY_ENC_KEY) or to.get(LEGACY_RUN_KEY)
        if leg_ctx is not None:
            return _dual_encode_forward(self, leg_ctx, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    return _stock(self, x, mod, pe, to, ref, ref_kv, kv_out, mask)
