"""Fast TA runtime for MOSS-Image combining SnapRefMoss accuracy + AnimaRefFast speed.

Key advantages:
  * Additive isolated softmax over reference K/V only (base model untouched at lam=0).
  * FFN (ffn_up_gate & ffn_down) is completely untouched during denoising so INT8
    ConvRot fused `situ` kernel runs at 100% speed (no `comfy_force_forward` slowdown).
  * Exact f-axis RoPE rotation keeps native text (f=0..L-1) and image (f=L) positions.
  * Optional `ref_end < 1.0` drops reference read + draw LoRA in tail steps.
  * Fused `ck.rms_rope_split_half1` kernel for `q_t`.
  * Single-entry content-keyed K/V cache across runs, hooked to ComfyUI memory release.
"""
from __future__ import annotations

import hashlib
import logging
import math
import time
import types
import uuid
import weakref
from typing import List, Optional, Sequence

import torch

from . import attn as A
from .lora import add_delta, fused_slice

ENC_KEY = "moss_ref_fast_encode"
RUN_KEY = "moss_ref_fast_run"
WRAPPER_KEY = "moss_ref_fast"
WRAPPER_TYPE = "diffusion_model"
_DROP_FOR_ENCODE = (RUN_KEY, ENC_KEY, "cond_or_uncond", "uuids", "optimized_attention_override", "patches_replace")
log = logging.getLogger("moss_ref_fast")


class ComfyOps:
    name = "comfy"

    def __init__(self):
        import comfy.ldm.moss_image.model as MM
        import comfy.model_management as mm
        import comfy.ops as cops
        import comfy.quant_ops as qops

        self.MM = MM
        self.mm = mm
        self.cops = cops
        self.ck = getattr(qops, "ck", None)
        self.q_rope_kernel = hasattr(self.ck, "rms_rope_split_half1")

    def modulate(self, x, norm, mod, i):
        return self.MM.modulate(x, norm, mod, i, None)

    def residual(self, x, y, mod, i):
        return self.MM.residual(x, y, mod, i, None)

    def attention(self, block, q, k, v, pe, transformer_options, ref_kv=None, kv_out=None, mask=None):
        return self.MM.attention(
            q, k, v, block.q_norm, block.k_norm, pe, block.num_heads,
            block.comfy_attention, transformer_options, ref_kv, kv_out, mask,
        )

    def norm_rope_q(self, block, q, pe):
        B, N, _ = q.shape
        q = q.view(B, N, block.num_heads, -1)
        if self.q_rope_kernel and not self.mm.in_training:
            scale, _, stream = self.cops.cast_bias_weight(block.q_norm, q, offloadable=True)
            try:
                return self.ck.rms_rope_split_half1(q, pe, scale, block.q_norm.eps)
            except (RuntimeError, AttributeError, TypeError, ValueError, AssertionError, NotImplementedError) as e:
                self.q_rope_kernel = False
                log.info("[MOSS Ref Fast] fused q-rope unavailable (%s); falling back", e)
            finally:
                self.cops.uncast_bias_weight(block.q_norm, scale, None, stream)
        return self.MM.rope_split_half(block.q_norm(q), pe)

    def situ(self, y):
        f = getattr(self.cops, "INPUT_ACT_EAGER", {}).get("situ")
        if f is not None:
            return f(y)
        hidden, gate = y.chunk(2, dim=-1)
        return self.MM.situ(hidden, gate)

    def linear_input_act(self, linear, y, act):
        return self.cops.linear_input_act(linear, y, act)


class RowSel:
    def __init__(self, idx: Sequence[int], B: int):
        self.idx = [int(i) for i in idx]
        self.n, self.B = len(self.idx), B
        self.all = self.idx == list(range(B))
        contiguous = self.n > 0 and self.idx == list(range(self.idx[0], self.idx[0] + self.n))
        self.slice = slice(self.idx[0], self.idx[0] + self.n) if contiguous else None

    def take(self, t: torch.Tensor) -> torch.Tensor:
        if self.all:
            return t
        if self.slice is not None:
            return t[self.slice]
        return t.index_select(0, torch.tensor(self.idx, dtype=torch.long, device=t.device))

    @property
    def rows_arg(self):
        return None if self.all else (self.slice if self.slice is not None else self.idx)


def split_rows(cond_or_uncond: Sequence[int], B: int):
    cu = list(cond_or_uncond)
    if not cu or B % len(cu):
        raise RuntimeError(f"MOSS Ref Fast: batch {B} does not split into cond/uncond {cu}")
    per = B // len(cu)
    cond = [j * per + r for j, c in enumerate(cu) if c == 0 for r in range(per)]
    other = [j * per + r for j, c in enumerate(cu) if c != 0 for r in range(per)]
    return cond, other


class RefCache:
    """Stores post-RoPE reference K/V computed at f=0 and rotates f-axis pairs in place from saved f=0 copy."""

    def __init__(self, kv: torch.Tensor, sizes: Sequence[int], heads: int, axes_dim: Sequence[int], theta: float = 10000.0):
        self.kv = kv
        self.sizes = [int(n) for n in sizes]
        self.heads = int(heads)
        self.axes_dim = tuple(int(d) for d in axes_dim)
        self.theta = float(theta)
        self.total = int(kv.shape[3])
        self.f_shift = 0.0
        head_dim = kv.shape[-1] // self.heads
        self.P = head_dim // 2
        omega, _ = A.pair_frequencies(self.axes_dim, self.theta)
        self.f_pairs = A.axis_pairs(self.axes_dim, 1)
        self.omega_f = omega[self.f_pairs]
        self._f0 = None

    def _halves(self):
        k = self.kv[:, :, 0].unflatten(-1, (self.heads, 2 * self.P))
        fp = self.f_pairs
        return k[..., fp], k[..., self.P + fp.start : self.P + fp.stop]

    def rotate_to(self, f_shift: float) -> None:
        f_shift = float(f_shift)
        if f_shift == self.f_shift or self.total == 0:
            return
        a, b = self._halves()
        if self._f0 is None:
            self._f0 = (a.clone(), b.clone())
        a0, b0 = self._f0
        for i in range(self.kv.shape[1]):
            ra, rb = A.rotate_pairs(a0[:, i], b0[:, i], f_shift, self.omega_f)
            a[:, i] = ra.to(a.dtype)
            b[:, i] = rb.to(b.dtype)
        self.f_shift = f_shift

    def keys_values(self, i: int):
        return self.kv[:, i, 0], self.kv[:, i, 1]

    @property
    def nbytes(self) -> int:
        n = self.kv.numel() * self.kv.element_size()
        if self._f0 is not None:
            n += sum(t.numel() * t.element_size() for t in self._f0)
        return n


class Store:
    def __init__(self):
        self.key = None
        self.cache = None

    def get(self, key):
        return self.cache if self.key == key else None

    def put(self, key, cache: RefCache) -> None:
        self.key = key
        self.cache = cache

    def clear(self) -> None:
        self.key = None
        self.cache = None

    def release(self) -> None:
        from . import adapter as AD
        from . import asym_runtime as AR
        self.clear()
        AR.STORE.clear()
        AD.release_all()


STORE = Store()


def model_token(dm) -> str:
    token = dm.__dict__.get("_moss_ref_fast_token")
    if token is None:
        token = uuid.uuid4().hex
        dm._moss_ref_fast_token = token
    return token


def install(dm) -> int:
    n = 0
    for i, block in enumerate(dm.layers):
        if block.__dict__.get("_mrf_installed"):
            block._mrf_index = i
            continue
        block._mrf_prev = block.__dict__.get("forward")
        block._mrf_index = i
        block.forward = types.MethodType(_patched_forward, block)
        block._mrf_installed = True
        n += 1
    return n


def _stock(block, x, mod, pe, to, ref, ref_kv, kv_out, mask):
    prev = block.__dict__.get("_mrf_prev")
    if prev is not None:
        return prev(x, mod, pe, to, ref, ref_kv, kv_out, mask)
    return type(block).forward(block, x, mod, pe, to, ref, ref_kv, kv_out, mask)


def _patched_forward(self, x, mod, pe, transformer_options={}, ref=None, ref_kv=None, kv_out=None, mask=None):
    to = transformer_options
    enc = to.get(ENC_KEY) if to else None
    if enc is not None:
        return _encode_forward(self, enc, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    run = to.get(RUN_KEY) if to else None
    if run is None:
        return _stock(self, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    rows = run.rows(x.shape[0], to)
    if rows is None:
        return _stock(self, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    if ref is not None or ref_kv is not None or kv_out is not None:
        return _stock(self, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    return _read_forward(self, run, rows, x, mod, pe, to, mask)


def _project_qkv(block, y):
    if block.fused_qkv:
        return block.proj["qkv"](y).chunk(3, dim=-1)
    return block.proj["q"](y), block.proj["k"](y), block.proj["v"](y)


def _encode_forward(block, enc, x, mod, pe, to, ref, ref_kv, kv_out, mask):
    lo = enc.bank.layer(block._mrf_index)
    if not lo:
        return _stock(block, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    ops = enc.ops
    y = ops.modulate(x, block.norm1, mod, 0)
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
    out = ops.attention(block, q, k, v, pe, to, ref_kv, kv_out, mask)
    del q, k, v
    x = ops.residual(x, add_delta(block.proj["o"](out), out, lo.get("o")), mod, 2)
    del out
    y = ops.modulate(x, block.norm2, mod, 3)
    u = add_delta(block.proj["ffn_up_gate"](y), y, lo.get("ffn_up_gate"))
    del y
    act = ops.situ(u) if lo.get("ffn_down") is not None else None
    f = add_delta(ops.linear_input_act(block.proj["ffn_down"], u, "situ"), act, lo.get("ffn_down"))
    return ops.residual(x, f, mod, 5)


def _add_rows(out: torch.Tensor, r: torch.Tensor, rows: RowSel, tokens: slice) -> torch.Tensor:
    r = r.to(out.dtype)
    if rows.all:
        out[:, tokens] += r
    elif rows.slice is not None:
        out[rows.slice, tokens] += r
    else:
        idx = torch.tensor(rows.idx, dtype=torch.long, device=out.device)
        sub = out.index_select(0, idx)
        sub[:, tokens] += r
        out.index_copy_(0, idx, sub)
    return out


def _ref_heads(t: torch.Tensor, heads: int, B: int) -> torch.Tensor:
    h = t.reshape(t.shape[0], t.shape[1], heads, -1).transpose(1, 2)
    return h if B == h.shape[0] else h.expand(B, -1, -1, -1).contiguous()


def _read_forward(block, run, rows, x, mod, pe, to, mask):
    C, row_scale = rows
    ops = run.ops
    i = block._mrf_index
    H = block.num_heads
    HW = run.hw
    img = slice(0, HW)
    draw = run.draw.layer(i)

    y = ops.modulate(x, block.norm1, mod, 0)
    q, k, v = _project_qkv(block, y)
    q_t = add_delta(C.take(q)[:, :HW].clone(), C.take(y)[:, :HW], draw.get("q"))
    del y
    out = ops.attention(block, q, k, v, pe, to, mask=mask)
    del q, k, v
    k_r, v_r = run.cache.keys_values(i)
    q_th = ops.norm_rope_q(block, q_t, pe[:, :HW]).transpose(1, 2)
    r = A.read_additive(q_th, _ref_heads(k_r, H, C.n), _ref_heads(v_r, H, C.n), run.lam[i], bias=run.bias)
    if row_scale is not None:
        r = r * row_scale.to(device=r.device, dtype=r.dtype).reshape(-1, 1, 1, 1)
    r = A.heads_merge(r)
    o = block.proj["o"](_add_rows(out, r, C, img))
    o = add_delta(o, r, draw.get("o"), rows=C.rows_arg, tokens=img, x_selected=True)
    del out, r
    x = ops.residual(x, o, mod, 2)
    del o
    # FFN is completely untouched -> fused INT8 ConvRot `situ` kernel runs at full speed!
    y = ops.modulate(x, block.norm2, mod, 3)
    y = block.proj["ffn_up_gate"](y)
    return ops.residual(x, ops.linear_input_act(block.proj["ffn_down"], y, "situ"), mod, 5)


class _Encode:
    __slots__ = ("bank", "ops")

    def __init__(self, bank, ops):
        self.bank = bank
        self.ops = ops


class _Run:
    __slots__ = ("ops", "cache", "draw", "lam", "bias", "hw", "uncond_scale", "_rows")

    def __init__(self, ops, cache, draw, lam, bias, hw, uncond_scale):
        self.ops = ops
        self.cache = cache
        self.draw = draw
        self.lam = lam
        self.bias = bias
        self.hw = hw
        self.uncond_scale = uncond_scale
        self._rows = {}

    def rows(self, B: int, to):
        cu = tuple(to.get("cond_or_uncond") or (0,))
        key = (B, cu)
        if key not in self._rows:
            cond, other = split_rows(cu, B)
            scale = None
            if self.uncond_scale > 0.0 and other:
                scale = torch.ones(B, dtype=torch.float32)
                scale[other] = self.uncond_scale
                cond = list(range(B))
            self._rows[key] = (RowSel(cond, B), scale) if cond else None
        return self._rows[key]


class Reference:
    __slots__ = ("latent", "keep", "weight", "note")

    def __init__(self, latent: torch.Tensor, keep: Optional[torch.Tensor] = None, weight: float = 1.0, note: str = ""):
        self.latent = latent.detach().to("cpu")
        self.keep = None if keep is None else torch.as_tensor(keep, dtype=torch.long).reshape(-1).cpu()
        self.weight = float(weight)
        self.note = note

    def digest(self, h) -> None:
        t = self.latent.float().contiguous()
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
        h.update(b"all" if self.keep is None else self.keep.numpy().tobytes())


def _in_window(model_sampling, sigma, end: float) -> bool:
    if end >= 1.0:
        return True
    if end <= 0.0:
        return False
    s = float(sigma.flatten()[0])
    return s >= model_sampling.percent_to_sigma(end) - 1e-5


class Reader:
    def __init__(
        self,
        adapter,
        refs: Sequence[Reference],
        strength: float = 1.0,
        uncond_scale: float = 0.0,
        ref_end: float = 1.0,
        cache_enabled: bool = True,
        sampling=None,
        base_model=None,
    ):
        self.adapter_path = adapter.path
        self.refs: List[Reference] = [r for r in refs if r.weight > 0.0]
        self.strength = float(strength)
        self.uncond_scale = min(1.0, max(0.0, float(uncond_scale)))
        self.ref_end = min(1.0, max(0.0, float(ref_end)))
        self.cache_enabled = bool(cache_enabled)
        self.sampling = sampling
        self._base = None if base_model is None else weakref.ref(base_model)
        h = hashlib.sha1()
        for r in self.refs:
            r.digest(h)
        self.digest = h.hexdigest()
        self._lam = None

    @property
    def adapter(self):
        from . import adapter as AD
        return AD.load(self.adapter_path)

    @property
    def active(self) -> bool:
        return bool(self.refs) and self.strength != 0.0 and self.ref_end > 0.0

    def _weights_uuid(self):
        base = self._base() if self._base is not None else None
        return getattr(base, "current_weight_patches_uuid", None)

    def _lam_on(self, device) -> torch.Tensor:
        if self._lam is None or self._lam.device != device:
            lam = self.adapter.lam.to(device)
            self._lam = lam if self.strength == 1.0 else lam * self.strength
        return self._lam

    def _bias(self, cache: RefCache) -> Optional[torch.Tensor]:
        ws = [r.weight for r, n in zip(self.refs, cache.sizes) if n > 0]
        if not ws or all(w == ws[0] for w in ws):
            return None
        return torch.cat([
            torch.full((n,), math.log(r.weight), dtype=torch.float32)
            for r, n in zip(self.refs, cache.sizes)
            if n > 0
        ])

    def encode(self, dm, device, dtype, transformer_options=None) -> RefCache:
        read_bank, _draw, role = self.adapter.on(device, dtype)
        to = {k: v for k, v in (transformer_options or {}).items() if k not in _DROP_FOR_ENCODE}
        to[ENC_KEY] = _Encode(read_bank, _comfy_ops())
        hook = None
        if role is not None:
            def add_role(module, args, out):
                return out + role.to(device=out.device, dtype=out.dtype)
            hook = dm.time_embedding.register_forward_hook(add_role)
        parts = []
        try:
            for r in self.refs:
                part = dm.preprocess_refs([r.latent.to(device=device, dtype=dtype)], to)
                if r.keep is not None:
                    part = part.index_select(3, r.keep.to(part.device))
                parts.append(part)
        finally:
            if hook is not None:
                hook.remove()
        kv = parts[0] if len(parts) == 1 else torch.cat(parts, dim=3)
        heads = dm.layers[0].num_heads
        axes = tuple(getattr(dm, "rope_axes_dim", None) or [kv.shape[-1] // heads // 4] * 4)
        return RefCache(kv, [p.shape[3] for p in parts], heads, axes)

    def cache_for(self, dm, x, transformer_options=None) -> RefCache:
        key = (self.adapter.token, self.digest, model_token(dm), self._weights_uuid(), str(x.device), x.dtype)
        cache = STORE.get(key) if self.cache_enabled else None
        if cache is None:
            STORE.clear()
            from . import adapter as AD
            AD.release_all(except_token=self.adapter.token)
            t0 = time.perf_counter()
            cache = self.encode(dm, x.device, x.dtype, transformer_options)
            if self.cache_enabled:
                STORE.put(key, cache)
            log.info(
                "[MOSS Ref Fast] %s: %d ref(s) encoded in %.2fs, %s keys, %.0f MB",
                self.adapter.name,
                len(self.refs),
                time.perf_counter() - t0,
                "+".join(str(n) for n in cache.sizes),
                cache.nbytes / 2**20,
            )
        return cache

    def wrapper(self, executor, x, timestep, context, transformer_options={}, **kwargs):
        cu = list(transformer_options.get("cond_or_uncond") or [0])
        if not self.active or (0 not in cu and self.uncond_scale <= 0.0):
            return executor(x, timestep, context, transformer_options, **kwargs)
        if self.ref_end < 1.0 and self.sampling is not None and not _in_window(self.sampling, timestep, self.ref_end):
            return executor(x, timestep, context, transformer_options, **kwargs)
        dm = executor.class_obj
        install(dm)
        cache = self.cache_for(dm, x, transformer_options)
        if cache.total == 0:
            return executor(x, timestep, context, transformer_options, **kwargs)
        cache.rotate_to(float(context.shape[1]))
        _read, draw, _role = self.adapter.on(x.device, x.dtype)
        run = _Run(_comfy_ops(), cache, draw, self._lam_on(x.device), self._bias(cache), x.shape[-2] * x.shape[-1], self.uncond_scale)
        to = dict(transformer_options)
        to[RUN_KEY] = run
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


_OPS = None


def _comfy_ops():
    global _OPS
    if _OPS is None:
        _OPS = ComfyOps()
    return _OPS


def hook_memory_release() -> bool:
    try:
        import comfy.model_management as mm
    except ImportError:
        return False
    for name in ("unload_all_models", "soft_empty_cache"):
        orig = getattr(mm, name, None)
        if orig is None or getattr(orig, "_moss_ref_fast_hooked", False):
            continue

        def wrapped(*a, _orig=orig, _name=name, **k):
            if _name == "unload_all_models" or k.get("force") or (a and a[0]):
                STORE.release()
            return _orig(*a, **k)

        wrapped._moss_ref_fast_hooked = True
        setattr(mm, name, wrapped)
    return True
