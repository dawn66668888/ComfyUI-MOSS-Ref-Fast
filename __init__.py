"""ComfyUI MOSS Ref Fast — TA additive reference adapter + fast sampling path.

Combines SnapRefMoss's TA architecture (split read/draw LoRAs, per-head `lam` gate,
`role` vector, exact f-axis RoPE rotation, zero FFN overhead during denoising) with
AnimaRefFast's speed path (single-node workflow, configurable ref_megapixels, ref_end
tail drop, cross-run K/V cache, fidelity without extra CFG branch).
"""
from __future__ import annotations

import logging
import os

import numpy as np
import torch

import folder_paths

from .core import adapter as AD
from .core import asym_runtime as AR
from .core import imaging as IM
from .core import runtime as RT

FOLDER = "snapref_moss"
MAX_REFERENCES = 4
log = logging.getLogger("moss_ref_fast")

_ADAPTER_DIR = os.path.join(folder_paths.models_dir, FOLDER)
if FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths[FOLDER] = ([_ADAPTER_DIR], {".safetensors"})
os.makedirs(_ADAPTER_DIR, exist_ok=True)
RT.hook_memory_release()


def _adapter_files() -> list[str]:
    names = []
    try:
        loras = folder_paths.get_filename_list("loras")
    except Exception:
        loras = []
    # Put moss_asym / moss_ref_adapter LoRAs first
    names += [
        "loras/" + n
        for n in sorted(loras, reverse=True)
        if ("moss" in n.lower() and ("asym" in n.lower() or "ref" in n.lower() or "snapref" in n.lower()))
    ]
    names += sorted(folder_paths.get_filename_list(FOLDER), reverse=True)
    return names or ["put_adapter_in_models_snapref_moss"]


def _adapter_path(name: str) -> str:
    if name.startswith("loras/"):
        path = folder_paths.get_full_path("loras", name[len("loras/"):])
    else:
        path = folder_paths.get_full_path(FOLDER, name)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"[MOSS Ref Fast] adapter not found: {name}")
    return path


def _prepare_ref(model, vae, dm, image: torch.Tensor, mask, weight: float, ref_megapixels: float, label: str) -> RT.Reference:
    max_pixels = int(round(float(ref_megapixels) * 1024 * 1024))
    rgb = IM.image_to_pil(image[0].detach().float().cpu().numpy())
    alpha, note = IM.alpha_from_mask(None if mask is None else mask.detach().float().cpu().numpy(), rgb.size)
    if note:
        log.warning("[MOSS Ref Fast] %s: %s", label, note)
    if alpha is not None:
        rgb = IM.whiten_transparent(rgb, alpha)
    ref_img, geom = IM.fit_ref(rgb, max_pixels=max_pixels)
    grid = IM.grid(*ref_img.size)
    keep = None
    if alpha is not None:
        fg_px = IM.fit_mask(alpha, (geom[0], geom[1]), tuple(geom[2:]))
        k = np.flatnonzero(IM.token_mask_from_pixels(fg_px, IM.MASK_THRESHOLD))
        if len(k):
            keep = torch.from_numpy(k)
    img_t = torch.from_numpy(IM.pixels(ref_img))[None]
    raw = vae.encode(img_t[:, :, :, :3])
    if raw.ndim == 5 and raw.shape[2] == 1:
        raw = raw.squeeze(2)
    try:
        latent = model.get_model_object("process_latent_in")(raw)
    except Exception:
        latent = model.model.process_latent_in(raw)
    total = grid[0] * grid[1]
    info = f"{label} {ref_img.size[0]}x{ref_img.size[1]} ({total if keep is None else len(keep)}/{total} keys)"
    return RT.Reference(latent, keep=keep, weight=weight, note=info)


class MOSSRefFast:
    """Fast TA reference adapter for MOSS-Image (Base & SFT, INT8 & BF16, fused & unfused QKV)."""

    @classmethod
    def INPUT_TYPES(cls):
        opt = {
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            "fidelity": (
                "FLOAT",
                {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "1.0 = full reference adherence (only positive CFG branch reads). Lower gives the prompt more freedom.",
                },
            ),
            "ref_end": (
                "FLOAT",
                {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Step fraction to keep reference active. <1.0 drops ref K/V & draw LoRA in tail steps for speed and sharper native detail.",
                },
            ),
            "ref_megapixels": (
                "FLOAT",
                {
                    "default": 0.5,
                    "min": 0.15,
                    "max": 1.5,
                    "step": 0.05,
                    "tooltip": "Max reference area in megapixels (aspect preserved, snap16).",
                },
            ),
            "cache_ref_kv": (
                "BOOLEAN",
                {"default": True, "tooltip": "Cache reference K/V in VRAM across Queue runs."},
            ),
        }
        for i in range(2, MAX_REFERENCES + 1):
            opt[f"image_{i}"] = ("IMAGE",)
        for i in range(1, MAX_REFERENCES + 1):
            opt[f"mask_{i}"] = ("MASK",)
        for i in range(1, MAX_REFERENCES + 1):
            opt[f"weight_{i}"] = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05})
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "image_1": ("IMAGE",),
                "adapter": (_adapter_files(),),
            },
            "optional": opt,
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "MOSS Ref Fast"
    DESCRIPTION = (
        "Fast TA reference adapter for MOSS-Image (Base & SFT). "
        "Zero FFN overhead during denoising (keeps INT8 fused situ fast), exact f-axis RoPE rotation, "
        "ref_end tail drop, multi-reference, and cross-run K/V caching."
    )

    def apply(
        self,
        model,
        vae,
        image_1,
        adapter,
        strength=1.0,
        fidelity=1.0,
        ref_end=1.0,
        ref_megapixels=0.5,
        cache_ref_kv=True,
        **kw,
    ):
        if float(strength) == 0.0 or float(ref_end) <= 0.0:
            return (model,)
        path = _adapter_path(adapter)
        dm = model.model.diffusion_model
        # Auto-detect format: TA (`snapref` / `moss_ref_fast`) vs asym (`Anima Ref Fast` shared softmax)
        is_ta = False
        try:
            AD.read_meta(path)
            is_ta = True
        except Exception:
            is_ta = False

        if not is_ta:
            ref_obj = _prepare_ref(model, vae, dm, image_1, kw.get("mask_1"), 1.0, ref_megapixels, "image_1")
            if AR.is_dual_asym(path):
                ad_dual = AR.AsymDualAdapter(path)
                reader = AR.AsymDualReader(
                    ad_dual,
                    ref_obj.latent,
                    strength=float(strength),
                    uncond_scale=1.0 - min(1.0, max(0.0, float(fidelity))),
                    ref_end=float(ref_end),
                    cache_enabled=bool(cache_ref_kv),
                    sampling=model.get_model_object("model_sampling"),
                    base_model=model.model,
                )
                log.info(
                    "[MOSS Ref Fast v2 / asym_dual] %s: %s, strength=%g, fidelity=%g, ref_end=%g, ref_mp=%g",
                    ad_dual.name,
                    ref_obj.note,
                    strength,
                    fidelity,
                    ref_end,
                    ref_megapixels,
                )
                return (reader.patch(model),)

            ad_asym = AR.AsymAdapter(path)
            reader = AR.AsymReader(
                ad_asym,
                ref_obj.latent,
                strength=float(strength),
                uncond_scale=1.0 - min(1.0, max(0.0, float(fidelity))),
                ref_end=float(ref_end),
                cache_enabled=bool(cache_ref_kv),
                sampling=model.get_model_object("model_sampling"),
                base_model=model.model,
            )
            log.info(
                "[MOSS Ref Fast / legacy-asym] %s: %s, strength=%g, ref_end=%g, ref_mp=%g",
                ad_asym.name,
                ref_obj.note,
                strength,
                ref_end,
                ref_megapixels,
            )
            return (reader.patch(model),)

        ad = AD.load(path)
        refs = []
        for i in range(1, MAX_REFERENCES + 1):
            image = image_1 if i == 1 else kw.get(f"image_{i}")
            weight = float(kw.get(f"weight_{i}", 1.0))
            if image is None or weight <= 0.0:
                continue
            refs.append(
                _prepare_ref(model, vae, dm, image, kw.get(f"mask_{i}"), weight, ref_megapixels, f"image_{i}")
            )
        if not refs:
            return (model,)
        reader = RT.Reader(
            ad,
            refs,
            strength=float(strength),
            uncond_scale=1.0 - min(1.0, max(0.0, float(fidelity))),
            ref_end=float(ref_end),
            cache_enabled=bool(cache_ref_kv),
            sampling=model.get_model_object("model_sampling"),
            base_model=model.model,
        )
        log.info(
            "[MOSS Ref Fast] %s: %d ref(s) [%s], strength=%g, fidelity=%g, ref_end=%g, ref_mp=%g",
            ad.name,
            len(refs),
            "; ".join(r.note for r in refs),
            strength,
            fidelity,
            ref_end,
            ref_megapixels,
        )
        return (reader.patch(model),)


NODE_CLASS_MAPPINGS = {
    "MOSSRefFast": MOSSRefFast,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MOSSRefFast": "MOSS Ref Fast",
}
