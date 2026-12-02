"""BEN3 loader only.

The plugin exposes a single node whose output is a native `BACKGROUND_REMOVAL`
model, so masks are produced by ComfyUI's own `RemoveBackground` node and all
compositing / inverting is done with native nodes
(`InvertMask`, `JoinImageWithAlpha`, `ImageCompositeMasked`, ...).
"""

from __future__ import annotations

import logging
import os

import folder_paths

from .ben3_model import load_ben3

log = logging.getLogger("BEN3")

RESOLUTIONS = ["1024", "768", "512", "1280", "1536"]
_CACHE = {}
_CACHE_LIMIT = 2


def _model_files():
    try:
        files = folder_paths.get_filename_list("background_removal")
    except Exception:
        files = []
    if not files:
        return ["<put ben3.safetensors in models/background_removal>"]
    # that folder also holds BiRefNet / SAM / Florence checkpoints; prefer BEN3 names but
    # fall back to the full list so renamed files are still selectable
    ben3 = [f for f in files if "ben3" in os.path.basename(f).lower()]
    return sorted(ben3 or files)


def _cache_key(path, precision, resolution):
    try:
        mtime = os.path.getmtime(path)
        size = os.path.getsize(path)
    except OSError:
        mtime, size = 0, 0
    return (os.path.abspath(path), mtime, size, precision, resolution)


def _load_cached(path, precision, resolution):
    key = _cache_key(path, precision, resolution)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    for old in [k for k in _CACHE if k[0] == key[0]]:
        _CACHE.pop(old, None)
    model = load_ben3(path, dtype=precision, resolution=resolution)
    _CACHE[key] = model
    while len(_CACHE) > _CACHE_LIMIT:
        _CACHE.pop(next(iter(_CACHE)), None)
    return model


class BEN3ModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (_model_files(), {
                    "tooltip": "BEN3 checkpoint from ComfyUI/models/background_removal "
                               "(.safetensors preferred; the raw ben3.pth also loads)"}),
                "precision": (["auto", "fp16", "bf16", "fp32"], {
                    "default": "auto",
                    "tooltip": "auto = fp16 on GPU (matches the official package). "
                               "fp32 is the numerical reference, ~2x slower."}),
                "resolution": (RESOLUTIONS, {
                    "default": "1024",
                    "tooltip": "Network input size, used by RemoveBackground. 1024 is the "
                               "trained size; 512/768 are faster, 1280/1536 can keep a bit "
                               "more edge detail at higher VRAM cost."}),
            }
        }

    RETURN_TYPES = ("BACKGROUND_REMOVAL",)
    RETURN_NAMES = ("bg_model",)
    FUNCTION = "load"
    CATEGORY = "BEN3"
    DESCRIPTION = ("Load BEN3 (DINOv3 ViT-B/16 + DPT multi-hypothesis matting head) for "
                   "ComfyUI's native RemoveBackground node.")

    def load(self, model_name, precision="auto", resolution="1024"):
        if not model_name or model_name.startswith("<"):
            raise RuntimeError("BEN3: no checkpoint found in ComfyUI/models/background_removal")
        path = folder_paths.get_full_path("background_removal", model_name)
        if path is None:
            raise RuntimeError(f"BEN3: cannot resolve model {model_name}")
        return (_load_cached(path, precision, int(resolution)),)


NODE_CLASS_MAPPINGS = {
    "BEN3ModelLoader": BEN3ModelLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BEN3ModelLoader": "BEN3 Load Model",
}
