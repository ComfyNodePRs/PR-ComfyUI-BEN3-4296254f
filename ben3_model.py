"""BEN3 model wrapper: comfy-native loading / caching / eviction + inference helpers.

The wrapper subclasses comfy.bg_removal_model.BackgroundRemovalModel so that
* weights live in a comfy ModelPatcher (load_model_gpu / free_memory / fast disk),
* the native `RemoveBackground` node accepts it as a BACKGROUND_REMOVAL input.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.utils

try:
    from comfy.bg_removal_model import BackgroundRemovalModel as _NativeBgModel
except Exception:  # pragma: no cover - very old ComfyUI
    class _NativeBgModel:  # type: ignore
        pass

from .ben3_arch import BEN3SegModel
from .ben3_config import METADATA_KEY, infer_config, is_ben3_sd

log = logging.getLogger("BEN3")

_DTYPES = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def _torch_dtype(name: str, device: torch.device) -> torch.dtype:
    if name in _DTYPES:
        return _DTYPES[name]
    # auto: fp16 on GPU (matches the official package), fp32 elsewhere
    return torch.float16 if device.type == "cuda" else torch.float32


class BEN3Model(_NativeBgModel):
    """Holds the patched BEN3 network plus preprocessing/postprocessing."""

    def __init__(self, config: Dict, dtype: str = "auto", filename: str = "",
                 resolution: Optional[int] = None):
        # deliberately not calling super().__init__ (it requires a json path + registry entry)
        self.config = config
        self.filename = filename
        # network input size; the native RemoveBackground node reads this via encode_image()
        self.image_size = int(resolution or config.get("image_size", 1024))
        self.image_mean = config.get("image_mean", [0.485, 0.456, 0.406])
        self.image_std = config.get("image_std", [0.229, 0.224, 0.225])
        self.num_outputs = int(config.get("num_outputs", 3))
        self.model_type = config.get("arch", "ben3")

        self.load_device = comfy.model_management.text_encoder_device()
        self.offload_device = comfy.model_management.text_encoder_offload_device()
        self.dtype = _torch_dtype(dtype, self.load_device)

        self.model = BEN3SegModel(config, dtype=self.dtype, device=self.offload_device,
                                  operations=comfy.ops.manual_cast).eval()
        self.model.get_dtype = lambda: self.dtype  # type: ignore[attr-defined]
        self.patcher = comfy.model_patcher.CoreModelPatcher(
            self.model, load_device=self.load_device, offload_device=self.offload_device)
        self.fast_disk = False

    # ---------------------------------------------------------------- weights
    def load_sd(self, sd: Dict[str, torch.Tensor], strict: bool = True):
        result = self.model.load_state_dict(sd, strict=strict, assign=False)
        return result

    def enable_fast_disk(self, sd: Dict[str, torch.Tensor]):
        fd = comfy.storage.state_dict_fast_disk(sd)
        if fd:
            self.fast_disk = True
            self.patcher.fast_disk = fd
        return fd

    # ---------------------------------------------------------------- preprocess
    @staticmethod
    def _resize_lanczos4(img_chw: torch.Tensor, size: int) -> torch.Tensor:
        """Official BEN3 resize: cv2.INTER_LANCZOS4 on uint8, aspect ratio stretched."""
        if img_chw.shape[-2] == size and img_chw.shape[-1] == size:
            return img_chw
        arr = img_chw.movedim(0, -1).clamp(0, 1).mul(255.0).round().to(torch.uint8).cpu().numpy()
        try:
            import cv2
            arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_LANCZOS4)
            out = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float().div_(255.0)
        except Exception:
            # fallback when opencv is unavailable: comfy's lanczos works on NHWC
            x = img_chw.permute(1, 2, 0).unsqueeze(0).float()
            out = comfy.utils.common_upscale(x, size, size, "lanczos", "disabled")[0]
            out = out.permute(2, 0, 1)
        return out

    def preprocess(self, image_bhwc: torch.Tensor, size: Optional[int] = None) -> torch.Tensor:
        size = int(size or self.image_size)
        # comfy IMAGE is BHWC -> BCHW (float32, 0..1)
        x = image_bhwc[..., :3].movedim(-1, 1).to(torch.float32)
        frames = [self._resize_lanczos4(x[i], size) for i in range(x.shape[0])]
        x = torch.stack(frames, dim=0).to(device=self.load_device, dtype=torch.float32)
        mean = torch.tensor(self.image_mean, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(self.image_std, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        return (x - mean) / std

    # ---------------------------------------------------------------- inference
    @torch.inference_mode()
    def _run(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        comfy.model_management.load_model_gpu(self.patcher)
        work_dtype = next(self.model.parameters()).dtype
        out = self.model.forward_all(pixel_values.to(work_dtype))
        return out

    @torch.inference_mode()
    def predict(self, image_bhwc: torch.Tensor, resolution: Optional[int] = None,
                hypothesis: str = "auto") -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (mask [B,H,W] in [0,1] on the intermediate device, scores [B,N])."""
        H, W = int(image_bhwc.shape[1]), int(image_bhwc.shape[2])
        x = self.preprocess(image_bhwc, resolution)
        logits, aux = self._run(x)
        probs = logits.float().sigmoid()

        n_out = probs.shape[1]
        if hypothesis in ("auto", "best", ""):
            sel = aux.argmax(dim=1)
        else:
            sel = torch.full((probs.shape[0],), min(int(hypothesis), n_out - 1),
                             dtype=torch.long, device=probs.device)

        idx = torch.arange(probs.shape[0], device=probs.device)
        chosen = probs[idx, sel].unsqueeze(1)  # (B,1,h,w)
        # official postprocess: bilinear on the probability map
        mask = F.interpolate(chosen, size=(H, W), mode="bilinear", align_corners=False)[:, 0]

        dev = comfy.model_management.intermediate_device()
        return mask.clamp(0, 1).to(dev), aux.float().to(dev)

    # native RemoveBackground() compatibility
    def encode_image(self, image):
        return self.predict(image, self.image_size, "auto")[0]

    def __repr__(self):
        return (f"<BEN3Model {self.filename!r} size={self.image_size} "
                f"dtype={self.dtype} outputs={self.num_outputs}>")


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------
def _config_from_metadata(metadata) -> Optional[Dict]:
    if not metadata:
        return None
    raw = metadata.get(METADATA_KEY) or metadata.get("config")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        log.warning("BEN3: metadata config is not valid JSON, ignoring")
        return None


def load_ben3(path: str, dtype: str = "auto", resolution: Optional[int] = None) -> BEN3Model:
    sd, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    if not is_ben3_sd(sd):
        raise RuntimeError(
            "This file does not look like a BEN3 checkpoint "
            "(expected encoder.embeddings.cls_token + seg_head.mask_head.*): "
            f"{os.path.basename(path)}")

    base = _config_from_metadata(metadata)
    if base is None:
        sidecar = os.path.splitext(path)[0] + ".json"
        if os.path.isfile(sidecar):
            try:
                with open(sidecar, "r", encoding="utf-8") as f:
                    base = json.load(f)
            except Exception:
                base = None

    config = infer_config(sd, base)
    model = BEN3Model(config, dtype=dtype, filename=os.path.basename(path),
                      resolution=resolution)
    missing, unexpected = model.load_sd(sd, strict=True)
    if missing or unexpected:
        log.warning("BEN3: state dict mismatch missing=%s unexpected=%s", missing, unexpected)
    model.enable_fast_disk(sd)
    del sd
    log.info("BEN3 loaded: %s | %s", path, model)
    return model
