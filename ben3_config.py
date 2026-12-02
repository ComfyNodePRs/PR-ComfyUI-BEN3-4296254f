"""BEN3 architecture description + checkpoint introspection (no torch/comfy runtime deps
beyond torch tensors). Imported by the loader, the arch builder and the converter so the
architecture is described in exactly one place."""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

# --------------------------------------------------------------------------------------
# default architecture (exactly the one used by the released ben3.pth)
# --------------------------------------------------------------------------------------
DEFAULT_CONFIG: Dict = {
    "arch": "ben3",
    "image_size": 1024,
    "image_mean": [0.485, 0.456, 0.406],
    "image_std": [0.229, 0.224, 0.225],
    "num_outputs": 3,
    "features": 256,
    "out_channels": [256, 512, 1024, 1024],
    "use_bn": True,
    "use_clstoken": False,
    # hidden_states indices consumed by the official head (0 == embedding output,
    # i == output of layer i-1). [2,5,8,11] == outputs of blocks 1,4,7,10.
    "feature_layers": [2, 5, 8, 11],
    "encoder": {
        "num_hidden_layers": 12,
        "hidden_size": 768,
        "num_attention_heads": 12,
        "num_register_tokens": 4,
        "intermediate_size": 3072,
        "layer_norm_eps": 1e-5,
        "num_channels": 3,
        "patch_size": 16,
        "rope_theta": 100.0,
        "use_gated_mlp": False,
        "image_size": 1024,
    },
}

METADATA_KEY = "ben3_config"
_HEADS_BY_HIDDEN = {768: 12, 1024: 16, 1280: 20}


def is_ben3_sd(sd: Dict) -> bool:
    return ("encoder.embeddings.cls_token" in sd and
            any(k.startswith("seg_head.mask_head.") for k in sd))


def split_sd(sd: Dict) -> Tuple[Dict, Dict]:
    enc, head = {}, {}
    for k, v in sd.items():
        if k.startswith("encoder."):
            enc[k] = v
        elif k.startswith("seg_head."):
            head[k] = v
    return enc, head


def infer_config(sd: Dict, base: Optional[Dict] = None) -> Dict:
    """Derive the architecture from checkpoint tensor shapes."""
    cfg = copy.deepcopy(base or DEFAULT_CONFIG)
    cfg.setdefault("encoder", {})
    enc = dict(DEFAULT_CONFIG["encoder"])
    enc.update(cfg["encoder"])

    cls = sd.get("encoder.embeddings.cls_token")
    if cls is not None:
        hidden = int(cls.shape[-1])
        enc["hidden_size"] = hidden
        enc["num_attention_heads"] = _HEADS_BY_HIDDEN.get(hidden, max(1, hidden // 64))
    reg = sd.get("encoder.embeddings.register_tokens")
    if reg is not None:
        enc["num_register_tokens"] = int(reg.shape[1])
    pe = sd.get("encoder.embeddings.patch_embeddings.weight")
    if pe is not None:
        enc["patch_size"] = int(pe.shape[-1])
        enc["num_channels"] = int(pe.shape[1])

    layer_ids = [int(k.split(".")[2]) for k in sd
                 if k.startswith("encoder.layer.") and k.split(".")[2].isdigit()]
    if layer_ids:
        enc["num_hidden_layers"] = max(layer_ids) + 1
    up = sd.get("encoder.layer.0.mlp.up_proj.weight")
    if up is not None:
        enc["intermediate_size"] = int(up.shape[0])
    enc["use_gated_mlp"] = "encoder.layer.0.mlp.gate_proj.weight" in sd
    cfg["encoder"] = enc

    n_layers = enc["num_hidden_layers"]
    if n_layers == 12:
        cfg["feature_layers"] = [2, 5, 8, 11]
    else:
        cfg["feature_layers"] = [max(1, round(n_layers * f) // 4) for f in (1, 2, 3, 4)]

    clsf = sd.get("seg_head.classifier_head.4.weight")
    if clsf is not None:
        cfg["num_outputs"] = int(clsf.shape[0])
    oc1 = sd.get("seg_head.mask_head.output_conv1.weight")
    if oc1 is not None:
        cfg["features"] = int(oc1.shape[0]) * 2
    projs = [int(sd[f"seg_head.projects.{i}.weight"].shape[0]) for i in range(4)
             if f"seg_head.projects.{i}.weight" in sd]
    if len(projs) == 4:
        cfg["out_channels"] = projs
    cfg["use_clstoken"] = "seg_head.readout_projects.0.0.weight" in sd
    cfg["use_bn"] = "seg_head.scratch.refinenet1.resConfUnit1.bn1.weight" in sd
    return cfg


def feature_layer_indices(cfg: Dict) -> List[int]:
    """hidden_states indices -> 0-based block indices that must be captured."""
    return [int(i) - 1 for i in cfg.get("feature_layers", [2, 5, 8, 11])]
