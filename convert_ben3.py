#!/usr/bin/env python
"""Convert a BEN3 checkpoint (.pth / .safetensors) into a ComfyUI-friendly safetensors.

The output keeps the original tensor names 1:1 (``encoder.*`` + ``seg_head.*``) and embeds
the architecture description in the safetensors metadata, so the plugin needs no config
file next to the weights.

Usage
-----
    python convert_ben3.py ben3.pth --out models/background_removal/ben3.safetensors
    python convert_ben3.py ben3.pth --dtype fp16      # half the file size
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys


def _load_config_module():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ben3_config.py")
    spec = importlib.util.spec_from_file_location("ben3_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read(path):
    if path.lower().endswith((".safetensors", ".sft")):
        from safetensors.torch import load_file
        return load_file(path, device="cpu")
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model", "module", "model_state_dict"):
        if isinstance(ckpt, dict) and key in ckpt and isinstance(ckpt[key], dict):
            ckpt = ckpt[key]
            break
    return ckpt


def main():
    ap = argparse.ArgumentParser(description="Convert BEN3 weights to safetensors")
    ap.add_argument("src", help="ben3.pth or ben3.safetensors")
    ap.add_argument("--out", default=None, help="output .safetensors path")
    ap.add_argument("--dtype", choices=["keep", "fp32", "fp16", "bf16"], default="keep")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import torch
    from safetensors.torch import save_file

    cfg_mod = _load_config_module()
    sd = _read(args.src)

    # tolerate exports that kept the HF module tree (`encoder.model.layer.N`)
    sd = {(k.replace("encoder.model.layer.", "encoder.layer.")
           if k.startswith("encoder.model.layer.") else k): v for k, v in sd.items()}

    if not cfg_mod.is_ben3_sd(sd):
        raise SystemExit(f"error: {args.src} does not look like a BEN3 checkpoint")

    cfg = cfg_mod.infer_config(sd)
    enc, head = cfg_mod.split_sd(sd)
    n_params = sum(v.numel() for v in sd.values())

    targets = {"keep": None, "fp32": torch.float32,
               "fp16": torch.float16, "bf16": torch.bfloat16}
    target = targets[args.dtype]

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.src)),
                                   "ben3.safetensors")
    if os.path.exists(out) and not args.force:
        raise SystemExit(f"error: {out} exists (use --force)")

    tensors = {}
    seen = set()
    for k, v in sd.items():
        v = v.detach().cpu()
        if target is not None and v.is_floating_point() and v.dtype != target:
            v = v.to(target)
        if not v.is_contiguous():
            v = v.contiguous()
        ptr = v.untyped_storage().data_ptr()
        if ptr in seen:  # safetensors forbids shared storage
            v = v.clone()
        seen.add(v.untyped_storage().data_ptr())
        tensors[k] = v

    metadata = {
        cfg_mod.METADATA_KEY: json.dumps(cfg, separators=(",", ":")),
        "format": "ben3",
        "source": os.path.basename(args.src),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    save_file(tensors, out, metadata=metadata)

    print(f"encoder : {len(enc):3d} tensors")
    print(f"seg_head: {len(head):3d} tensors")
    print(f"params  : {n_params / 1e6:.2f} M   ({cfg['encoder']['num_hidden_layers']} blocks, "
          f"hidden {cfg['encoder']['hidden_size']}, {cfg['num_outputs']} hypotheses)")
    print(f"layers  : feature_layers={cfg['feature_layers']}  image_size={cfg['image_size']}")
    print(f"written : {out}  ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
