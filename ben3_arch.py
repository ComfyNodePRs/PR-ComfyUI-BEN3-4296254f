"""BEN3 architecture, built entirely on ComfyUI native modules.

Encoder  : comfy.image_encoders.dino3.DINOv3ViTModel  (DINOv3 ViT-B/16, 4 register tokens, RoPE)
Decoder  : DPT-style head (1x1 projects -> resize -> fusion blocks -> multi-mask head + score head)

Every module is created through ``comfy.ops`` so that ModelPatcher can move / evict /
stream weights exactly like it does for native text encoders and bg-removal models.

Checkpoint key layout (ben3.pth) is preserved 1:1:
    encoder.embeddings.*            -> DINOv3ViTModel (native)
    encoder.layer.{i}.*             -> DINOv3ViTLayer  (native, no `model.` infix)
    seg_head.projects.{i}.*         -> DPT head
    seg_head.scratch.*              -> DPT fusion blocks
    seg_head.mask_head.*            -> multi-mask head
    seg_head.classifier_head.{2,4}.*-> hypothesis score head
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from comfy.image_encoders.dino3 import DINOv3ViTModel

from .ben3_config import DEFAULT_CONFIG, feature_layer_indices  # noqa: F401

# --------------------------------------------------------------------------------------
# encoder: thin subclass, only adds intermediate-feature capture
# --------------------------------------------------------------------------------------
class BEN3DinoEncoder(DINOv3ViTModel):
    def forward_with_hidden(self, pixel_values: torch.Tensor,
                            capture_after: Sequence[int]) -> Dict[int, torch.Tensor]:
        """Run the native DINOv3 stack and return hidden states after the given blocks.

        The returned tensors are PRE-norm, matching HF's ``output_hidden_states``
        (verified numerically against transformers 5.4.0: dmax == 0).
        """
        want = set(int(i) for i in capture_after)
        hidden_states = self.embeddings(pixel_values)
        position_embeddings = self.rope_embeddings(pixel_values)
        caught: Dict[int, torch.Tensor] = {}
        for idx, layer in enumerate(self.layer):
            out = layer(hidden_states, position_embeddings=position_embeddings)
            hidden_states = out[0] if isinstance(out, (tuple, list)) else out
            if idx in want:
                caught[idx] = hidden_states
        return caught


# --------------------------------------------------------------------------------------
# DPT head (1:1 with the official implementation)
# --------------------------------------------------------------------------------------
class _ResConfUnit(nn.Module):
    def __init__(self, features, use_bn, dtype=None, device=None, operations=None):
        super().__init__()
        self.use_bn = bool(use_bn)
        self.conv1 = operations.Conv2d(features, features, 3, 1, 1, bias=True,
                                       device=device, dtype=dtype)
        self.conv2 = operations.Conv2d(features, features, 3, 1, 1, bias=True,
                                       device=device, dtype=dtype)
        if self.use_bn:
            self.bn1 = operations.BatchNorm2d(features, device=device, dtype=dtype)
            self.bn2 = operations.BatchNorm2d(features, device=device, dtype=dtype)

    def forward(self, x):
        out = F.relu(x, inplace=False)
        out = self.conv1(out)
        if self.use_bn:
            out = self.bn1(out)
        out = F.relu(out, inplace=False)
        out = self.conv2(out)
        if self.use_bn:
            out = self.bn2(out)
        return out + x


class _FeatureFusionBlock(nn.Module):
    def __init__(self, features, use_bn, dtype=None, device=None, operations=None):
        super().__init__()
        self.out_conv = operations.Conv2d(features, features, 1, 1, 0, bias=True,
                                          device=device, dtype=dtype)
        self.resConfUnit1 = _ResConfUnit(features, use_bn, dtype=dtype, device=device,
                                         operations=operations)
        self.resConfUnit2 = _ResConfUnit(features, use_bn, dtype=dtype, device=device,
                                         operations=operations)

    def forward(self, *xs, size=None):
        output = xs[0]
        if len(xs) == 2:
            output = output + self.resConfUnit1(xs[1])
        output = self.resConfUnit2(output)
        if size is not None:
            output = F.interpolate(output, size=size, mode="bilinear", align_corners=False)
        else:
            output = F.interpolate(output, scale_factor=2, mode="bilinear", align_corners=False)
        return self.out_conv(output)


class _MultiMaskHead(nn.Module):
    def __init__(self, in_features, n_masks, inter_features=32,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.output_conv1 = operations.Conv2d(in_features, in_features // 2, 3, 1, 1,
                                              device=device, dtype=dtype)
        self.upsample_2x = nn.Sequential(
            operations.ConvTranspose2d(in_features // 2, inter_features * 2, 4, 2, 1,
                                       device=device, dtype=dtype),
            nn.ReLU(inplace=True),
            operations.Conv2d(inter_features * 2, inter_features * 2, 3, padding=1,
                              device=device, dtype=dtype),
            nn.ReLU(inplace=True),
        )
        self.mask_heads = nn.ModuleList([
            nn.Sequential(
                operations.Conv2d(inter_features * 2, inter_features, 3, 1, 1,
                                  device=device, dtype=dtype),
                nn.ReLU(inplace=True),
                operations.Conv2d(inter_features, 1, 1, 1, 0, device=device, dtype=dtype),
            ) for _ in range(n_masks)
        ])

    def forward(self, x, target_size):
        feat = self.output_conv1(x)
        feat = self.upsample_2x(feat)
        feat = F.interpolate(feat, size=target_size, mode="bilinear",
                             align_corners=False, antialias=False)
        return torch.cat([head(feat) for head in self.mask_heads], dim=1)


class BEN3DPTHead(nn.Module):
    def __init__(self, in_channels, num_outputs=3, features=256,
                 out_channels=(256, 512, 1024, 1024), use_bn=True, use_clstoken=False,
                 patch_size=16, dtype=None, device=None, operations=None):
        super().__init__()
        self.patch_size = patch_size
        self.use_clstoken = bool(use_clstoken)
        out_channels = list(out_channels)

        self.projects = nn.ModuleList([
            operations.Conv2d(in_channels, oc, 1, 1, 0, device=device, dtype=dtype)
            for oc in out_channels])
        self.resize_layers = nn.ModuleList([
            operations.ConvTranspose2d(out_channels[0], out_channels[0], 4, 4, 0,
                                       device=device, dtype=dtype),
            operations.ConvTranspose2d(out_channels[1], out_channels[1], 2, 2, 0,
                                       device=device, dtype=dtype),
            nn.Identity(),
            operations.Conv2d(out_channels[3], out_channels[3], 3, 2, 1,
                              device=device, dtype=dtype),
        ])
        self.readout_projects = None
        if self.use_clstoken:
            self.readout_projects = nn.ModuleList([
                nn.Sequential(operations.Linear(2 * in_channels, in_channels,
                                                device=device, dtype=dtype),
                              nn.GELU()) for _ in range(4)])

        scratch = nn.Module()
        for i in range(4):
            setattr(scratch, f"layer{i + 1}_rn",
                    operations.Conv2d(out_channels[i], features, 3, 1, 1, bias=False,
                                      device=device, dtype=dtype))
        for i in range(4):
            setattr(scratch, f"refinenet{i + 1}",
                    _FeatureFusionBlock(features, use_bn, dtype=dtype, device=device,
                                        operations=operations))
        self.scratch = scratch

        self.mask_head = _MultiMaskHead(features, num_outputs, 32,
                                        dtype=dtype, device=device, operations=operations)

        # keys are `classifier_head.2.*` / `classifier_head.4.*` in the checkpoint
        clf = nn.Module()
        setattr(clf, "2", operations.Linear(features, 64, device=device, dtype=dtype))
        setattr(clf, "4", operations.Linear(64, num_outputs, device=device, dtype=dtype))
        self.classifier_head = clf

    # -- official process_encoder_features -------------------------------------------
    def _process_features(self, features, patch_h, patch_w):
        out = []
        for i, feat in enumerate(features):
            if self.use_clstoken:
                patch_tokens, cls_token = feat[0], feat[1]
                readout = cls_token.unsqueeze(1).expand_as(patch_tokens)
                x = self.readout_projects[i](torch.cat((patch_tokens, readout), -1))
            else:
                x = feat[0]
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], patch_h, patch_w)
            out.append(self.resize_layers[i](self.projects[i](x)))
        return out

    def forward(self, features, patch_h, patch_w):
        f1, f2, f3, f4 = self._process_features(features, patch_h, patch_w)
        r4 = self.scratch.layer4_rn(f4)
        r3 = self.scratch.layer3_rn(f3)
        r2 = self.scratch.layer2_rn(f2)
        r1 = self.scratch.layer1_rn(f1)
        p4 = self.scratch.refinenet4(r4, size=r3.shape[2:])
        p3 = self.scratch.refinenet3(p4, r3, size=r2.shape[2:])
        p2 = self.scratch.refinenet2(p3, r2, size=r1.shape[2:])
        p1 = self.scratch.refinenet1(p2, r1)

        pooled = F.adaptive_avg_pool2d(p1, 1).flatten(1)
        aux = F.relu(getattr(self.classifier_head, "2")(pooled), inplace=True)
        aux = getattr(self.classifier_head, "4")(aux)

        masks = self.mask_head(p1, (int(patch_h * self.patch_size),
                                    int(patch_w * self.patch_size)))
        return masks, aux


# --------------------------------------------------------------------------------------
# full model
# --------------------------------------------------------------------------------------
class BEN3SegModel(nn.Module):
    """``forward`` returns the selected mask logits [B,1,H,W] so that
    comfy.bg_removal_model.BackgroundRemovalModel.encode_image() works unchanged."""

    def __init__(self, config: Dict, dtype=None, device=None, operations=None):
        super().__init__()
        self.ben3_config = config
        enc_cfg = dict(DEFAULT_CONFIG["encoder"])
        enc_cfg.update(config.get("encoder", {}))
        self.encoder = BEN3DinoEncoder(enc_cfg, dtype=dtype, device=device,
                                       operations=operations, use_mask_token=True)
        self.patch_size = int(enc_cfg.get("patch_size", 16))
        self.n_register_tokens = int(enc_cfg.get("num_register_tokens", 4))
        self.use_clstoken = bool(config.get("use_clstoken", False))
        self.capture_after = feature_layer_indices(config)
        self.seg_head = BEN3DPTHead(
            in_channels=int(enc_cfg["hidden_size"]),
            num_outputs=int(config.get("num_outputs", 3)),
            features=int(config.get("features", 256)),
            out_channels=config.get("out_channels", [256, 512, 1024, 1024]),
            use_bn=bool(config.get("use_bn", True)),
            use_clstoken=bool(config.get("use_clstoken", False)),
            patch_size=self.patch_size, dtype=dtype, device=device, operations=operations)

    def _features(self, pixel_values):
        h, w = pixel_values.shape[-2:]
        hidden = self.encoder.forward_with_hidden(pixel_values, self.capture_after)
        prefix = int(getattr(self.encoder, "num_prefix_tokens", 1 + self.n_register_tokens))
        feats = []
        for idx in self.capture_after:
            if idx not in hidden:
                raise RuntimeError(f"BEN3 encoder did not expose block {idx}; "
                                   f"captured={sorted(hidden)}")
            hs = hidden[idx]
            patches = hs[:, prefix:]
            feats.append((patches, hs[:, 0]) if self.use_clstoken else (patches,))
        return feats, h // self.patch_size, w // self.patch_size

    def forward_all(self, pixel_values):
        feats, ph, pw = self._features(pixel_values)
        return self.seg_head(feats, ph, pw)  # (B,N,h,w) logits, (B,N) scores

    def forward(self, pixel_values, **kwargs):
        masks, aux = self.forward_all(pixel_values)
        idx = aux.argmax(dim=1)
        pick = masks.gather(1, idx.view(-1, 1, 1, 1).expand(-1, 1, masks.shape[2], masks.shape[3]))
        return pick
