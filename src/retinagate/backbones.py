"""Frozen, ImageNet-pretrained backbones that return a spatial feature map.

Every backbone here was pretrained on natural images only (no retinal data), so
none of the evaluation datasets can have leaked into pretraining.

Each backbone returns tokens of shape (B, N, D): N spatial positions, D channels.
The image-level feature is the mean over N. Because the classifier on top is
linear, its logit decomposes exactly into per-position scores (see explain.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class BackboneSpec:
    name: str        # short id used in file names / configs
    kind: str        # "timm" or "dinov2"
    model_id: str    # timm model name or HF repo id
    resolution: int


SPECS = {
    "effb0_448": BackboneSpec("effb0_448", "timm", "efficientnet_b0.ra_in1k", 448),
    "convnext_tiny_384": BackboneSpec("convnext_tiny_384", "timm", "convnext_tiny.fb_in22k_ft_in1k", 384),
    "resnet50_448": BackboneSpec("resnet50_448", "timm", "resnet50.a1_in1k", 448),
    "dinov2s_224": BackboneSpec("dinov2s_224", "dinov2", "facebook/dinov2-small", 224),
}


class Backbone(torch.nn.Module):
    def __init__(self, spec: BackboneSpec):
        super().__init__()
        self.spec = spec
        if spec.kind == "timm":
            import timm
            self.model = timm.create_model(spec.model_id, pretrained=True, num_classes=0,
                                           global_pool="")
        elif spec.kind == "dinov2":
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(spec.model_id)
        else:
            raise ValueError(spec.kind)
        self.eval()

    def to_tensor(self, imgs: list[Image.Image]) -> torch.Tensor:
        r = self.spec.resolution
        arr = np.stack([np.asarray(im.convert("RGB").resize((r, r), Image.BICUBIC),
                                   dtype=np.float32) / 255.0 for im in imgs])
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()

    @torch.inference_mode()
    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) -> (B,N,D) spatial tokens."""
        if self.spec.kind == "timm":
            fm = self.model.forward_features(x)          # (B,D,h,w)
            return fm.flatten(2).transpose(1, 2)        # (B,h*w,D)
        out = self.model(pixel_values=x).last_hidden_state  # (B,1+N,D)
        return out[:, 1:, :]                             # drop CLS

    @torch.inference_mode()
    def embed(self, imgs: list[Image.Image]) -> np.ndarray:
        """Mean-pooled image features, (B,D)."""
        return self.tokens(self.to_tensor(imgs)).mean(1).numpy()
