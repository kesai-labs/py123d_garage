# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The encoders of Microsoft's MoGe-3 as timm ViTs: DINOv2 ViT/14s fine-tuned for metric point maps and normals, as
MoGe-2's; MoGe-3 adds a refiner behind the encoder, which is not part of it.

The weights are MIT.
"""

from __future__ import annotations

from typing import Any

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.layers.mlp import SwiGLUPacked
from timm.models import build_model_with_cfg, generate_default_cfgs, register_model
from timm.models.vision_transformer import VisionTransformer
from torch import nn

from timm_extensions.moge_v2 import moge_checkpoint_filter_fn


def _cfg(repository: str) -> dict[str, object]:
    return {
        "hf_hub_id": f"Ruicheng/{repository}",
        "hf_hub_filename": "model.pt",
        "input_size": (3, 518, 518),
        "mean": IMAGENET_DEFAULT_MEAN,
        "std": IMAGENET_DEFAULT_STD,
        "num_classes": 0,
        "license": "mit",
    }


default_cfgs = generate_default_cfgs(
    {
        "moge_v3_vit_large_patch14.moge3": _cfg("moge-3-vitl"),
        "moge_v3_vit_giant_patch14.moge3": _cfg("moge-3-vitg"),
    },
)


def _create(variant: str, pretrained: bool, **kwargs: Any) -> VisionTransformer:
    return build_model_with_cfg(
        VisionTransformer,
        variant,
        pretrained,
        pretrained_filter_fn=moge_checkpoint_filter_fn,
        feature_cfg={"feature_cls": "getter"},
        **{"patch_size": 14, "init_values": 1e-5, "img_size": 518, **kwargs},
    )


@register_model
def moge_v3_vit_large_patch14(pretrained: bool = False, **kwargs: Any) -> VisionTransformer:
    """MoGe-3 ViT-L/14, 304 M parameters in the encoder; weights MIT."""
    return _create(
        "moge_v3_vit_large_patch14",
        pretrained,
        **{"embed_dim": 1024, "depth": 24, "num_heads": 16, **kwargs},
    )


@register_model
def moge_v3_vit_giant_patch14(pretrained: bool = False, **kwargs: Any) -> VisionTransformer:
    """MoGe-3 ViT-g/14, 1.1 B parameters in the encoder, with DINOv2's SwiGLU feed-forward; weights MIT."""
    return _create(
        "moge_v3_vit_giant_patch14",
        pretrained,
        **{
            "embed_dim": 1536,
            "depth": 40,
            "num_heads": 24,
            "mlp_ratio": 2.66667 * 2,
            "mlp_layer": SwiGLUPacked,
            "act_layer": nn.SiLU,
            **kwargs,
        },
    )
