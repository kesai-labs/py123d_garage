# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The encoders of Microsoft's MoGe-2 as timm ViTs: DINOv2 ViT/14s fine-tuned for metric point maps and normals.

The weights are MIT.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models import build_model_with_cfg, generate_default_cfgs, register_model
from timm.models.vision_transformer import VisionTransformer, checkpoint_filter_fn

from timm_extensions.dino_v2_position import resample_dino_v2_position_embedding

_PREFIX = "encoder.backbone."


def moge_checkpoint_filter_fn(state_dict: dict[str, Any], model: VisionTransformer) -> dict[str, torch.Tensor]:
    """
    The DINOv2 backbone of a MoGe-2 or MoGe-3 checkpoint, without its heads, converted as timm converts DINOv2; the position
    embedding resampled as MoGe resamples it.
    """
    weights: dict[str, torch.Tensor] = state_dict.get("model", state_dict)
    backbone = {key.removeprefix(_PREFIX): value for key, value in weights.items() if key.startswith(_PREFIX)}
    rows, columns = cast(tuple[int, int], model.patch_embed.grid_size)
    backbone["pos_embed"] = resample_dino_v2_position_embedding(backbone["pos_embed"], rows, columns)
    return checkpoint_filter_fn(backbone, model)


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
        "moge_v2_vit_small_patch14.normal": _cfg("moge-2-vits-normal"),
        "moge_v2_vit_base_patch14.normal": _cfg("moge-2-vitb-normal"),
        "moge_v2_vit_large_patch14.normal": _cfg("moge-2-vitl-normal"),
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
def moge_v2_vit_small_patch14(pretrained: bool = False, **kwargs: Any) -> VisionTransformer:
    """MoGe-2 ViT-S/14 (with the normal head), 22 M parameters in the encoder; weights MIT."""
    return _create("moge_v2_vit_small_patch14", pretrained, **{"embed_dim": 384, "depth": 12, "num_heads": 6, **kwargs})


@register_model
def moge_v2_vit_base_patch14(pretrained: bool = False, **kwargs: Any) -> VisionTransformer:
    """MoGe-2 ViT-B/14 (with the normal head), 86 M parameters in the encoder; weights MIT."""
    return _create("moge_v2_vit_base_patch14", pretrained, **{"embed_dim": 768, "depth": 12, "num_heads": 12, **kwargs})


@register_model
def moge_v2_vit_large_patch14(pretrained: bool = False, **kwargs: Any) -> VisionTransformer:
    """MoGe-2 ViT-L/14 (with the normal head), 304 M parameters in the encoder; weights MIT."""
    return _create(
        "moge_v2_vit_large_patch14",
        pretrained,
        **{"embed_dim": 1024, "depth": 24, "num_heads": 16, **kwargs},
    )
