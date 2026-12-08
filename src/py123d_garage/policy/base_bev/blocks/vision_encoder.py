# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The vision encoder of a BEV encoder: timm's feature levels of an image model, with its final norm where it has one.

timm's features_only builds a ViT as a feature getter (FeatureGetterNet) and prunes its final norm, so the levels would be
the blocks' outputs before the norm the model was trained to end in. Such a model is wrapped in a getter that keeps the
norm and applies it to every level; a model timm builds with feature hooks instead (the CNNs) has no final norm to
apply and keeps its features_only levels.
"""

from __future__ import annotations

import logging
from typing import Any

import timm
from timm.models._features import FeatureGetterNet
from torch import nn

LOG = logging.getLogger(__name__)


def build_vision_encoder(
    architecture: str,
    pretrained: bool,
    feature_indices: list[int],
    kwargs: dict[str, Any],
    final_norm: bool,
) -> nn.Module:
    """
    The timm feature levels of an image model, as timm's features_only builds them or through the model's final norm.

    Args:
        architecture: timm model name.
        pretrained: start from timm's pretrained weights.
        feature_indices: the levels, timm's out_indices.
        kwargs: further timm.create_model arguments.
        final_norm: apply the model's final norm to every level, when timm builds the model as a feature getter.

    Returns:
        the encoder: timm's features_only model, or a FeatureGetterNet applying the final norm.
    """
    # Which feature wrapper timm builds for the model; random weights, only the wrapper's kind is read.
    probe = timm.create_model(
        architecture,
        pretrained=False,
        features_only=True,
        out_indices=tuple(feature_indices),
        **kwargs,
    )
    if not final_norm or not isinstance(probe, FeatureGetterNet):
        if not pretrained:
            return probe
        del probe
        return timm.create_model(
            architecture,
            pretrained=True,
            features_only=True,
            out_indices=tuple(feature_indices),
            **kwargs,
        )
    del probe
    model = timm.create_model(architecture, pretrained=pretrained, **kwargs)
    getter = FeatureGetterNet(model, out_indices=tuple(feature_indices), norm=True)
    # As timm's features_only does: the wrapper carries the model's pretrained config (input mean and std).
    getter.pretrained_cfg = getter.default_cfg = model.pretrained_cfg  # pyright: ignore[reportAttributeAccessIssue]
    # A checkpoint trained before the norm was taken lacks it; it comes from the pretrained model.
    fill_missing_from_pretrained(getter, architecture, feature_indices, kwargs)
    return getter


def fill_missing_from_pretrained(
    vision_encoder: nn.Module,
    architecture: str,
    feature_indices: list[int],
    kwargs: dict[str, Any],
) -> None:
    """
    Fills the vision encoder's tensors a loaded checkpoint lacks from the pretrained model, e.g. the final norm of a
    checkpoint trained before it was taken.

    Args:
        vision_encoder: the feature getter build_vision_encoder built.
        architecture: its timm model name.
        feature_indices: its levels.
        kwargs: its further timm.create_model arguments.
    """

    def fill(
        module: nn.Module,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        names = [name for name in module.state_dict() if prefix + name not in state_dict]
        if not names:
            return
        pretrained = build_vision_encoder(architecture, True, feature_indices, kwargs, True).state_dict()
        for name in names:
            state_dict[prefix + name] = pretrained[name]
        LOG.info(
            f"The checkpoint lacks {len(names)} vision encoder tensors, filled from the pretrained {architecture}: {names}",
        )

    vision_encoder.register_load_state_dict_pre_hook(fill)  # pyright: ignore[reportUnknownMemberType]
