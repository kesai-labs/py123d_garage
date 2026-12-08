# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Camera pixels to the input an image encoder was pretrained on."""

from __future__ import annotations

from typing import cast

import jaxtyping as jt
import torch
from torch import nn
from typing_extensions import override


class ImageNormalization(nn.Module):
    """Normalizes [0, 255] pixels with the mean and std the encoder's timm pretrained config declares."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, encoder: nn.Module) -> None:
        """
        Reads the encoder's mean and std; buffers outside the state dict, so checkpoints keep their keys.

        Args:
            encoder: a timm model, or timm's feature wrapper of one.

        Raises:
            ValueError: if the encoder declares no mean and std.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        pretrained_cfg = cast(dict[str, object], getattr(encoder, "pretrained_cfg", {}))
        if "mean" not in pretrained_cfg or "std" not in pretrained_cfg:
            raise ValueError(f"{type(encoder).__name__} declares no input mean and std in its pretrained_cfg")
        mean = cast(tuple[float, float, float], pretrained_cfg["mean"])
        std = cast(tuple[float, float, float], pretrained_cfg["std"])
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(3, 1, 1), persistent=False)

    @override
    def forward(
        self,
        image: jt.Float[torch.Tensor, "batch 3 height width"],
    ) -> jt.Float[torch.Tensor, "batch 3 height width"]:
        """
        Normalizes an image batch.

        Args:
            image: input image batch with values in [0, 255].

        Returns:
            normalized image batch.
        """
        return (image / 255.0 - self.mean) / self.std
