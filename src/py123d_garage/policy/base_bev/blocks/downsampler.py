# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The down-sampling of the BEV cells to the planning grid, which the BEV encoders share."""

from __future__ import annotations

from timm.layers.norm import LayerNorm2d
from timm.models.resnet import BasicBlock
from torch import nn

# Residual blocks of each stride-2 stage that takes the BEV cells down to the planning grid.
_BLOCKS_PER_DOWNSAMPLING_STAGE = 2


class BevDownsampler(nn.Sequential):
    """
    Takes the BEV cells down to the planning grid: per stride-2 stage, ResNet basic blocks. LayerNorm over each cell's
    channels, the default, depends on neither the batch nor the grid, so training and evaluation normalize alike.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_stages: int,
        norm_layer: type[nn.Module] = LayerNorm2d,
        act_layer: type[nn.Module] = nn.SiLU,
    ) -> None:
        """
        Initializes the stages; the last one widens to out_channels.

        Args:
            in_channels: channels of the BEV cells.
            out_channels: channels of the planning grid.
            num_stages: stride-2 stages, log2 of the BEV grid over the planning grid.
            norm_layer: the norm of the blocks and their shortcuts, built from the channel count.
            act_layer: the blocks' activation.
        """
        blocks: list[nn.Module] = []
        channels = in_channels
        for stage in range(num_stages):
            stage_channels = out_channels if stage == num_stages - 1 else in_channels
            blocks.append(
                BasicBlock(
                    channels,
                    stage_channels,
                    stride=2,
                    downsample=nn.Sequential(
                        nn.Conv2d(channels, stage_channels, 1, stride=2, bias=False),
                        norm_layer(stage_channels),
                    ),
                    norm_layer=norm_layer,
                    act_layer=act_layer,
                ),
            )
            blocks += [
                BasicBlock(stage_channels, stage_channels, norm_layer=norm_layer, act_layer=act_layer)
                for _ in range(_BLOCKS_PER_DOWNSAMPLING_STAGE - 1)
            ]
            channels = stage_channels
        super().__init__(*blocks)
