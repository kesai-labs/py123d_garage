# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
# Adapted from kesai-labs/lead (MIT License).

"""The auxiliary perspective heads' shared part: output size, the depth output's scale, loss and metrics."""

from __future__ import annotations

import jaxtyping as jt
import torch
import torch.nn.functional as F
import torchmetrics.functional
from torch import nn

from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig, PerspectiveHeadConfig

# Cap of the depth head's log(1 + depth) output: about 1100 m, so a wild logit stays finite in bfloat16.
_MAX_LOG_DEPTH = 7.0


def depth_m(log_depth: torch.Tensor) -> torch.Tensor:
    """
    The depth head's log(1 + depth) in meters, clamped to the range the head can mean (0 to ~1100 m).

    Args:
        log_depth: the depth head's prediction.

    Returns:
        the depth in meters.
    """
    return torch.expm1(log_depth.float().clamp(0.0, _MAX_LOG_DEPTH))


class PerspectiveDecoder(nn.Module):
    """
    A perspective semantic or depth auxiliary head: a subclass turns one camera row's image feature grid into the
    output map, this class holds what the heads share.
    """

    def __init__(self, config: BevPolicyConfig, modality: str):
        """
        Initializes the shared part.

        Args:
            config: the policy's config.
            modality: "semantic" or "depth".
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        assert modality in ("semantic", "depth"), f"Unknown perspective modality: {modality}"
        self._config = config
        self._modality = modality
        self._head: PerspectiveHeadConfig = (
            config.semantic_segmentation_config if modality == "semantic" else config.depth_config
        )

    def output_size(self) -> tuple[int, int]:
        """
        Height and width of the head's output and labels.

        Returns:
            one camera row's size divided by perspective_downsample_factor: the heads decode each frame on its own.
        """
        camera = self._config.camera_config
        num_rows = 1 + camera.num_past_camera_rows if camera.past_camera_offset_us else 1
        factor = self._head.perspective_downsample_factor
        return camera.image_height // num_rows // factor, camera.image_width // factor

    def finish(
        self,
        output: jt.Float[torch.Tensor, "batch channels height width"],
    ) -> jt.Float[torch.Tensor, "batch ..."]:
        """
        Turns a subclass's map at the output size into the prediction.

        Args:
            output: class logits for "semantic", or one channel of log(1 + depth) for "depth".

        Returns:
            the class logits, or log(1 + depth) without its channel dimension, unclamped so the loss keeps its
            gradient everywhere; depth_m gives the meters.
        """
        if self._modality == "depth":
            return output.squeeze(1).float()
        return output

    def compute_loss(
        self,
        predictions: jt.Float[torch.Tensor, "batch ..."],
        label: jt.Shaped[torch.Tensor, "batch height width"],
    ) -> dict[str, torch.Tensor]:
        """
        Computes the loss for the decoder's modality.

        Args:
            predictions: prediction tensor from forward.
            label: ground-truth image, class indices for "semantic" or depth values for "depth".

        Returns:
            dictionary of unweighted losses.
        """
        if self._modality == "semantic":
            ignore_index = self._config.semantic_segmentation_config.semantic_ignore_index
            loss_value = F.cross_entropy(
                predictions.float(),
                label.long(),
                ignore_index=-100 if ignore_index is None else ignore_index,
            )
        else:
            # Depth 0 marks a pixel without a label, such as a LiDAR label's sky. L1 in log(1 + depth): a far pixel's
            # error counts by its share of the distance, so the unbounded LiDAR depths do not drown the near field.
            labelled = label > 0
            error = (predictions.float() - torch.log1p(label.float())).abs()
            loss_value = (error * labelled).sum() / labelled.sum().clamp(min=1)

        return {f"loss_{self._modality}": loss_value}

    def compute_metrics(
        self,
        predictions: jt.Float[torch.Tensor, "batch ..."],
        label: jt.Shaped[torch.Tensor, "batch height width"],
    ) -> dict[str, torch.Tensor]:
        """
        Computes mIoU and macro F1 for "semantic", or MAE for "depth".

        Args:
            predictions: prediction tensor from forward.
            label: ground-truth image, class indices for "semantic" or depth values for "depth".

        Returns:
            dictionary of scalar metric tensors.
        """
        if self._modality == "semantic":
            num_classes = self._config.semantic_segmentation_config.num_semantic_classes
            ignore_index = self._config.semantic_segmentation_config.semantic_ignore_index
            return {
                "semantic_miou": torchmetrics.functional.jaccard_index(
                    predictions.float(),
                    label.long(),
                    task="multiclass",
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                ),
                "semantic_f1": torchmetrics.functional.f1_score(
                    predictions.float(),
                    label.long(),
                    task="multiclass",
                    num_classes=num_classes,
                    average="macro",
                    ignore_index=ignore_index,
                ),
            }
        labelled = label > 0
        return {
            "depth_mae": ((depth_m(predictions) - label.float()).abs() * labelled).sum() / labelled.sum().clamp(min=1),
        }
