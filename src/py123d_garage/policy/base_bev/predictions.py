# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The BEV policies' typed prediction bundle."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import torch
from py123d.geometry import Point2DIndex, PoseSE2Index
from typing_extensions import override

from py123d_garage.api.abstract_policy_tensors import AbstractPredictions
from py123d_garage.policy.base_bev.perception_decoder.bev_centernet_decoder import (
    CenterNetBoundingBoxPrediction,
)
from py123d_garage.policy.base_bev.perception_decoder.detr_decoder import DetrBoxPrediction


@dataclass(frozen=True)
class BevPredictions(AbstractPredictions):
    """The output tensors of a BEV policy; fields of disabled heads are None."""

    # Planning decoder output per pose, (x, y, yaw) first; while autograd is on, the path points follow the poses.
    trajectory: jt.Float[torch.Tensor, "*batch poses columns"] | None = None
    # (x, y, route heading) of the route points ahead; only set when autograd is off.
    path: jt.Float[torch.Tensor, "*batch path_points 3"] | None = None
    # The action decoder's waypoint columns; set only outside autograd and when it predicts waypoints.
    waypoints: jt.Float[torch.Tensor, "*batch poses 3"] | None = None
    # The action decoder's unicycle rollout columns; set only outside autograd.
    rollout: jt.Float[torch.Tensor, "*batch poses 3"] | None = None
    # Perspective semantic logits.
    semantic: (
        jt.Float[
            torch.Tensor,
            "*batch semantic_classes semantic_height semantic_width",
        ]
        | None
    ) = None
    # Perspective log(1 + depth in meters), unclamped; perspective_decoder.depth_m gives the meters.
    depth: jt.Float[torch.Tensor, "*batch semantic_height semantic_width"] | None = None
    # BEV semantic logits, (batch, frames, ...): the current frame alone, or in training with
    # bev_semantic_config.supervise_past_frames every camera frame oldest first; current_frame drops the frames.
    bev_semantic: jt.Float[torch.Tensor, "*batch_frames bev_classes bev_height bev_width"] | None = None
    # CenterNet box head outputs, (batch, frames, ...), as bev_semantic by its own gate.
    boxes: CenterNetBoundingBoxPrediction | None = None
    # DETR decoder outputs on the image features; set only in training.
    image_detr: DetrBoxPrediction | None = None

    def current_frame(self) -> BevPredictions:
        """
        The predictions with the BEV semantic and CenterNet outputs of the current frame alone, without the frame
        dimension, as the visualization reads them.

        Returns:
            the predictions.
        """
        return dataclasses.replace(
            self,
            bev_semantic=None if self.bev_semantic is None else self.bev_semantic[:, -1],
            boxes=None if self.boxes is None else self.boxes.apply(lambda tensor: tensor[:, -1]),
        )

    @property
    @override
    def ego_trajectory_xy(self) -> jt.Float[torch.Tensor, "*batch poses 2"]:
        """Inherited, see superclass."""
        assert self.trajectory is not None, "The planning decoder is disabled, so there is no ego trajectory!"
        return self.trajectory[..., : len(Point2DIndex)]

    @property
    @override
    def ego_trajectory_se2(self) -> jt.Float[torch.Tensor, "*batch poses 3"]:
        """Inherited, see superclass."""
        assert self.trajectory is not None, "The planning decoder is disabled, so there is no ego trajectory!"
        return self.trajectory[..., : len(PoseSE2Index)]

    @property
    @override
    def plan_outputs(self) -> dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        outputs = {"waypoints": self.waypoints, "rollout": self.rollout, "path": self.path}
        return {name: output for name, output in outputs.items() if output is not None}

    @property
    @override
    def current_boxes_vehicle_system(self) -> list[jt.Float32[npt.NDArray[np.float32], "_ 8"]] | None:
        """Inherited, see superclass."""
        current_boxes = self.current_frame().boxes
        return None if current_boxes is None else current_boxes.pred_bounding_box_vehicle_system
