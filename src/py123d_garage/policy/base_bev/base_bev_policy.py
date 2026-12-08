# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The base of the BEV policies: everything but how a policy turns its sensors into BEV features. The perception heads
(perspective semantic and depth, image DETR, BEV semantic map, CenterNet), the planning decoder, the features, labels and
store, the losses, metrics, visualization and the training callbacks are shared; a policy brings its BEV encoder.

The store holds the BEV labels past the BEV grid and every box of the scene, so a training sample can be seen from an ego
frame shifted sideways and turned (camera_rotate_shift_probability), with planning labels that lead back to the logged
drive.
"""

from __future__ import annotations

import abc
import logging
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Generic, Protocol, TypeVar, cast, runtime_checkable

import jaxtyping as jt
import lightning as L
import torch
import torch.nn.functional as F
from py123d.api import SceneAPI
from py123d.geometry import BoundingBoxSE2Index, PoseSE2Index
from torch import nn
from typing_extensions import override

from py123d_garage.api.abstract_offline_data_source_config import HAS_BOX_ANNOTATIONS
from py123d_garage.api.abstract_policy import (
    AbstractPolicy,
    CacheTensorSpec,
    CameraAugmentation,
    normalize_loss_weights,
)
from py123d_garage.api.abstract_policy_tensors import NavigationConditioning
from py123d_garage.cache.codec import (
    JpegCodec,
    Png16Codec,
    PngCodec,
    ZlibCodec,
)
from py123d_garage.common.config_help.import_string import import_string
from py123d_garage.config.schema.policy.base_bev_config import (
    ActionConfig,
    BaseBevEncoderConfig,
    BevPolicyConfig,
    PerspectiveHeadConfig,
    PlanningConditioningConfig,
)
from py123d_garage.datatypes.tensor import TensorBundle
from py123d_garage.policy.base_bev.bev_encoder import AttentionLayout, BaseBevEncoder, BevEncoding
from py123d_garage.policy.base_bev.blocks.camera_embedding import CameraEmbedding
from py123d_garage.policy.base_bev.camera_rotate_shift import (
    AGENT_BOXES,
    BOX_LABEL_COLUMN,
    BOX_LIDAR_POINTS_COLUMN,
    BOX_SPEED_COLUMN,
    BOX_TRACK_COLUMN,
    HIGH_SPEED_SHIFT_M,
    LOW_SPEED_SHIFT_M,
    MAX_YAW_DEG,
    NUM_BOX_COLUMNS,
    WIDE_BEV_SEMANTIC,
    WIDE_MARGIN_X_M,
    WIDE_MARGIN_Y_M,
    RotateShiftFeatures,
    RotateShiftLabels,
    boxes_with_lidar_points,
    camera_row_boxes,
    center_net_labels,
    comes_closer_to_agents,
    draw_camera_rotate_shift,
    image_detr_labels_from_boxes,
    logged_bev_from_moved_bev,
    moved_bev_semantic,
    moved_boxes,
    moved_navigation,
    recovery_labels,
    recovery_planning_labels,
    reverses,
)
from py123d_garage.policy.base_bev.features import (
    BevCameraGeometryFeatures,
    build_acceleration_vector,
    build_camera_feature,
    build_camera_geometry,
    build_ego_history,
    build_velocity,
    build_velocity_vector,
    camera_frame_rows,
    camera_resize_name,
)
from py123d_garage.policy.base_bev.labels import (
    DEPTH_STEP_M,
    BevLabels,
    box_lidar_points,
    box_track_tokens,
    build_bev_labels,
    build_past_boxes_and_rasters,
    build_path_label,
    build_perspective_labels,
    build_trajectory_label,
    depth_codes_to_m,
    extract_relative_bounding_boxes,
    merge_semantic_classes,
)
from py123d_garage.policy.base_bev.perception_decoder.bev_centernet_decoder import (
    CenterNetBoundingBoxPrediction,
    CenterNetDecoder,
    CenterNetLabels,
)
from py123d_garage.policy.base_bev.perception_decoder.bev_semantic_decoder import (
    BEVSemanticDecoder,
    BevSemanticLabels,
)
from py123d_garage.policy.base_bev.perception_decoder.cnn_perspective_decoder import CnnPerspectiveDecoder
from py123d_garage.policy.base_bev.perception_decoder.detr_decoder import (
    DetrBoxLabels,
    DetrBoxPrediction,
    DetrDecoder,
)
from py123d_garage.policy.base_bev.perception_decoder.linear_perspective_decoder import LinearPerspectiveDecoder
from py123d_garage.policy.base_bev.perception_decoder.perspective_decoder import (
    PerspectiveDecoder,
)
from py123d_garage.policy.base_bev.planning_decoder.flow_planning_decoder import (
    ROLLOUT_COLUMNS,
    WAYPOINT_COLUMNS,
)
from py123d_garage.policy.base_bev.planning_decoder.regression_planning_decoder import (
    RegressionPlanningDecoder,
)
from py123d_garage.policy.base_bev.planning_decoder.unicycle import fit_actions
from py123d_garage.policy.base_bev.predictions import BevPredictions
from py123d_garage.policy.base_bev.training_callbacks import (
    AttentionStatisticsCallback,
    HeadGradientCallback,
    ImageTokenScaleCallback,
    NormStatisticsCallback,
    PlannerStatisticsCallback,
    SpeedGainCallback,
)
from py123d_garage.policy.base_bev.visualization import (
    bev_semantic_classes_of,
    ego_box_of,
    ego_frame_route_of,
    ground_truth_boxes_of,
    render_bev_maps,
    render_ground_truth,
    render_prediction,
)
from py123d_garage.py123d_help.scene_readers import anchor_ego_state_se3

LOG = logging.getLogger(__name__)

ConfigT = TypeVar("ConfigT", bound=BevPolicyConfig)
EncoderT = TypeVar("EncoderT", bound=BaseBevEncoder)
# What the streaming forward keeps of each frame for the later calls, e.g. its image features.
FrameT = TypeVar("FrameT")
BundleT = TypeVar("BundleT", bound=TensorBundle)


def _frames_as_rows(
    labels: BundleT | None,
    num_frames: int,
) -> BundleT | None:
    """
    The last num_frames frames of batched per-frame labels as batch rows, as the head predicted them.

    Args:
        labels: (batch, frames, ...) labels, the current frame last.
        num_frames: the frames the head predicted, the current frame last.

    Returns:
        the (batch x num_frames, ...) labels; None for None.
    """
    if labels is None:
        return None
    return labels.apply(lambda tensor: tensor[:, -num_frames:].flatten(0, 1))


@runtime_checkable
class _TaskHead(Protocol):
    """A decoder that scores its own prediction against its label."""

    def compute_loss(self, predictions: Any, label: Any, /) -> dict[str, torch.Tensor]:
        """
        Computes the head's losses.

        Args:
            predictions: the head's prediction.
            label: the head's label.

        Returns:
            scalar losses by name.
        """
        ...

    def compute_metrics(self, predictions: Any, label: Any, /) -> dict[str, torch.Tensor]:
        """
        Computes the head's quality metrics.

        Args:
            predictions: the head's prediction.
            label: the head's label.

        Returns:
            scalar metrics by name.
        """
        ...


def _predicted_rows(
    label: jt.Shaped[torch.Tensor, "*batch height width"] | None,
    prediction: jt.Shaped[torch.Tensor, "*batch ..."] | None,
) -> jt.Shaped[torch.Tensor, "*batch rows width"] | None:
    """
    The rows of a perspective label the prediction covers: the bottom (current) camera row, or the whole canvas.

    Args:
        label: the label over the whole canvas.
        prediction: the head's prediction, one row or the canvas high.

    Returns:
        the label's bottom rows as many as the prediction has.
    """
    if label is None or prediction is None:
        return label
    return label[..., -prediction.shape[-2] :, :]


def conditioned_target_points(
    navigation: NavigationConditioning,
    conditioning: PlanningConditioningConfig,
    required_target_point_distances_m: list[float],
    per_point_dropout: torch.Tensor | None,
    *,
    training: bool,
) -> torch.Tensor:
    """
    The target points the planning decoder reads: in training with lateral noise along the route normal and dropout
    (NaN), at inference without the points the deployment does not serve.

    Args:
        navigation: batched navigation conditioning, target points (batch, points, 2) and their route headings.
        conditioning: the planning conditioning config.
        required_target_point_distances_m: the distance of each target point.
        per_point_dropout: the dropout chance of each point (points,) when it is scheduled per point or per epoch,
            else None for the config's single probability.
        training: whether the policy trains.

    Returns:
        target points (batch, points, 2), NaN where dropped or not served.
    """
    target_points = navigation.target_points
    target_point_lateral_noise_std_m = conditioning.target_point_lateral_noise_std_m
    target_point_lateral_noise_max_m = conditioning.target_point_lateral_noise_max_m
    if training and (target_point_lateral_noise_std_m > 0.0 or target_point_lateral_noise_max_m > 0.0):
        target_point_headings = navigation.target_point_headings
        route_left_normals = torch.stack(
            [-torch.sin(target_point_headings), torch.cos(target_point_headings)],
            dim=-1,
        )
        noise_shape = target_point_headings.shape
        if conditioning.target_point_lateral_noise_correlated:
            noise_shape = (*noise_shape[:-1], 1)
        if target_point_lateral_noise_max_m > 0.0:
            target_point_lateral_offsets_m = target_point_lateral_noise_max_m * (
                2.0
                * torch.rand(
                    noise_shape,
                    device=target_point_headings.device,
                    dtype=target_point_headings.dtype,
                )
                - 1.0
            )
        else:
            target_point_lateral_offsets_m = target_point_lateral_noise_std_m * torch.randn(
                noise_shape,
                device=target_point_headings.device,
                dtype=target_point_headings.dtype,
            )
        target_point_lateral_offsets_m = target_point_lateral_offsets_m.expand_as(target_point_headings)
        target_points = target_points + target_point_lateral_offsets_m.unsqueeze(-1) * route_left_normals
    dropout = conditioning.target_point_dropout_probability
    if training and per_point_dropout is not None:
        dropped = torch.rand(target_points.shape[:2], device=target_points.device) < per_point_dropout
        target_points = target_points.masked_fill(dropped[..., None], torch.nan)
    elif dropout >= 1.0:
        target_points = torch.full_like(target_points, torch.nan)
    elif training and dropout > 0.0:
        dropped = torch.rand(target_points.shape[:2], device=target_points.device) < dropout
        target_points = target_points.masked_fill(dropped[..., None], torch.nan)
    served = conditioning.test_time_target_point_distances_m
    if not training and served is not None:
        unserved = torch.tensor(
            [distance_m not in served for distance_m in required_target_point_distances_m],
            device=target_points.device,
        )
        target_points = target_points.masked_fill(unserved[None, :, None], torch.nan)
    return target_points


def _epochs_passed(after_epochs: int | None, epoch: int) -> bool:
    """
    Whether a change scheduled after a number of epochs applies in an epoch.

    Args:
        after_epochs: epochs after which the change applies; None for never.
        epoch: the epoch asked about.

    Returns:
        true from the epoch after_epochs on.
    """
    return after_epochs is not None and epoch >= after_epochs


def _gate_gradient(
    tensor: jt.Float[torch.Tensor, "*shape"],
    gate: jt.Float[torch.Tensor, ""],
) -> jt.Float[torch.Tensor, "*shape"]:
    """
    Returns the tensor as is but scales its gradient by gate.

    Args:
        tensor: the tensor to pass on.
        gate: factor on the gradient that flows back through the tensor.

    Returns:
        the tensor, with the same values.
    """
    detached = tensor.detach()
    return detached + gate * (tensor - detached)


class BaseBevPolicy(
    AbstractPolicy[BevCameraGeometryFeatures, BevLabels, BevPredictions],
    Generic[ConfigT, EncoderT, FrameT],
):
    """
    A BEV encoder with a planning decoder and auxiliary perception heads; a policy brings the encoder (build_bev_encoder)
    and how it runs on the features (encode, stream).
    """

    bev_encoder: EncoderT

    def __init__(self, config: ConfigT):
        """
        Stores the config; build_model creates the modules.

        Args:
            config: the policy's BEV config block.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self._config: ConfigT = config
        # Set by _freeze_due_parts; a frozen part stays frozen.
        self._bev_encoder_frozen = False
        self._perception_heads_frozen = False
        grid = config.lidar_config
        self._wide_min_x_m = grid.bev_min_x_m - WIDE_MARGIN_X_M
        self._wide_max_x_m = grid.bev_max_x_m + WIDE_MARGIN_X_M
        self._wide_min_y_m = grid.bev_min_y_m - WIDE_MARGIN_Y_M
        self._wide_max_y_m = grid.bev_max_y_m + WIDE_MARGIN_Y_M
        self._wide_config: ConfigT = replace(
            config,
            lidar_config=replace(
                grid,
                bev_min_x_m=self._wide_min_x_m,
                bev_max_x_m=self._wide_max_x_m,
                bev_min_y_m=self._wide_min_y_m,
                bev_max_y_m=self._wide_max_y_m,
            ),
            box_detection_config=replace(config.box_detection_config, detect_boxes=False),
            # Only the wide BEV semantic raster is built from this config; the DETR head would need the boxes it drops.
            image_detr_config=replace(config.image_detr_config, use_detr=False),
        )
        # The last cached-tensor dict a perturbation was drawn for, so build_labels moves the labels by the same one.
        self._drawn: tuple[dict[str, torch.Tensor], torch.Tensor] | None = None
        self._rotate_shift_on = torch.tensor(config.camera_rotate_shift_after_epochs == 0).share_memory_()
        if self._perturbs:
            self._check_moved_grids_stay_stored()

    @property
    def _perturbs(self) -> bool:
        """Whether training samples are drawn from a moved ego frame at all."""
        return self._config.camera_rotate_shift_probability > 0.0

    def _check_moved_grids_stay_stored(self) -> None:
        """
        Checks that the stored BEV labels, which reach a margin past the grid, cover the grid of every moved frame.

        Raises:
            ValueError: if the largest shift and turn move a grid corner past the stored labels.
        """
        grid = self._config.lidar_config
        corners = torch.tensor(
            [
                [x_m, y_m]
                for x_m in (grid.bev_min_x_m, grid.bev_max_x_m)
                for y_m in (grid.bev_min_y_m, grid.bev_max_y_m)
            ],
        )
        # The largest draws: the high-speed shift and the yaw bound, each alone.
        max_shift_m = max(LOW_SPEED_SHIFT_M, HIGH_SPEED_SHIFT_M)
        max_yaw_rad = math.radians(MAX_YAW_DEG)
        for lateral_shift_m in (-max_shift_m, max_shift_m):
            for yaw_rad in (-max_yaw_rad, max_yaw_rad):
                logged_corners = (
                    logged_bev_from_moved_bev(torch.tensor([lateral_shift_m, yaw_rad]))[:2, :2] @ corners.T
                ).T
                logged_corners[:, 1] += lateral_shift_m
                if not (
                    self._wide_min_x_m <= float(logged_corners[:, 0].min())
                    and float(logged_corners[:, 0].max()) <= self._wide_max_x_m
                    and self._wide_min_y_m <= float(logged_corners[:, 1].min())
                    and float(logged_corners[:, 1].max()) <= self._wide_max_y_m
                ):
                    raise ValueError(
                        f"a BEV grid shifted by {lateral_shift_m} m and turned by {math.degrees(yaw_rad)} deg leaves "
                        f"the stored BEV labels, which end {WIDE_MARGIN_X_M} m (x) and {WIDE_MARGIN_Y_M} m (y) "
                        f"past the grid.",
                    )

    @property
    @override
    def policy_config(self) -> ConfigT:
        """Inherited, see superclass."""
        return self._config

    @property
    @abc.abstractmethod
    def bev_encoder_config(self) -> BaseBevEncoderConfig:
        """The BEV encoder section of the policy's config."""

    @abc.abstractmethod
    def build_bev_encoder(self, vision_encoder_pretrained: bool) -> EncoderT:
        """
        Builds the policy's BEV encoder.

        Args:
            vision_encoder_pretrained: start the image encoder from its pretrained weights.

        Returns:
            the BEV encoder.
        """

    @abc.abstractmethod
    def encode(
        self,
        features: BevCameraGeometryFeatures,
    ) -> BevEncoding:
        """
        Runs the BEV encoder on the whole canvas.

        Args:
            features: batched feature bundle.

        Returns:
            every frame's BEV (the current frame's alone unless a BEV head supervises the past) and image features,
            the last-stage registers and the image features of every frame and view, which the image DETR decoder
            reads.
        """

    @abc.abstractmethod
    def stream(
        self,
        features: BevCameraGeometryFeatures,
        past_frames: list[FrameT],
    ) -> tuple[BevEncoding, FrameT]:
        """
        Runs the BEV encoder on the current frame and what earlier calls kept of the past frames.

        Args:
            features: batched feature bundle; camera_feature is the canvas or just its current (bottom) row.
            past_frames: what earlier calls returned of the frames 1, 2, ... times past_camera_offset_us back, nearest
                first; fewer at the start of a rollout.

        Returns:
            the current frame's BEV, image features and last-stage registers, and what the later calls keep of the
            current frame.
        """

    def build_lidar_feature(self, scene_api: SceneAPI, cached: dict[str, torch.Tensor]) -> torch.Tensor | None:
        """
        The LiDAR raster of a BEV encoder that reads one; None by default.

        Args:
            scene_api: scene anchored at the current frame.
            cached: the sample's cached tensors.

        Returns:
            the raster, or None.
        """
        del scene_api, cached
        return None

    def image_token_projections(self) -> list[nn.Module]:
        """
        The projections of the image feature levels to the BEV encoder's token width, one per level.

        Returns:
            the projections whose outputs the image token scale callback measures; empty for none.
        """
        return self.bev_encoder.image_token_projections()

    def self_attention_layout(self) -> AttentionLayout | None:
        """
        The token stream of the BEV encoder's self-attention blocks.

        Returns:
            the grids and registers of the stream; None for an encoder without self-attention blocks.
        """
        return self.bev_encoder.self_attention_layout()

    def planning_decoder_modules(self) -> list[nn.Module]:
        """
        The planning decoder's modules, which the attention statistics measure; the DETR decoder builds its layers
        alike but is not the planner.

        Returns:
            every module of the planning decoder; empty without it.
        """
        planning_decoder = self._modules.get("planning_decoder")
        return [] if planning_decoder is None else list(planning_decoder.modules())

    @override
    def get_training_callbacks(self) -> list[L.Callback]:
        """
        The speed gain, the planning decoder's statistics, the image token scale, the attention statistics, what every
        LayerNorm receives and the heads' gradients into the encoder's outputs, once per epoch, and the BEV encoder's own
        callbacks.

        Returns:
            the callbacks.
        """
        planner = (
            [PlannerStatisticsCallback(self._config.planning_config.restart_epoch)]
            if self._config.planning_config.use_planning_decoder
            else []
        )
        return [
            SpeedGainCallback(self._config),
            *planner,
            ImageTokenScaleCallback(),
            AttentionStatisticsCallback(),
            NormStatisticsCallback(),
            HeadGradientCallback(),
            *self.bev_encoder.training_callbacks(),
        ]

    @override
    def build_model(self, from_local_checkpoint: bool) -> None:
        """Builds the BEV encoder and every config-enabled head."""
        config = self._config
        self.bev_encoder = self.build_bev_encoder(
            self.bev_encoder_config.vision_encoder_pretrained and not from_local_checkpoint,
        )

        if config.semantic_segmentation_config.use_semantic:
            self.semantic_decoder = self._perspective_decoder(
                config.semantic_segmentation_config,
                config.semantic_segmentation_config.num_semantic_classes,
                "semantic",
            )

        if config.depth_config.use_depth:
            self.depth_decoder = self._perspective_decoder(config.depth_config, 1, "depth")

        if config.image_detr_config.use_detr:
            self.image_detr_context = CameraEmbedding(config, self.bev_encoder.num_image_features)
            self.image_detr_decoder = DetrDecoder(
                config=config,
                detr_config=config.image_detr_config,
                in_channels=self.bev_encoder.num_image_features,
            )

        if config.bev_semantic_config.use_bev_semantic:
            self.bev_semantic_decoder = BEVSemanticDecoder(config)

        if config.box_detection_config.detect_boxes:
            self.center_net_decoder = CenterNetDecoder(config)

        if config.planning_config.use_planning_decoder:
            self.planning_decoder = self._new_planning_decoder()
            if config.planning_config.restart_epoch is not None:
                # A tensor so the recorded step sees updates; 1 lets planning gradients into the BEV encoder, 0 stops them.
                self.register_buffer("planning_gradient_gate", torch.ones(()), persistent=False)
        self._freeze_due_parts(epoch=0)
        conditioning = config.planning_conditioning_config
        if conditioning.unconditional_epochs or conditioning.target_point_dropout_probabilities is not None:
            # The epoch's dropout per target point; a tensor so the recorded step sees each epoch's value.
            self.register_buffer(
                "target_point_dropout",
                torch.ones(len(config.required_target_point_distances_m))
                if conditioning.unconditional_epochs
                else torch.tensor(conditioning.target_point_dropout_probabilities),
                persistent=False,
            )

    def _new_planning_decoder(self) -> RegressionPlanningDecoder:
        """
        Builds the planning decoder named by planning_decoder_target on the BEV encoder's channels.

        Returns:
            the planning decoder.
        """
        config = self._config
        planning_decoder_class: type[RegressionPlanningDecoder] = import_string(
            config.planning_config.planning_decoder_target,
        )
        return planning_decoder_class(
            input_bev_channels=self.bev_encoder.num_lidar_features,
            config=config,
            input_register_channels=self.bev_encoder.num_register_features,
            num_registers=self.bev_encoder_config.num_fusion_registers,
        )

    @override
    def on_train_epoch_start(self, epoch: int) -> list[torch.nn.Parameter]:
        """
        Freezes the parts whose freeze epoch has come, switches the camera rotate-shift on from its start epoch, sets the
        epoch's target point dropout and restarts the planning decoder at the restart epoch.
        """
        self._freeze_due_parts(epoch)
        if self._perturbs:
            self._rotate_shift_on.fill_(epoch >= self._config.camera_rotate_shift_after_epochs)
            LOG.info(f"Camera rotate-shift {'on' if bool(self._rotate_shift_on) else 'off'} in epoch {epoch}.")
        conditioning = self._config.planning_conditioning_config
        if conditioning.unconditional_epochs or conditioning.target_point_dropout_probabilities is not None:
            num_target_points = len(self._config.required_target_point_distances_m)
            if epoch < conditioning.unconditional_epochs:
                dropout = [1.0] * num_target_points
            elif conditioning.target_point_dropout_probabilities is not None:
                dropout = conditioning.target_point_dropout_probabilities
            else:
                dropout = [conditioning.target_point_dropout_probability] * num_target_points
            cast(torch.Tensor, self.target_point_dropout).copy_(torch.tensor(dropout))
            LOG.info(f"Target point dropout {dropout} in epoch {epoch}.")
        restart_epoch = self._config.planning_config.restart_epoch
        if restart_epoch is None or not self._config.planning_config.use_planning_decoder:
            return []
        cast(torch.Tensor, self.planning_gradient_gate).fill_(float(epoch >= restart_epoch))
        if epoch != restart_epoch:
            return []
        fresh_state = self._new_planning_decoder().state_dict()
        with torch.no_grad():
            for name, tensor in self.planning_decoder.state_dict().items():
                tensor.copy_(fresh_state[name].to(tensor.device))
        LOG.info(f"Restarted the planning decoder at epoch {epoch}; the BEV encoder now takes its gradient.")
        return list(self.planning_decoder.parameters())

    def _freeze_due_parts(self, epoch: int) -> None:
        """
        Freezes the BEV encoder and the perception heads from their freeze epochs on: no gradient, eval mode, and the
        heads are skipped in training.

        Args:
            epoch: the epoch about to start; 0 when the model is built.
        """
        freeze_bev_encoder = (
            _epochs_passed(self.bev_encoder_config.freeze_bev_encoder_after_epochs, epoch)
            and not self._bev_encoder_frozen
        )
        freeze_perception_heads = (
            _epochs_passed(self._config.freeze_perception_heads_after_epochs, epoch)
            and not self._perception_heads_frozen
        )
        if freeze_bev_encoder:
            self.bev_encoder.requires_grad_(False)
            self._bev_encoder_frozen = True
            LOG.info(f"Froze the BEV encoder at epoch {epoch}.")
        if freeze_perception_heads:
            for head in self._perception_heads():
                head.requires_grad_(False)
            self._perception_heads_frozen = True
            LOG.info(f"Froze the perception heads at epoch {epoch}; training skips them.")
        if freeze_bev_encoder or freeze_perception_heads:
            # The frozen parts leave training mode.
            self.train(self.training)

    def _perception_heads(self) -> list[torch.nn.Module]:
        """
        The built perception heads with the top-down path.

        Returns:
            the heads.
        """
        heads = [
            cast(torch.nn.Module, self._modules[name])
            for name in (
                "semantic_decoder",
                "depth_decoder",
                "image_detr_context",
                "image_detr_decoder",
                "bev_semantic_decoder",
                "center_net_decoder",
            )
            if name in self._modules
        ]
        top_down = self.bev_encoder.top_down if "bev_encoder" in self._modules else None
        return [*heads, top_down] if top_down is not None else heads

    def _runs_perception(self) -> bool:
        """Whether the perception heads run: always but in training once they are frozen."""
        return not (self.training and self._perception_heads_frozen)

    @override
    def train(self: SelfBevPolicyT, mode: bool = True) -> SelfBevPolicyT:
        """Keeps a frozen BEV encoder and frozen perception heads in eval mode so their norms and dropouts stay fixed."""
        super().train(mode)
        if self._bev_encoder_frozen:
            self.bev_encoder.eval()
        if self._perception_heads_frozen:
            for head in self._perception_heads():
                head.eval()
        return self

    @override
    def cache_signature(self, dataset: str) -> dict[str, dict[str, str]]:
        """Narrows the camera entries to the dataset's cameras."""
        cameras = self._config.camera_config.input_cameras[dataset]
        input_cameras = str([camera_id.name for camera_id in cameras])
        signature = {tensor_name: dict(fields) for tensor_name, fields in super().cache_signature(dataset).items()}
        for fields in signature.values():
            if "input_cameras" in fields:
                fields["input_cameras"] = input_cameras
        return signature

    @override
    def build_features(
        self,
        scene_api: SceneAPI,
        cached: dict[str, torch.Tensor],
    ) -> RotateShiftFeatures:
        """Inherited, see superclass; from a perturbed BEV frame for some training samples read from the store."""
        config = self._config
        if "camera_feature" in cached and "camera_from_bev" in cached:
            camera_feature = cached["camera_feature"]
            camera_from_bev, camera_model = cached["camera_from_bev"], cached["camera_model"]
        else:
            frame_rows = camera_frame_rows(scene_api, config)
            camera_feature = (
                cached["camera_feature"] if "camera_feature" in cached else build_camera_feature(frame_rows, config)
            )
            camera_from_bev, camera_model = (
                (cached["camera_from_bev"], cached["camera_model"])
                if "camera_from_bev" in cached
                else build_camera_geometry(scene_api, frame_rows, config)
            )
        velocity = cached["velocity"] if "velocity" in cached else build_velocity(scene_api, config)
        perturbation = torch.zeros(2)
        if self.training and AGENT_BOXES in cached and self._perturbs and bool(self._rotate_shift_on):
            perturbation = draw_camera_rotate_shift(float(velocity[0]), config.camera_rotate_shift_probability)
            if bool(perturbation.any()):
                perturbation = self._admissible(scene_api, cached, perturbation)
        self._drawn = (cached, perturbation)
        return RotateShiftFeatures(
            # Older stores hold a non-uint8 dtype.
            camera_feature=camera_feature.to(torch.uint8),
            velocity=velocity,
            # The cameras stay where they were, so the BEV queries of the moved frame read the right pixels.
            camera_from_bev=camera_from_bev @ logged_bev_from_moved_bev(perturbation),
            camera_model=camera_model,
            velocity_vector=cached["velocity_vector"]
            if "velocity_vector" in cached
            else build_velocity_vector(scene_api, config),
            acceleration_vector=cached["acceleration_vector"]
            if "acceleration_vector" in cached
            else build_acceleration_vector(scene_api, config),
            ego_history=(cached["ego_history"] if "ego_history" in cached else build_ego_history(scene_api, config))
            if config.ego_history_num_steps
            else None,
            lidar_feature=self.build_lidar_feature(scene_api, cached),
            camera_rotate_shift=perturbation,
        )

    def _planning_labels(
        self,
        scene_api: SceneAPI,
        cached: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, ActionConfig]:
        """The logged speed, trajectory, path and actions, from the cached tensors where they hold them."""
        config = self._config
        velocity = cached["velocity"] if "velocity" in cached else build_velocity(scene_api, config)
        trajectory = cached["trajectory"] if "trajectory" in cached else build_trajectory_label(scene_api, config)
        path: torch.Tensor | None = None
        path_config = config.planning_config.path_config
        if path_config is not None:
            path = cached["path"] if "path" in cached else build_path_label(scene_api, path_config)
        action_config = config.planning_config.unicycle_action_config
        assert action_config is not None, "the recovery labels are built from the unicycle actions."
        action = (
            cached["action"]
            if "action" in cached
            else fit_actions(trajectory[: config.trajectory_num_steps], velocity[0], action_config)
        )
        return velocity, trajectory, path, action, action_config

    def _admissible(
        self,
        scene_api: SceneAPI,
        cached: dict[str, torch.Tensor],
        perturbation: torch.Tensor,
    ) -> torch.Tensor:
        """
        The drawn perturbation, shrunk until its recovery keeps the logged drive's distance to the other agents.

        A recovery that passes an agent closer than drivers do and closer than the log would teach a tight pass, most
        often next to parked or queueing cars. The draw is halved, then quartered, then dropped. An ego that backs up is
        not perturbed: the recovery is built for driving forward.

        Args:
            scene_api: scene anchored at the current frame.
            cached: the sample's cached tensors, with the stored agent boxes.
            perturbation: drawn (lateral shift in m, yaw in rad).

        Returns:
            the perturbation to use; zeros if no share of it is admissible.
        """
        velocity, trajectory, _, action, action_config = self._planning_labels(scene_api, cached)
        if reverses(trajectory):
            return torch.zeros(2)
        for share in (1.0, 0.5, 0.25):
            candidate = perturbation * share
            recovery_trajectory, _ = recovery_labels(trajectory, action, None, velocity[0], candidate, action_config)
            current_boxes = camera_row_boxes(cached[AGENT_BOXES], self._config.camera_config.num_camera_rows - 1)
            if not comes_closer_to_agents(recovery_trajectory, trajectory, current_boxes, candidate):
                return candidate
        return torch.zeros(2)

    @override
    def build_labels(
        self,
        scene_api: SceneAPI,
        cached: dict[str, torch.Tensor],
    ) -> RotateShiftLabels:
        """Inherited, see superclass; in the frame build_features drew for the same cached tensors, the logged otherwise."""
        config = self._config
        perturbation = torch.zeros(2)
        if self._drawn is not None and self._drawn[0] is cached:
            perturbation = self._drawn[1]

        # No planning labels without the planning decoder: a pretrain, or the store build, which keeps none of them.
        trajectory: torch.Tensor | None = None
        action: torch.Tensor | None = None
        path: torch.Tensor | None = None
        if config.planning_config.use_planning_decoder:
            trajectory = cached["trajectory"] if "trajectory" in cached else build_trajectory_label(scene_api, config)
            path_config = config.planning_config.path_config
            if path_config is not None:
                path = cached["path"] if "path" in cached else build_path_label(scene_api, path_config)
            action_config = config.planning_config.unicycle_action_config
            if action_config is not None:
                if "action" in cached:
                    action = cached["action"]
                else:
                    velocity = cached["velocity"] if "velocity" in cached else build_velocity(scene_api, config)
                    action = fit_actions(trajectory[: config.trajectory_num_steps], velocity[0], action_config)
        recovery_trajectory, recovery_action, recovery_path = trajectory, action, path
        if bool(perturbation.any()):
            velocity, trajectory, path, action, action_config = self._planning_labels(scene_api, cached)
            recovery_trajectory, recovery_path = recovery_labels(
                trajectory,
                action,
                path,
                velocity[0],
                perturbation,
                action_config,
            )
            # The same fit as the logged actions, so the labels agree with each other as the logged ones do.
            recovery_action = fit_actions(
                recovery_trajectory[: config.trajectory_num_steps],
                velocity[0],
                action_config,
            )

        use_bev_semantic = config.bev_semantic_config.use_bev_semantic
        num_rows = self._config.camera_config.num_camera_rows
        # Every camera row's boxes and wide rasters, oldest first; for the store only when built from the scene.
        bev_semantic_wide: torch.Tensor | None = None
        agent_boxes: torch.Tensor | None = None
        wide_rasters: torch.Tensor | None = None
        has_map: torch.Tensor | None = None
        if AGENT_BOXES in cached:
            all_boxes = cached[AGENT_BOXES]
            if use_bev_semantic:
                stored_rasters = cached[WIDE_BEV_SEMANTIC].to(torch.uint8)
                wide_rasters = stored_rasters.view(num_rows, -1, stored_rasters.shape[-1])
                # One flag per sample: the map is the anchor's. The store holds it once per frame its build supervised.
                has_map = cached["bev_semantic_has_map"].reshape(-1)[-1]
            # Set by the training dataset from its source config; True when absent.
            has_box_annotations = cached.get(HAS_BOX_ANNOTATIONS, torch.tensor(True))
        else:
            all_boxes, wide_rasters, has_map, has_box_annotations = self._scene_boxes_and_rasters(
                scene_api,
                use_bev_semantic,
            )
            agent_boxes = all_boxes
            bev_semantic_wide = None if wide_rasters is None else wide_rasters.flatten(0, 1)
        boxes = camera_row_boxes(all_boxes, num_rows - 1)
        wide_raster = None if wide_rasters is None else wide_rasters[-1]

        current_bev_semantic: BevSemanticLabels | None = None
        if wide_raster is not None and has_map is not None:
            current_bev_semantic = BevSemanticLabels(
                bev_semantic=moved_bev_semantic(
                    wide_raster,
                    perturbation,
                    config,
                    self._wide_min_x_m,
                    self._wide_min_y_m,
                ),
                bev_semantic_has_map=has_map,
                bev_semantic_has_box_annotations=has_box_annotations,
            )
        boxes_in_moved_frame = moved_boxes(boxes, perturbation)
        current_center_net = (
            center_net_labels(
                boxes_with_lidar_points(boxes_in_moved_frame, config.box_detection_config.min_lidar_points),
                config,
                has_box_annotations,
            )
            if config.box_detection_config.detect_boxes
            else None
        )
        image_detr: DetrBoxLabels | None = None
        if config.image_detr_config.use_detr:
            # The boxes each camera row sees from the frame the features were drawn in: the cameras stay, the BEV moves.
            camera_from_bev, camera_model = (
                (cached["camera_from_bev"], cached["camera_model"])
                if "camera_from_bev" in cached
                else build_camera_geometry(scene_api, camera_frame_rows(scene_api, config), config)
            )
            moved_geometry = {
                "camera_from_bev": camera_from_bev @ logged_bev_from_moved_bev(perturbation),
                "camera_model": camera_model,
            }
            image_detr = image_detr_labels_from_boxes(
                [
                    boxes_with_lidar_points(
                        moved_boxes(camera_row_boxes(all_boxes, row), perturbation),
                        config.image_detr_config.min_lidar_points,
                    )
                    for row in range(config.camera_config.num_camera_rows)
                ],
                has_box_annotations,
                moved_geometry,
                config,
            )

        past_bev_semantic, past_center_net = self._past_bev_labels(
            all_boxes,
            wide_rasters,
            perturbation,
            has_box_annotations,
            torch.tensor(True) if has_map is None else has_map,
        )
        # Every frame's labels, oldest first and the current frame last; the current one alone without the past gate.
        bev_semantic = (
            None
            if current_bev_semantic is None
            else BevSemanticLabels.collate([*(past_bev_semantic or []), current_bev_semantic])
        )
        center_net = (
            None
            if current_center_net is None
            else CenterNetLabels.collate([*(past_center_net or []), current_center_net])
        )

        # The perspective labels are the cameras', which do not move.
        use_semantic = config.semantic_segmentation_config.use_semantic
        use_depth = config.depth_config.use_depth
        semantic: torch.Tensor | None = None
        depth: torch.Tensor | None = None
        perspective_stored = ("semantic" in cached) if use_semantic else ("depth" in cached)
        if (use_semantic or use_depth) and not perspective_stored:
            semantic, depth = build_perspective_labels(scene_api, config)
        elif use_semantic or use_depth:
            semantic = cached["semantic"] if use_semantic else None
            depth = cached["depth"] if use_depth else None
        if depth is not None:
            # The batch carries what trains, as the 16-bit codes it is: the rows the head predicts, the current one
            # unless the past rows are supervised too. As int32 over the whole canvas the depth label doubled a batch.
            if not config.depth_config.supervise_past_frames:
                depth = depth[..., -(depth.shape[-2] // config.camera_config.num_camera_rows) :, :]
            depth = depth.to(torch.uint16)
        return RotateShiftLabels(
            trajectory=trajectory,
            action=action,
            path=path,
            semantic=semantic,
            depth=depth,
            bev_semantic=bev_semantic,
            center_net=center_net,
            image_detr=image_detr,
            recovery_trajectory=recovery_trajectory,
            recovery_action=recovery_action,
            recovery_path=recovery_path,
            bev_semantic_wide=bev_semantic_wide,
            agent_boxes=agent_boxes,
        )

    def _scene_boxes_and_rasters(
        self,
        scene_api: SceneAPI,
        draw_rasters: bool,
    ) -> tuple[
        jt.Float[torch.Tensor, "num_boxes row_and_columns"],
        jt.UInt8[torch.Tensor, "rows wide_height wide_width"] | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        """
        Every camera row's boxes and, with draw_rasters, wide BEV semantic rasters, built from the scene.

        The rows are oldest first and the current one last, all in the anchor's BEV frame: the map is the anchor's, the
        boxes are where the agents were at each row's time. A track keeps its number across the rows.

        Args:
            scene_api: scene anchored at the current frame.
            draw_rasters: also draw the wide BEV semantic raster of every row.

        Returns:
            the boxes with their camera row in a leading column, the rasters or None, whether the scene has a map (None
            without rasters), and whether the scene annotates boxes.
        """
        ego_state_se3 = anchor_ego_state_se3(scene_api)
        detections = scene_api.get_box_detections_se3_at_iteration(0)
        array, labels, speeds = extract_relative_bounding_boxes(scene_api, ego_state_se3)
        current = (array, labels, speeds, box_track_tokens(detections))
        lidar_points = box_lidar_points(scene_api, detections, ego_state_se3)
        rasters: list[torch.Tensor] = []
        has_map: torch.Tensor | None = None
        frame_rows = camera_frame_rows(scene_api, self._config)
        past_times_us = [frames[0].timestamp.time_us for frames in frame_rows[:-1]]
        past_boxes, past_rasters = (
            build_past_boxes_and_rasters(scene_api, past_times_us, self._wide_config, draw_rasters)
            if past_times_us
            else ([], [])
        )
        if draw_rasters:
            wide_labels, _ = build_bev_labels(scene_api, self._wide_config)
            assert wide_labels is not None
            rasters = [*past_rasters, wide_labels.bev_semantic]
            has_map = wide_labels.bev_semantic_has_map
        tracks: dict[str, int] = {}
        rows: list[torch.Tensor] = []
        for row, (row_array, row_labels, row_speeds, row_tokens) in enumerate([*past_boxes, current]):
            row_boxes = torch.zeros(len(row_labels), 1 + NUM_BOX_COLUMNS)
            row_boxes[:, 0] = row
            row_boxes[:, 1 : 1 + len(BoundingBoxSE2Index)] = torch.as_tensor(row_array, dtype=torch.float32)
            row_boxes[:, 1 + BOX_LABEL_COLUMN] = torch.tensor([int(label) for label in row_labels])
            row_boxes[:, 1 + BOX_SPEED_COLUMN] = torch.as_tensor(row_speeds, dtype=torch.float32)
            # The anchor sweep counts only the current row's boxes; an unknown count passes every filter.
            row_boxes[:, 1 + BOX_LIDAR_POINTS_COLUMN] = (
                torch.as_tensor(lidar_points, dtype=torch.float32) if row == len(past_boxes) else -1.0
            )
            row_boxes[:, 1 + BOX_TRACK_COLUMN] = torch.tensor(
                [-1 if token is None else tracks.setdefault(token, len(tracks)) for token in row_tokens],
                dtype=torch.float32,
            )
            rows.append(row_boxes)
        return (
            torch.cat(rows),
            torch.stack(rasters) if draw_rasters else None,
            has_map,
            torch.tensor(detections is not None),
        )

    def _past_bev_labels(
        self,
        all_boxes: jt.Float[torch.Tensor, "num_boxes row_and_columns"],
        wide_rasters: jt.UInt8[torch.Tensor, "rows wide_height wide_width"] | None,
        perturbation: torch.Tensor,
        has_box_annotations: torch.Tensor,
        has_map: torch.Tensor,
    ) -> tuple[list[BevSemanticLabels] | None, list[CenterNetLabels] | None]:
        """
        The BEV labels of every past camera frame, in the frame build_features drew, when a BEV head supervises them.

        Args:
            all_boxes: every camera row's boxes, the row in the leading column.
            wide_rasters: every camera row's wide BEV semantic raster, oldest first; None without the BEV semantic head.
            perturbation: the rotate-shift of the sample.
            has_box_annotations: whether the source annotates boxes.
            has_map: whether the scene has a map.

        Returns:
            the past frames' BEV semantic and CenterNet labels, oldest first, each None when its head does not supervise
            the past.
        """
        config = self._config
        num_past = self._config.camera_config.num_camera_rows - 1
        semantic_on = config.bev_semantic_config.use_bev_semantic and config.bev_semantic_config.supervise_past_frames
        boxes_on = config.box_detection_config.detect_boxes and config.box_detection_config.supervise_past_frames
        past_bev_semantic: list[BevSemanticLabels] | None = None
        if num_past and semantic_on and wide_rasters is not None:
            past_bev_semantic = [
                BevSemanticLabels(
                    bev_semantic=moved_bev_semantic(
                        raster,
                        perturbation,
                        config,
                        self._wide_min_x_m,
                        self._wide_min_y_m,
                    ),
                    bev_semantic_has_map=has_map,
                    bev_semantic_has_box_annotations=has_box_annotations,
                )
                for raster in wide_rasters[:-1]
            ]
        past_center_net: list[CenterNetLabels] | None = None
        if num_past and boxes_on:
            past_center_net = [
                center_net_labels(
                    boxes_with_lidar_points(
                        moved_boxes(camera_row_boxes(all_boxes, row), perturbation),
                        config.box_detection_config.min_lidar_points,
                    ),
                    config,
                    has_box_annotations,
                )
                for row in range(num_past)
            ]
        return past_bev_semantic, past_center_net

    @override
    def session_cache_names(self) -> frozenset[str]:
        """Inherited, see superclass."""
        config = self._config
        names = {
            "velocity",
            "velocity_vector",
            "acceleration_vector",
            "target_points",
            "target_point_headings",
        }
        if config.ego_history_num_steps:
            names.add("ego_history")
        if config.planning_config.use_planning_decoder:
            names.add("trajectory")
            if config.planning_config.unicycle_action_config is not None:
                names.add("action")
            if config.planning_config.path_config is not None:
                names.add("path")
        return frozenset(names)

    @override
    def build_session_tensors(self, scene_api: SceneAPI, cached: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Inherited, see superclass; reads the ego states and the route, never the sensors or the BEV labels."""
        config = self._config

        def take(name: str, build: Callable[[], torch.Tensor]) -> torch.Tensor:
            return cached[name] if name in cached else build()

        velocity = take("velocity", lambda: build_velocity(scene_api, config))
        tensors = {
            "velocity": velocity,
            "velocity_vector": take("velocity_vector", lambda: build_velocity_vector(scene_api, config)),
            "acceleration_vector": take("acceleration_vector", lambda: build_acceleration_vector(scene_api, config)),
        }
        if config.ego_history_num_steps:
            tensors["ego_history"] = take("ego_history", lambda: build_ego_history(scene_api, config))
        if "target_points" in cached:
            tensors["target_points"] = cached["target_points"]
            tensors["target_point_headings"] = cached["target_point_headings"]
        else:
            # A point past the route's end is NaN, which the policy reads like a dropped point.
            navigation = NavigationConditioning.from_scene(
                scene_api,
                config.required_target_point_distances_m,
                nan_past_route_end=True,
            )
            tensors["target_points"] = navigation.target_points
            tensors["target_point_headings"] = navigation.target_point_headings
        if config.planning_config.use_planning_decoder:
            trajectory = take("trajectory", lambda: build_trajectory_label(scene_api, config))
            tensors["trajectory"] = trajectory
            path_config = config.planning_config.path_config
            if path_config is not None:
                tensors["path"] = take("path", lambda: build_path_label(scene_api, path_config))
            action_config = config.planning_config.unicycle_action_config
            if action_config is not None:
                tensors["action"] = take(
                    "action",
                    lambda: fit_actions(trajectory[: config.trajectory_num_steps], velocity[0], action_config),
                )
        return tensors

    def bev_grid_signature(self) -> dict[str, str]:
        """
        The BEV grid's builder config values, which every BEV raster's signature holds.

        Returns:
            the values by name.
        """
        lidar = self._config.lidar_config
        return {
            "bev_pixels_per_meter": str(lidar.bev_pixels_per_meter),
            "bev_min_x_m": str(lidar.bev_min_x_m),
            "bev_max_x_m": str(lidar.bev_max_x_m),
            "bev_min_y_m": str(lidar.bev_min_y_m),
            "bev_max_y_m": str(lidar.bev_max_y_m),
        }

    @override
    def _permanent_cache_specs(self) -> dict[str, CacheTensorSpec]:
        """
        Codec and builder config values of each cached tensor.

        Returns:
            spec by tensor name.
        """
        # NOTE@ln2697: builder code is not part of the signature; byte-changing edits need force_cache_rebuild.
        config = self._config
        bev = config.bev_semantic_config
        camera = config.camera_config
        semantic_config = config.semantic_segmentation_config
        depth_config = config.depth_config

        bev_grid = self.bev_grid_signature()
        input_cameras = str(
            {
                dataset: [camera_id.name for camera_id in cameras]
                for dataset, cameras in sorted(camera.input_cameras.items())
            },
        )

        def perspective_geometry(downsample_factor: int) -> dict[str, str]:
            return {
                "input_cameras": input_cameras,
                "image_width": str(camera.image_width),
                "image_height": str(camera.image_height),
                "perspective_downsample_factor": str(downsample_factor),
                "past_camera_rows": str((camera.past_camera_offset_us, camera.num_past_camera_rows)),
            }

        camera_signature = {
            "input_cameras": input_cameras,
            "image_width": str(camera.image_width),
            "image_height": str(camera.image_height),
            "cache_jpeg_quality": str(camera.cache_jpeg_quality),
            "past_camera_rows": str((camera.past_camera_offset_us, camera.num_past_camera_rows)),
            "camera_resize": camera_resize_name(camera),
        }
        camera_geometry_signature = {
            "input_cameras": input_cameras,
            "past_camera_rows": str((camera.past_camera_offset_us, camera.num_past_camera_rows)),
        }
        tensors: dict[str, CacheTensorSpec] = {
            # Lossy JPEG because the camera is by far the largest cached tensor.
            "camera_feature": CacheTensorSpec(
                codec=JpegCodec(
                    quality=camera.cache_jpeg_quality,
                    quantization_scale=1,
                ),
                signature=camera_signature,
            ),
            "camera_from_bev": CacheTensorSpec(codec=ZlibCodec(), signature=camera_geometry_signature),
            "camera_model": CacheTensorSpec(codec=ZlibCodec(), signature=camera_geometry_signature),
        }
        # Every camera row's time: the current one and each past row.
        camera_rows = str((camera.past_camera_offset_us, camera.num_past_camera_rows))
        wide_grid = {
            **bev_grid,
            "bev_min_x_m": str(self._wide_min_x_m),
            "bev_max_x_m": str(self._wide_max_x_m),
            "bev_min_y_m": str(self._wide_min_y_m),
            "bev_max_y_m": str(self._wide_max_y_m),
        }
        if bev.use_bev_semantic:
            # The BEV semantic raster reaches past the grid, so a moved frame's grid still lies inside it.
            tensors[WIDE_BEV_SEMANTIC] = CacheTensorSpec(
                codec=PngCodec(quantization_scale=1),
                signature={
                    **wide_grid,
                    "camera_rows": camera_rows,
                    # The raster draws the boxes, so their LiDAR filter is built in; 0 keeps older stores valid.
                    **({"min_lidar_points": str(bev.min_lidar_points)} if bev.min_lidar_points > 0 else {}),
                    "bev_semantic_classes": str(
                        bev.selected_bev_semantic_classes,
                    ),
                    "pedestrian_bev_extent_scale": str(
                        bev.pedestrian_bev_extent_scale,
                    ),
                    "pedestrian_bev_min_extent_m": str(
                        bev.pedestrian_bev_min_extent_m,
                    ),
                    "map_z_gate_m": str(bev.map_z_gate_m),
                },
            )
            tensors["bev_semantic_has_map"] = CacheTensorSpec(codec=ZlibCodec(), signature={})
        # Every box of the scene at every camera row's time as one list, from which the CenterNet and DETR labels are
        # drawn in the sample's frame.
        tensors[AGENT_BOXES] = CacheTensorSpec(
            codec=ZlibCodec(),
            signature={
                "agent_box_region": "all",
                "box_columns": "row_se2_label_speed_lidar_points_track",
                "camera_rows": camera_rows,
            },
        )
        if semantic_config.use_semantic:
            tensors["semantic"] = CacheTensorSpec(
                codec=PngCodec(quantization_scale=1),
                signature={
                    **perspective_geometry(semantic_config.perspective_downsample_factor),
                    **(
                        {"semantic_class_ids": str(semantic_config.semantic_class_ids)}
                        if semantic_config.semantic_class_ids is not None
                        else {}
                    ),
                },
            )
        if depth_config.use_depth:
            tensors["depth"] = CacheTensorSpec(
                # The label is already 16-bit codes, so the codec stores them as they are.
                codec=Png16Codec(),
                signature={
                    **perspective_geometry(depth_config.perspective_downsample_factor),
                    "depth_step_m": str(DEPTH_STEP_M),
                    # A camera-depth store keeps its signature; a LiDAR label adds its builder's options.
                    **(
                        {
                            "depth_source": "lidar",
                            "lidar_depth_horizon_us": str(depth_config.lidar_depth_horizon_us),
                            "lidar_depth_future_horizon_us": str(depth_config.lidar_depth_future_horizon_us),
                            "lidar_depth_interval_us": str(depth_config.lidar_depth_interval_us),
                            "lidar_depth_moving_speed_mps": str(depth_config.lidar_depth_moving_speed_mps),
                            "lidar_depth_time_tolerance_us": str(depth_config.lidar_depth_time_tolerance_us),
                            "lidar_depth_box_margin_m": str(depth_config.lidar_depth_box_margin_m),
                            "lidar_depth_occlusion_window_px": str(depth_config.lidar_depth_occlusion_window_px),
                            "lidar_depth_occlusion_tolerance": str(depth_config.lidar_depth_occlusion_tolerance),
                        }
                        if depth_config.depth_from_lidar
                        else {}
                    ),
                },
            )
        return tensors

    @override
    def augment_features(
        self,
        features: BevCameraGeometryFeatures,
        augment_camera: CameraAugmentation,
    ) -> BevCameraGeometryFeatures:
        """Augments only the stitched camera image, given its tile layout."""
        camera = self._config.camera_config
        num_cameras = max((len(camera_ids) for camera_ids in camera.input_cameras.values()), default=1)
        return replace(
            features,
            camera_feature=augment_camera(
                features.camera_feature,
                num_cameras,
                1 + camera.num_past_camera_rows if camera.past_camera_offset_us else 1,
                camera.front_camera_index,
            ),
        )

    @override
    def forward(
        self,
        features: BevCameraGeometryFeatures,
        navigation: NavigationConditioning,
    ) -> BevPredictions:
        """Runs the BEV encoder and every config-enabled head, the target points in the features' frame."""
        navigation = moved_navigation(features, navigation)
        return self._forward_heads(features, navigation, self.encode(features))

    def forward_streaming(
        self,
        features: BevCameraGeometryFeatures,
        navigation: NavigationConditioning,
        past_frames: list[FrameT],
    ) -> tuple[BevPredictions, FrameT]:
        """
        Runs the model on the current frame and what earlier calls kept of the past frames, so a stream encodes each
        frame once.

        Args:
            features: batched feature bundle; camera_feature is the canvas or just its current (bottom) row, while
                camera_from_bev and camera_model cover every row.
            navigation: batched navigation conditioning.
            past_frames: what earlier calls returned of the frames 1, 2, ... times past_camera_offset_us back, nearest
                first; fewer at the start of a rollout.

        Returns:
            the prediction bundle and what the later calls keep of the current frame.
        """
        navigation = moved_navigation(features, navigation)
        encoding, current_frame = self.stream(features, past_frames)
        predictions = self._forward_heads(features, navigation, encoding)
        return predictions, current_frame

    def _forward_heads(
        self,
        features: BevCameraGeometryFeatures,
        navigation: NavigationConditioning,
        encoding: BevEncoding,
    ) -> BevPredictions:
        """
        Runs every config-enabled head on the BEV encoder's outputs; in training a head that supervises the past frames
        also reads theirs.

        Args:
            features: batched feature bundle from build_features.
            navigation: batched navigation conditioning.
            encoding: the BEV encoder's outputs.

        Returns:
            the prediction bundle.
        """
        config = self._config
        bev_features, fusion_registers = encoding.bev, encoding.registers
        frame_image_features = encoding.frame_image_features
        conditioning = config.planning_conditioning_config
        velocity = features.velocity if conditioning.use_speed_scalar else None
        velocity_vector = features.velocity_vector if conditioning.use_velocity_vector else None
        acceleration_vector = features.acceleration_vector if conditioning.use_acceleration_vector else None

        per_point_dropout = (
            cast(torch.Tensor, self.target_point_dropout)
            if conditioning.unconditional_epochs or conditioning.target_point_dropout_probabilities is not None
            else None
        )
        target_points = conditioned_target_points(
            navigation,
            conditioning,
            config.required_target_point_distances_m,
            per_point_dropout,
            training=self.training,
        )

        trajectory: torch.Tensor | None = None
        if config.planning_config.use_planning_decoder:
            planning_bev_features, planning_registers = bev_features, fusion_registers
            if config.planning_config.restart_epoch is not None:
                gate = cast(torch.Tensor, self.planning_gradient_gate)
                planning_bev_features = _gate_gradient(bev_features, gate)
                planning_registers = None if fusion_registers is None else _gate_gradient(fusion_registers, gate)
            trajectory = self.planning_decoder(
                planning_bev_features,
                target_points,
                velocity,
                velocity_vector,
                acceleration_vector,
                features.ego_history,
                fusion_registers=planning_registers,
            )
        path: torch.Tensor | None = None
        if trajectory is not None and config.planning_config.path_config is not None and not torch.is_grad_enabled():
            # The path decoder outputs the poses followed by the path points.
            trajectory, path = (
                trajectory[:, : config.trajectory_num_steps],
                trajectory[:, config.trajectory_num_steps :, : len(PoseSE2Index)],
            )
        waypoints: torch.Tensor | None = None
        rollout: torch.Tensor | None = None
        if (
            trajectory is not None
            and config.planning_config.unicycle_action_config is not None
            and not torch.is_grad_enabled()
        ):
            rollout = trajectory[..., ROLLOUT_COLUMNS]
            if config.planning_config.predict_waypoints:
                waypoints = trajectory[..., WAYPOINT_COLUMNS]
        runs_perception = self._runs_perception()
        semantic: torch.Tensor | None = None
        if config.semantic_segmentation_config.use_semantic and runs_perception:
            semantic = self._perspective(
                self.semantic_decoder,
                encoding,
                config.semantic_segmentation_config.supervise_past_frames,
            )
        depth: torch.Tensor | None = None
        if config.depth_config.use_depth and runs_perception:
            depth = self._perspective(self.depth_decoder, encoding, config.depth_config.supervise_past_frames)

        boxes: CenterNetBoundingBoxPrediction | None = None
        bev_semantic: torch.Tensor | None = None
        if (
            config.box_detection_config.detect_boxes or config.bev_semantic_config.use_bev_semantic
        ) and runs_perception:
            top_down = self.bev_encoder.top_down
            assert top_down is not None, "the BEV heads read the BEV encoder's top-down up-sampling"
            batch = bev_features.shape[0]
            boxes_frames = (
                encoding.bev_frames
                if self.training and config.box_detection_config.supervise_past_frames
                else encoding.bev_frames[-1:]
            )
            semantic_frames = (
                encoding.bev_frames
                if self.training and config.bev_semantic_config.supervise_past_frames
                else encoding.bev_frames[-1:]
            )
            # The frames either head reads, the current one last, through one top-down pass as batch rows.
            frames = boxes_frames if len(boxes_frames) >= len(semantic_frames) else semantic_frames
            grids = top_down(torch.stack(frames, dim=1).flatten(0, 1))
            grids = grids.view(batch, len(frames), *grids.shape[1:])

            def by_sample(tensor: torch.Tensor) -> torch.Tensor:
                return tensor.view(batch, -1, *tensor.shape[1:])

            if config.box_detection_config.detect_boxes:
                boxes = cast(
                    CenterNetBoundingBoxPrediction,
                    self.center_net_decoder(grids[:, -len(boxes_frames) :].flatten(0, 1)),
                ).apply(by_sample)
            if config.bev_semantic_config.use_bev_semantic:
                bev_semantic = by_sample(self.bev_semantic_decoder(grids[:, -len(semantic_frames) :].flatten(0, 1)))

        image_detr: DetrBoxPrediction | None = None
        if config.image_detr_config.use_detr and self.training and runs_perception:
            assert frame_image_features is not None, "the image DETR decoder trains on the canvas forward"
            image_detr = self.image_detr_decoder(
                self.image_detr_context(frame_image_features, features.camera_from_bev, features.camera_model),
            )

        return BevPredictions(
            trajectory=trajectory,
            path=path,
            waypoints=waypoints,
            rollout=rollout,
            semantic=semantic,
            depth=depth,
            bev_semantic=bev_semantic,
            boxes=boxes,
            image_detr=image_detr,
        )

    def _perspective_decoder(
        self,
        head_config: PerspectiveHeadConfig,
        out_channels: int,
        modality: str,
    ) -> PerspectiveDecoder:
        """
        Builds a perspective head on the BEV encoder's image feature grid.

        Args:
            head_config: the head's config.
            out_channels: channels of the output map.
            modality: "semantic" or "depth".

        Returns:
            the linear head with linear_head, else the convolutional one.
        """
        in_channels = self.bev_encoder.num_image_features
        if head_config.linear_head:
            patch_size = self.bev_encoder.image_feature_stride
            return LinearPerspectiveDecoder(self._config, in_channels, out_channels, patch_size, modality)
        return CnnPerspectiveDecoder(self._config, in_channels, out_channels, modality)

    def _perspective(
        self,
        decoder: PerspectiveDecoder,
        encoding: BevEncoding,
        supervise_past_frames: bool,
    ) -> torch.Tensor:
        """
        A perspective head's prediction of the current camera row, or in training with supervise_past_frames of every
        row, stacked like the canvas, oldest on top.

        Args:
            decoder: the head.
            encoding: the BEV encoder's outputs.
            supervise_past_frames: whether the head also predicts the past rows in training.

        Returns:
            the prediction, one row or the canvas high.
        """
        frames = encoding.image_frames if supervise_past_frames and self.training else [encoding.image]
        predictions = decoder(torch.cat(frames))
        return torch.cat(predictions.chunk(len(frames)), dim=-2)

    def _enabled_heads(
        self,
        labels: BevLabels,
        predictions: BevPredictions,
    ) -> list[tuple[_TaskHead, Any, Any]]:
        """
        One (decoder, prediction, label) row per config-enabled head.

        Args:
            labels: batched labels from build_labels.
            predictions: predictions from forward.

        Returns:
            each enabled head's decoder with its prediction and label.
        """
        config = self._config
        rows: list[tuple[_TaskHead, Any, Any]] = []
        runs_perception = self._runs_perception()
        if config.semantic_segmentation_config.use_semantic and runs_perception:
            semantic = None if labels.semantic is None else merge_semantic_classes(labels.semantic, config)
            rows.append((self.semantic_decoder, predictions.semantic, _predicted_rows(semantic, predictions.semantic)))
        if config.depth_config.use_depth and runs_perception:
            depth = None if labels.depth is None else depth_codes_to_m(labels.depth)
            rows.append((self.depth_decoder, predictions.depth, _predicted_rows(depth, predictions.depth)))
        if config.bev_semantic_config.use_bev_semantic and runs_perception:
            # Every frame the head predicted, against the same frames of the labels, as batch rows.
            bev_semantic_prediction = predictions.bev_semantic
            num_frames = 1 if bev_semantic_prediction is None else bev_semantic_prediction.shape[1]
            rows.append(
                (
                    self.bev_semantic_decoder,
                    None if bev_semantic_prediction is None else bev_semantic_prediction.flatten(0, 1),
                    _frames_as_rows(labels.bev_semantic, num_frames),
                ),
            )
        if config.box_detection_config.detect_boxes and runs_perception:
            boxes_prediction = predictions.boxes
            num_frames = 1 if boxes_prediction is None else boxes_prediction.center_heatmap_logit_pred.shape[1]
            rows.append(
                (
                    self.center_net_decoder,
                    None if boxes_prediction is None else boxes_prediction.apply(lambda tensor: tensor.flatten(0, 1)),
                    _frames_as_rows(labels.center_net, num_frames),
                ),
            )
        # The image DETR decoder runs in training only.
        if config.image_detr_config.use_detr and self.training and runs_perception:
            rows.append((self.image_detr_decoder, predictions.image_detr, labels.image_detr))
        if config.planning_config.use_planning_decoder:
            trajectory_label = labels.trajectory
            if trajectory_label is not None and labels.action is not None:
                trajectory_label = torch.cat(
                    [trajectory_label[:, : config.trajectory_num_steps], labels.action],
                    dim=-1,
                )
            if trajectory_label is not None and labels.path is not None:
                # Path points follow the poses, zero-padded in the action columns.
                trajectory_label = torch.cat(
                    [
                        trajectory_label[:, : config.trajectory_num_steps],
                        F.pad(labels.path, (0, trajectory_label.shape[-1] - labels.path.shape[-1])),
                    ],
                    dim=1,
                )
            rows.append((self.planning_decoder, predictions.trajectory, trajectory_label))
        return rows

    @override
    def compute_loss(
        self,
        labels: BevLabels,
        predictions: BevPredictions,
    ) -> dict[str, torch.Tensor]:
        """Unweighted losses of every enabled head, the planning heads against the moved ego's labels."""
        losses: dict[str, torch.Tensor] = {}
        for decoder, prediction, label in self._enabled_heads(recovery_planning_labels(labels), predictions):
            assert prediction is not None, f"{type(decoder).__name__} is enabled but its prediction is None"
            assert label is not None, f"{type(decoder).__name__} is enabled but its label is None"
            losses.update(decoder.compute_loss(prediction, label))
        return losses

    @override
    def compute_metrics(
        self,
        labels: BevLabels,
        predictions: BevPredictions,
    ) -> dict[str, torch.Tensor]:
        """Quality metrics of every enabled head, the planning heads against the moved ego's labels."""
        metrics: dict[str, torch.Tensor] = {}
        for decoder, prediction, label in self._enabled_heads(recovery_planning_labels(labels), predictions):
            assert prediction is not None, f"{type(decoder).__name__} is enabled but its prediction is None"
            assert label is not None, f"{type(decoder).__name__} is enabled but its label is None"
            metrics.update(decoder.compute_metrics(prediction, label))
        return metrics

    @override
    def loss_weights(self, epoch: int) -> dict[str, float]:
        """
        Normalized loss weights; disabled heads, and the perception heads from their freeze epoch on, get 0 so they
        leave the normalization sum.
        """
        config = self._config
        loss_config = config.loss_config
        denoising = config.image_detr_config.use_detr and config.image_detr_config.num_denoising_groups > 0
        # The decoder's losses share loss_weight_detr: by the class-to-box ratio, then evenly with the denoising ones.
        detr_total = loss_config.loss_weight_detr / (2.0 if denoising else 1.0)
        class_to_box = loss_config.loss_weight_detr_class_to_box
        detr_class = detr_total * class_to_box / (1.0 + class_to_box)
        detr_box = detr_total / (1.0 + class_to_box)
        yaw_sine_cosine = config.box_detection_config.yaw_sine_cosine
        weights = {
            "loss_semantic": loss_config.loss_weight_semantic
            if config.semantic_segmentation_config.use_semantic
            else 0.0,
            "loss_depth": loss_config.loss_weight_depth if config.depth_config.use_depth else 0.0,
            "loss_bev_semantic": loss_config.loss_weight_bev_semantic
            if config.bev_semantic_config.use_bev_semantic
            else 0.0,
            "loss_center_net_heatmap": loss_config.loss_weight_center_net_heatmap,
            "loss_center_net_wh": loss_config.loss_weight_center_net_wh,
            "loss_center_net_offset": loss_config.loss_weight_center_net_offset,
            "loss_center_net_yaw_class": 0.0 if yaw_sine_cosine else loss_config.loss_weight_center_net_yaw_class,
            "loss_center_net_yaw_res": 0.0 if yaw_sine_cosine else loss_config.loss_weight_center_net_yaw_res,
            "loss_center_net_yaw": loss_config.loss_weight_center_net_yaw if yaw_sine_cosine else 0.0,
            "loss_center_net_velocity": loss_config.loss_weight_center_net_velocity,
            "loss_detr_class": detr_class if config.image_detr_config.use_detr else 0.0,
            "loss_detr_box": detr_box if config.image_detr_config.use_detr else 0.0,
            "loss_detr_denoising_class": detr_class if denoising else 0.0,
            "loss_detr_denoising_box": detr_box if denoising else 0.0,
            "loss_trajectory": loss_config.loss_weight_trajectory
            if config.planning_config.use_planning_decoder and config.planning_config.predict_waypoints
            else 0.0,
            "loss_path": loss_config.loss_weight_path
            if config.planning_config.use_planning_decoder and config.planning_config.path_config is not None
            else 0.0,
            "loss_action": loss_config.loss_weight_action
            if config.planning_config.use_planning_decoder and config.planning_config.unicycle_action_config is not None
            else 0.0,
        }
        if not config.box_detection_config.detect_boxes:
            for name in list(weights):
                if name.startswith("loss_center_net"):
                    weights[name] = 0.0
        if not config.box_detection_config.predict_box_velocity:
            weights["loss_center_net_velocity"] = 0.0
        if _epochs_passed(config.freeze_perception_heads_after_epochs, epoch):
            for name in list(weights):
                if not name.startswith(("loss_trajectory", "loss_path", "loss_action")):
                    weights[name] = 0.0
        return normalize_loss_weights(weights)

    @override
    def visualize_batch(
        self,
        features: BevCameraGeometryFeatures,
        labels: BevLabels | None,
        navigation: NavigationConditioning,
        predictions: BevPredictions,
        scene_api: SceneAPI,
    ) -> dict[str, torch.Tensor]:
        """
        Renders the prediction view, plus the label and BEV-map views when labels are given, in the features' frame.

        The route and the boxes read from the scene stay in the logged frame.
        """
        labels = None if labels is None else recovery_planning_labels(labels).current_frame()
        predictions = predictions.current_frame()
        navigation = moved_navigation(features, navigation)
        ego_state = anchor_ego_state_se3(scene_api)
        ego_box = ego_box_of(ego_state)
        route = (
            ego_frame_route_of(scene_api, self._config) if self._config.visualization_config.visualize_route else None
        )
        bev_semantic_classes = (
            bev_semantic_classes_of(predictions.bev_semantic, self._config)
            if predictions.bev_semantic is not None
            else None
        )
        images = {
            "predictions": render_prediction(
                features,
                navigation.target_points,
                predictions,
                self._config,
                bev_semantic_classes=bev_semantic_classes,
                route=route,
                ego_box=ego_box,
            ),
        }
        if labels is not None:
            images["labels"] = render_ground_truth(
                features,
                labels,
                navigation.target_points,
                self._config,
                route=route,
                boxes=ground_truth_boxes_of(scene_api, self._config),
                ego_box=ego_box,
            )
            if (
                predictions.boxes is not None
                or predictions.bev_semantic is not None
                or features.lidar_feature is not None
            ):
                images["bev_maps"] = render_bev_maps(
                    features,
                    labels,
                    predictions,
                    bev_semantic_classes=bev_semantic_classes,
                )
        return {
            name: torch.from_numpy(image)  # pyright: ignore[reportUnknownMemberType]
            for name, image in images.items()
        }


SelfBevPolicyT = TypeVar("SelfBevPolicyT", bound=BaseBevPolicy[Any, Any, Any])
