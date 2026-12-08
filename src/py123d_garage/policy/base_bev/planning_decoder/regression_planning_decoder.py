# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
# Adapted from kesai-labs/lead (MIT License).

from __future__ import annotations

import functools
import math
from typing import Any, Final, cast

import jaxtyping as jt
import torch
import torch.nn.functional as F
from py123d.geometry import Point2DIndex, PoseSE2Index
from torch import nn
from typing_extensions import override

from py123d_garage.common.config_help.import_string import import_class
from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig, FourierBandsConfig
from py123d_garage.policy.base_bev.blocks.fourier_features import FourierFeatures, PositionEmbeddingSine
from py123d_garage.policy.base_bev.blocks.transformer_decoder_layer import CrossAttentionDecoderLayer

_TURNING_YAW_RAD: Final[float] = 0.5


_NORMALIZATION_CONSTANTS: Final[tuple[str, ...]] = (
    "ego_history_normalization_constants",
    "velocity_normalization_constants",
    "acceleration_normalization_constants",
    "target_points_normalization_constants",
)


def _drop_saved_normalization_constants(
    _module: nn.Module,
    state_dict: dict[str, Any],
    prefix: str,
    *_: object,
) -> None:
    """
    Drops the normalization constants a checkpoint saved while they were persistent buffers; the config defines them.

    Args:
        _module: the encoder loading the state dict.
        state_dict: the state dict about to load, edited in place.
        prefix: the encoder's key prefix in the state dict.
        *_: the rest of torch's pre-hook arguments.
    """
    for name in _NORMALIZATION_CONSTANTS:
        state_dict.pop(prefix + name, None)


# Floor of the Student-t scale, so the log never sees zero; and the bias whose softplus is 1, the scale it starts at.
_MIN_SCALE: Final[float] = 1e-3
_SOFTPLUS_OF_ONE_INVERSE: Final[float] = math.log(math.e - 1.0)


def init_query_(parameter: nn.Parameter, std: float | None) -> None:
    """
    Draws a learned query or position embedding in place: uniform between 0 and 1 without a std, else zero-mean normal.

    Args:
        parameter: the query or embedding.
        std: planning_config.query_init_std or context_position_embedding_init_std.
    """
    if std is None:
        nn.init.uniform_(parameter)
    else:
        nn.init.normal_(parameter, std=std)


class RegressionPlanningDecoder(nn.Module):
    """Transformer decoder predicting the future ego trajectory from BEV features."""

    def __init__(
        self,
        input_bev_channels: int,
        config: BevPolicyConfig,
        input_register_channels: int = 0,
        num_registers: int = 0,
    ):
        """
        Initializes the planning decoder.

        Args:
            input_bev_channels: channels of the input BEV feature map.
            config: the policy's config.
            input_register_channels: channels of the BEV encoder's fusion registers; unused without registers.
            num_registers: fusion registers of the BEV encoder the decoder reads.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self._config = config
        self.planning_context_encoder = PlanningContextEncoder(
            input_bev_channels=input_bev_channels,
            input_register_channels=input_register_channels,
            config=config,
            num_registers=num_registers,
        )

        self.query = nn.Parameter(
            torch.zeros(
                1,
                config.trajectory_num_steps,
                config.planning_config.token_dim,
            ),
        )

        self.transformer_decoder = nn.TransformerDecoder(
            # The learned waypoint queries read the scene before they attend to each other.
            decoder_layer=CrossAttentionDecoderLayer(
                config.planning_config.token_dim,
                config.planning_config.num_bev_cross_attention_heads,
                dim_feedforward=config.planning_config.feedforward_channels,
                dropout=config.planning_config.residual_dropout,
                attention_dropout=config.planning_config.attention_dropout,
                feedforward_dropout=config.planning_config.feedforward_dropout,
            ),
            num_layers=config.planning_config.num_bev_cross_attention_layers,
            norm=nn.LayerNorm(config.planning_config.token_dim),
        )

        self.wp_decoder = nn.Linear(
            config.planning_config.token_dim,
            len(PoseSE2Index),
        )

        init_query_(self.query, config.planning_config.query_init_std)
        # The Student-t loss's scale per sample, from the mean of the output queries; it starts at 1 m everywhere.
        self.scale_head: nn.Linear | None = None
        if config.planning_config.student_t_trajectory_loss:
            self.scale_head = nn.Linear(config.planning_config.token_dim, 1)
            nn.init.zeros_(self.scale_head.weight)
            nn.init.constant_(self.scale_head.bias, _SOFTPLUS_OF_ONE_INVERSE)

    @override
    def forward(
        self,
        bev_features: jt.Float[torch.Tensor, "batch channels height width"],
        target_points: jt.Float[torch.Tensor, "batch num_points 2"],
        velocity: jt.Float[torch.Tensor, " batch"] | jt.Float[torch.Tensor, "batch 1"] | None = None,
        velocity_vector: jt.Float[torch.Tensor, "batch 2"] | None = None,
        acceleration_vector: jt.Float[torch.Tensor, "batch 2"] | None = None,
        ego_history: jt.Float[torch.Tensor, "batch steps 3"] | None = None,
        fusion_registers: jt.Float[torch.Tensor, "batch registers register_channels"] | None = None,
    ) -> jt.Float[torch.Tensor, "batch poses columns"]:
        """
        Predicts the future trajectory.

        Args:
            bev_features: BEV features from the BEV encoder.
            target_points: ego-frame target points.
            velocity: ego speed; required if use_speed_scalar.
            velocity_vector: ego velocity (v_x, v_y); required if use_velocity_vector.
            acceleration_vector: ego acceleration (a_x, a_y); required if use_acceleration_vector.
            ego_history: past ego poses; required if ego_history_duration_us is set.
            fusion_registers: the BEV encoder's fusion register tokens; required with registers.

        Returns:
            future trajectory, (x, y, yaw) per waypoint; in training with the Student-t loss a fourth column holds the
            sample's predicted scale on every row.
        """
        context_tokens = self.planning_context_encoder(
            bev_features=bev_features,
            target_points=target_points,
            velocity=velocity,
            velocity_vector=velocity_vector,
            acceleration_vector=acceleration_vector,
            ego_history=ego_history,
            fusion_registers=fusion_registers,
        )

        batch_size = context_tokens.shape[0]
        queries = self.transformer_decoder(
            self.query.repeat(batch_size, 1, 1),
            context_tokens,
        )
        trajectory = torch.cumsum(self.wp_decoder(queries), 1)
        if self.scale_head is None or not self.training:
            return trajectory
        scale = F.softplus(self.scale_head(queries.mean(dim=1)).float()) + _MIN_SCALE
        return torch.cat([trajectory, scale[:, None, :].expand(-1, trajectory.shape[1], -1).to(trajectory.dtype)], -1)

    def compute_loss(
        self,
        predictions: jt.Float[torch.Tensor, "batch poses prediction_columns"],
        label: jt.Float[torch.Tensor, "batch label_poses columns"],
    ) -> dict[str, torch.Tensor]:
        """
        Computes the trajectory loss: L1, or the Student-t negative log-likelihood when forward predicted a scale.

        Args:
            predictions: predicted trajectory from forward.
            label: future ego poses, at least as many as predicted.

        Returns:
            dictionary of unweighted losses.
        """
        trajectory_label = label[:, : self._config.trajectory_num_steps]
        if predictions.shape[-1] > len(PoseSE2Index):
            return {
                "loss_trajectory": student_t_loss(
                    predictions[..., : len(PoseSE2Index)],
                    predictions[:, 0, len(PoseSE2Index)],
                    trajectory_label,
                    self._config.planning_config.student_t_dof_per_value,
                ),
            }
        return {"loss_trajectory": pose_l1_loss(predictions, trajectory_label)}

    def compute_metrics(
        self,
        predictions: jt.Float[torch.Tensor, "batch poses prediction_columns"],
        label: jt.Float[torch.Tensor, "batch label_poses columns"],
    ) -> dict[str, torch.Tensor]:
        """
        Computes trajectory error metrics, overall and per speed and turning group; an empty group gives NaN.

        Args:
            predictions: predicted trajectory from forward.
            label: future ego poses, at least as many as predicted.

        Returns:
            dictionary of scalar metric tensors.
        """
        trajectory_label = label.float()[
            :,
            : self._config.trajectory_num_steps,
        ]
        trajectory_prediction = predictions.float()
        position_index = len(Point2DIndex)
        position_errors = trajectory_prediction[..., :position_index] - trajectory_label[..., :position_index]
        displacements = position_errors.pow(2).sum(dim=-1).sqrt()
        raw_yaw_difference_rad = trajectory_prediction[..., PoseSE2Index.YAW] - trajectory_label[..., PoseSE2Index.YAW]
        yaw_difference_rad = (raw_yaw_difference_rad + torch.pi) % (2 * torch.pi) - torch.pi
        label_yaw = trajectory_label[..., PoseSE2Index.YAW]
        along_track_errors = (
            position_errors[..., 0] * label_yaw.cos() + position_errors[..., 1] * label_yaw.sin()
        ).abs()
        cross_track_errors = (
            -position_errors[..., 0] * label_yaw.sin() + position_errors[..., 1] * label_yaw.cos()
        ).abs()
        first_step_s = self._config.trajectory_offsets_us[0] / 1e6
        label_speed_mps = trajectory_label[:, 0, :position_index].square().sum(dim=-1).sqrt() / first_step_s
        sample_groups = {
            "below_5mps": label_speed_mps < 5.0,
            "5_to_15mps": (label_speed_mps >= 5.0) & (label_speed_mps < 15.0),
            "above_15mps": label_speed_mps >= 15.0,
            "turning": label_yaw[:, -1].abs() > _TURNING_YAW_RAD,
        }
        metrics = {
            "waypoints_ade": displacements.mean(),
            "waypoints_fde": displacements[:, -1].mean(),
            "waypoints_aye": yaw_difference_rad.abs().mean(),
            "waypoints_along_track_error": along_track_errors.mean(),
            "waypoints_cross_track_error": cross_track_errors.mean(),
        }
        for group_name, in_group in sample_groups.items():
            group_weight = in_group.float()[:, None]
            num_group_values = group_weight.sum() * along_track_errors.shape[1]
            metrics[f"waypoints_along_track_error_{group_name}"] = (
                along_track_errors * group_weight
            ).sum() / num_group_values
            metrics[f"waypoints_cross_track_error_{group_name}"] = (
                cross_track_errors * group_weight
            ).sum() / num_group_values
        return metrics

    def planned_poses(
        self,
        predictions: jt.Float[torch.Tensor, "batch ..."],
    ) -> jt.Float[torch.Tensor, "batch poses 3"]:
        """
        Extracts the planned (x, y, yaw) per waypoint from a forward output.

        Args:
            predictions: output of forward.

        Returns:
            the planned poses.
        """
        return predictions[..., : len(PoseSE2Index)].float()


def student_t_loss(
    predictions: jt.Float[torch.Tensor, "batch rows 3"],
    scale: jt.Float[torch.Tensor, " batch"],
    label: jt.Float[torch.Tensor, "batch rows 3"],
    dof_per_value: float,
) -> jt.Float[torch.Tensor, ""]:
    """
    The heteroscedastic Student-t negative log-likelihood of HT-Policies (Zhou et al. 2026, Eq. 1), per value.

    Each sample's residual over all its d values counts as one spherical Student-t with the sample's scale sigma and
    nu = dof_per_value * d degrees of freedom: (d/2) log sigma^2 + ((nu + d)/2) log(1 + |r|^2 / (nu sigma^2)). Its
    gradient is the Gaussian one times (nu + d) / (nu + |r|^2 / sigma^2), so a residual large for its scale pulls less.

    Args:
        predictions: (x, y, heading) per row.
        scale: the sample's predicted scale, in the units of the values.
        label: labeled (x, y, heading) per row.
        dof_per_value: degrees of freedom per value.

    Returns:
        the batch mean over the d values of the sample's negative log-likelihood, up to a constant.
    """
    residual = (predictions.float() - label.float()).flatten(1)
    num_values = residual.shape[1]
    dof = dof_per_value * num_values
    variance = scale.float().square()
    nll = 0.5 * num_values * torch.log(variance) + 0.5 * (dof + num_values) * torch.log1p(
        residual.square().sum(dim=1) / (dof * variance),
    )
    return (nll / num_values).mean()


def pose_l1_loss(
    predictions: jt.Float[torch.Tensor, "batch rows 3"],
    label: jt.Float[torch.Tensor, "batch rows 3"],
) -> jt.Float[torch.Tensor, ""]:
    """
    Computes the L1 loss of the positions plus the L1 loss of the headings.

    Args:
        predictions: (x, y, heading) per row.
        label: labeled (x, y, heading) per row.

    Returns:
        the unweighted loss.
    """
    predictions = predictions.float()
    label = label.float()
    position_index = len(Point2DIndex)
    # The yaw is not wrapped on purpose: a wrapped loss lets the head settle full turns away from the label.
    return F.l1_loss(predictions[..., :position_index], label[..., :position_index]) + F.l1_loss(
        predictions[..., PoseSE2Index.YAW],
        label[..., PoseSE2Index.YAW],
    )


# A past pose reaches the encoder as x, y and the yaw's cosine and sine.
# Columns a past pose's heading takes in the ego history encoder: its cosine and sine.
_EGO_HISTORY_HEADING_COLUMNS: Final[int] = 2


def _token_norm(token_dim: int, normalize: bool) -> nn.Module:
    """
    The last layer of a condition token's encoder.

    Args:
        token_dim: width of the token.
        normalize: planning_conditioning_config.normalize_condition_tokens.

    Returns:
        a LayerNorm, or an identity that keeps the layer's place in the encoder.
    """
    return nn.LayerNorm(token_dim) if normalize else nn.Identity()


def _token_encoder(
    in_features: int,
    hidden_dim: int | None,
    token_dim: int,
    normalize: bool,
    bands: FourierBandsConfig | None = None,
    act_layer: type[nn.Module] = nn.SiLU,
) -> nn.Sequential:
    """
    The encoder of a status or target point token, ending in its own norm: each input sets its own value scale. The
    hidden layer lets the token keep turning with its input once the norm bounds it; a bare linear layer before a norm
    would only bend from its bias's direction toward its weight's and saturate at high speed.

    Args:
        in_features: the input values: normalized, or with bands in their own unit.
        hidden_dim: units of the hidden layer; None for one linear layer, which needs normalize off.
        token_dim: width of the token.
        normalize: end in the LayerNorm; without it the token keeps its size.
        bands: read the values through these sine and cosine bands first; None feeds them as they are.
        act_layer: the hidden layer's activation.

    Returns:
        Linear -> activation -> Linear -> LayerNorm, or Linear -> Identity, behind the bands if any.
    """
    if hidden_dim is None and normalize:
        raise ValueError("condition_token_hidden_dim=None (linear tokens) needs normalize_condition_tokens off.")
    layers: list[nn.Module] = []
    if bands is not None:
        features = FourierFeatures(bands.shortest_wavelength, bands.longest_wavelength, bands.bands_per_octave)
        layers.append(features)
        in_features = features.num_features(in_features)
    if hidden_dim is None:
        layers.append(nn.Linear(in_features, token_dim))
    else:
        layers += [nn.Linear(in_features, hidden_dim), act_layer(), nn.Linear(hidden_dim, token_dim)]
    return nn.Sequential(*layers, _token_norm(token_dim, normalize))


class PlanningContextEncoder(nn.Module):
    """Builds the planning decoder's context: BEV tokens, optional registers, then ego-state and target point tokens."""

    def __init__(
        self,
        input_bev_channels: int,
        config: BevPolicyConfig,
        input_register_channels: int = 0,
        num_registers: int = 0,
    ):
        """
        Initializes the planning context encoder.

        Args:
            input_bev_channels: channels of the input BEV feature map.
            config: the policy's config.
            input_register_channels: channels of the BEV encoder's fusion registers; unused without registers.
            num_registers: fusion registers of the BEV encoder, read as one context token each.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self._config = config
        self._position_embedding_init_std = config.planning_config.context_position_embedding_init_std

        # Only these parameters depend on the target point count, so checkpoints load across counts.
        num_target_points = len(config.required_target_point_distances_m)
        token_dim = config.planning_config.token_dim
        conditioning = config.planning_conditioning_config
        normalize = conditioning.normalize_condition_tokens
        hidden_dim = conditioning.condition_token_hidden_dim
        act_layer = import_class(config.planning_config.activation, nn.Module)
        token_encoder = functools.partial(_token_encoder, act_layer=act_layer)
        # With the bands the inputs come in their own unit; without, divided by their normalization constants.
        self._fourier = conditioning.fourier_condition_tokens

        def bands(of_input: FourierBandsConfig) -> FourierBandsConfig | None:
            return of_input if self._fourier else None

        self.tp_encoder = (
            token_encoder(2, hidden_dim, token_dim, normalize, bands(conditioning.target_point_fourier_bands))
            if num_target_points
            else None
        )
        self.tp_pos_embedding = (
            nn.Parameter(torch.zeros(1, num_target_points, token_dim)) if num_target_points else None
        )
        self.tp_null_token = nn.Parameter(torch.zeros(1, 1, token_dim)) if num_target_points else None
        self.num_status_tokens = 0

        if config.planning_conditioning_config.use_speed_scalar:
            self.num_status_tokens += 1
            self.velocity_encoder = token_encoder(
                1,
                hidden_dim,
                token_dim,
                normalize,
                bands(conditioning.speed_fourier_bands),
            )

        if config.planning_conditioning_config.use_velocity_vector:
            self.num_status_tokens += 1
            self.velocity_vector_encoder = token_encoder(
                2,
                hidden_dim,
                token_dim,
                normalize,
                bands(conditioning.velocity_fourier_bands),
            )

        if config.planning_conditioning_config.use_acceleration_vector:
            self.num_status_tokens += 1
            self.acceleration_vector_encoder = token_encoder(
                2,
                hidden_dim,
                token_dim,
                normalize,
                bands(conditioning.acceleration_fourier_bands),
            )

        num_history_steps = config.ego_history_num_steps
        # All past poses share one token.
        self.num_status_tokens += min(num_history_steps, 1)
        if num_history_steps:
            # Each past pose: its position, then the cosine and sine of its heading. The position as the bands of its
            # meters, or without them divided by the distance the fastest ego covers in its lookback.
            history_bands = bands(conditioning.ego_history_fourier_bands)
            self.ego_history_features = (
                FourierFeatures(
                    history_bands.shortest_wavelength,
                    history_bands.longest_wavelength,
                    history_bands.bands_per_octave,
                )
                if history_bands is not None
                else None
            )
            pose_width = _EGO_HISTORY_HEADING_COLUMNS + (
                self.ego_history_features.num_features(len(Point2DIndex))
                if self.ego_history_features is not None
                else len(Point2DIndex)
            )
            # A hidden layer mixes the folded steps; a single linear layer could only sum them.
            self.ego_history_encoder = nn.Sequential(
                nn.Flatten(start_dim=-2),
                nn.Linear(pose_width * num_history_steps, token_dim),
                act_layer(),
                nn.Linear(token_dim, token_dim),
                _token_norm(token_dim, normalize),
            )

        # DETR's fixed sine embedding. It barely varies across an 8x8 grid (162 of 256 channels nearly constant), yet
        # its varying part is a quarter of the normed BEV tokens; learned replacements gave the planner less (random or
        # faint) and drove into more frontal collisions.
        self.cosine_pos_embedding = PositionEmbeddingSine(token_dim // 2, normalize=True)
        self._bev_grid = (config.lidar_config.lidar_bev_grid_rows, config.lidar_config.lidar_bev_grid_cols)
        self.status_pos_embedding = nn.Parameter(
            torch.zeros(
                1,
                self.num_status_tokens,
                config.planning_config.token_dim,
            ),
        )
        self.num_status_tokens += num_target_points

        self.dimension_adapter = nn.Conv2d(
            input_bev_channels,
            config.planning_config.token_dim,
            kernel_size=1,
        )
        self.bev_token_norm = (
            nn.LayerNorm(config.planning_config.token_dim) if config.planning_config.normalize_bev_tokens else None
        )
        self.register_adapter = (
            nn.Linear(input_register_channels, config.planning_config.token_dim) if num_registers else None
        )
        self.register_token_norm = nn.LayerNorm(token_dim) if num_registers else None
        self.register_pos_embedding = (
            nn.Parameter(torch.zeros(1, num_registers, config.planning_config.token_dim)) if num_registers else None
        )
        self.reset_parameters()

        # Divide each past position by max_speed_mps times its lookback, so all steps share one scale.
        lookback_s = torch.arange(config.ego_history_num_steps, 0, -1, dtype=torch.float32) * (
            config.planning_conditioning_config.ego_history_interval_us / 1e6
        )
        self.register_buffer(
            "ego_history_normalization_constants",
            (config.planning_conditioning_config.max_speed_mps * lookback_s)[:, None],
            persistent=False,
        )
        self.register_buffer(
            "velocity_normalization_constants",
            torch.tensor(
                config.planning_conditioning_config.velocity_normalization_constants,
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.register_buffer(
            "acceleration_normalization_constants",
            torch.tensor(
                config.planning_conditioning_config.acceleration_normalization_constants,
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.register_buffer(
            "target_points_normalization_constants",
            torch.tensor(
                config.planning_conditioning_config.target_points_normalization_constants,
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.register_load_state_dict_pre_hook(_drop_saved_normalization_constants)  # pyright: ignore[reportUnknownMemberType]

    def reset_parameters(self) -> None:
        """
        Initializes the learnable embeddings; every target point token starts at zero.

        The target point encoder's norm starts with a zero gain rather than its linear layers with zero weights: a norm of a
        constant input passes back its gradient 1 / sqrt(eps) times larger, which the gradient clipping would turn on
        every other parameter.
        """
        init_query_(self.status_pos_embedding, self._position_embedding_init_std)
        if self.tp_encoder is not None:
            last = self.tp_encoder[-1]
            if isinstance(last, nn.LayerNorm):
                nn.init.zeros_(last.weight)
            else:
                # Without the norm its gradient problem is gone, and the last linear layer can start at zero itself.
                output = cast(nn.Linear, self.tp_encoder[-2])
                nn.init.zeros_(output.weight)
                nn.init.zeros_(output.bias)
        if self.tp_pos_embedding is not None:
            nn.init.normal_(self.tp_pos_embedding, std=0.02)
        if self.tp_null_token is not None:
            nn.init.normal_(self.tp_null_token, std=0.02)
        if self.register_pos_embedding is not None:
            init_query_(self.register_pos_embedding, self._position_embedding_init_std)

    def bev_position_embedding(
        self,
        context_tokens: jt.Float[torch.Tensor, "batch channels height width"] | None = None,
    ) -> jt.Float[torch.Tensor, "batch channels height width"]:
        """
        The position embedding forward adds to the BEV tokens.

        Args:
            context_tokens: the projected BEV tokens, for their shape and device; None for the planning grid.

        Returns:
            one embedding per planning-grid cell.
        """
        if context_tokens is None:
            token_dim = self.status_pos_embedding.shape[-1]
            context_tokens = torch.zeros(1, token_dim, *self._bev_grid, device=self.status_pos_embedding.device)
        return self.cosine_pos_embedding(context_tokens)

    def encode_speed(
        self,
        velocity: jt.Float[torch.Tensor, " batch"] | jt.Float[torch.Tensor, "batch 1"],
    ) -> jt.Float[torch.Tensor, "batch 1 token_dim"]:
        """
        The speed token before its position embedding, as forward builds it.

        Args:
            velocity: ego speed in m/s.

        Returns:
            one token per sample.
        """
        velocity = velocity.reshape(-1, 1).float()
        if not self._fourier:
            velocity = velocity / self._config.planning_conditioning_config.max_speed_mps
        # Under autocast the projection would round the one speed value to bf16, 0.1 m/s at highway speed.
        with torch.autocast(device_type=velocity.device.type, enabled=False):
            return self.velocity_encoder(velocity).reshape(-1, 1, self._config.planning_config.token_dim)

    @override
    def forward(
        self,
        bev_features: jt.Float[torch.Tensor, "batch channels height width"],
        target_points: jt.Float[torch.Tensor, "batch num_points 2"],
        velocity: jt.Float[torch.Tensor, " batch"] | jt.Float[torch.Tensor, "batch 1"] | None = None,
        velocity_vector: jt.Float[torch.Tensor, "batch 2"] | None = None,
        acceleration_vector: jt.Float[torch.Tensor, "batch 2"] | None = None,
        ego_history: jt.Float[torch.Tensor, "batch steps 3"] | None = None,
        fusion_registers: jt.Float[torch.Tensor, "batch registers register_channels"] | None = None,
    ) -> jt.Float[torch.Tensor, "batch tokens token_dim"]:
        """
        Builds the context tokens for the planning decoder.

        Args:
            bev_features: raw BEV features.
            target_points: ego-frame target points; NaN marks a missing point, which reads as the null token.
            velocity: ego speed; required if use_speed_scalar.
            velocity_vector: ego velocity (v_x, v_y); required if use_velocity_vector.
            acceleration_vector: ego acceleration (a_x, a_y); required if use_acceleration_vector.
            ego_history: past ego poses; required if ego_history_duration_us is set.
            fusion_registers: the BEV encoder's fusion register tokens; required with registers.

        Returns:
            context tokens, BEV first, then the registers and the status tokens.
        """
        status_tokens: list[torch.Tensor] = []

        if self._config.planning_conditioning_config.use_speed_scalar:
            assert velocity is not None, "Velocity input is required when use_speed_scalar is enabled!"
            status_tokens.append(self.encode_speed(velocity))

        conditioning = self._config.planning_conditioning_config
        if conditioning.use_velocity_vector:
            assert velocity_vector is not None, "Velocity vector input is required when use_velocity_vector is enabled!"
            normalized = velocity_vector.float()
            if not self._fourier:
                normalized = normalized / cast(torch.Tensor, self.velocity_normalization_constants)
            status_tokens.append(
                self.velocity_vector_encoder(normalized).reshape(
                    -1,
                    1,
                    self._config.planning_config.token_dim,
                ),
            )

        if conditioning.use_acceleration_vector:
            assert acceleration_vector is not None, (
                "Acceleration vector input is required when use_acceleration_vector is enabled!"
            )
            normalized = acceleration_vector.float()
            if not self._fourier:
                normalized = normalized / cast(torch.Tensor, self.acceleration_normalization_constants)
            status_tokens.append(
                self.acceleration_vector_encoder(normalized).reshape(
                    -1,
                    1,
                    self._config.planning_config.token_dim,
                ),
            )

        num_history_steps = self._config.ego_history_num_steps
        if num_history_steps:
            assert ego_history is not None, "Ego history input is required when ego_history_duration_us is set!"
            assert ego_history.shape[1] == num_history_steps, (
                f"Expected {num_history_steps} past ego poses, got {ego_history.shape[1]}!"
            )
            # A missing past pose is NaN and reads as the anchor pose.
            history = torch.nan_to_num(ego_history.float(), nan=0.0)
            position = history[..., PoseSE2Index.XY]
            if self.ego_history_features is not None:
                position = self.ego_history_features(position)
            else:
                # Clamped, so a position past the speed limit stays in the range the encoder was trained on.
                position = (position / cast(torch.Tensor, self.ego_history_normalization_constants)).clamp(-1.0, 1.0)
            yaw = history[..., PoseSE2Index.YAW]
            heading = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
            encoded = self.ego_history_encoder(torch.cat([position, heading], dim=-1))
            status_tokens.append(encoded.unsqueeze(1))

        num_target_points = len(self._config.required_target_point_distances_m)
        assert target_points.shape[1] == num_target_points, (
            f"Expected {num_target_points} target points, got {target_points.shape[1]}!"
        )
        status_token_tensor = torch.cat(status_tokens, dim=1) + self.status_pos_embedding if status_tokens else None
        if self.tp_encoder is not None and self.tp_pos_embedding is not None and self.tp_null_token is not None:
            missing = target_points.isnan().any(dim=-1, keepdim=True)  # (bs, num_target_points, 1)
            target_points = torch.nan_to_num(target_points.float(), nan=0.0)
            if not self._fourier:
                target_points = target_points / cast(
                    torch.Tensor,
                    self.target_points_normalization_constants,
                )
            tp_tokens = self.tp_encoder(target_points)  # (bs, num_target_points, token_dim)
            tp_tokens = torch.where(missing, self.tp_null_token, tp_tokens)
            tp_tokens = tp_tokens + self.tp_pos_embedding
            status_token_tensor = (
                tp_tokens if status_token_tensor is None else torch.cat([status_token_tensor, tp_tokens], dim=1)
            )  # (bs, num_status_tokens, token_dim)

        context_tokens = self.dimension_adapter(
            bev_features,
        )  # (bs, token_dim, height, width)
        if self.bev_token_norm is not None:
            context_tokens = self.bev_token_norm(context_tokens.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        context_tokens = context_tokens + self.bev_position_embedding(context_tokens)
        context_tokens = torch.flatten(
            context_tokens,
            start_dim=2,
        )  # (bs, token_dim, height * width)
        context_tokens = torch.permute(
            context_tokens,
            (0, 2, 1),
        )  # (bs, height * width, token_dim)

        tokens = [context_tokens]
        if self.register_adapter is not None and self.register_pos_embedding is not None:
            assert fusion_registers is not None, "The BEV encoder's registers are required with num_fusion_registers!"
            assert self.register_token_norm is not None
            tokens.append(
                self.register_token_norm(self.register_adapter(fusion_registers)) + self.register_pos_embedding,
            )
        if status_token_tensor is not None:
            tokens.append(status_token_tensor.to(context_tokens.dtype))
        return torch.cat(tokens, dim=1)
