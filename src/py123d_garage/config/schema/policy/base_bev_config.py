# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar

from py123d.datatypes import (
    CameraID,
    DefaultBoxDetectionLabel,
    DefaultCameraSegmentationLabel,
    MapLayer,
)
from typing_extensions import override

from py123d_garage.api.abstract_policy_config import AbstractPolicyConfig
from py123d_garage.config.schema.policy.visualization_config import TrajectoryStyleConfig, VisualizationConfig
from py123d_garage.datatypes.numerics import NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from py123d_garage.py123d_help.scene_readers import past_offsets_us

# Total down-sampling of the BEV encoder feature maps; fixed by the architecture.
_BACKBONE_BEV_STRIDE = 32


@dataclass
class CameraConfig:
    """Camera selection and the stitched image geometry."""

    # Cameras per dataset, in left-to-right stitch order.
    input_cameras: dict[str, list[CameraID]] = field(default_factory=dict)
    # Width of the stitched input image, in pixels.
    image_width: int = 1024
    # Height of the stitched input image, in pixels.
    image_height: int = 256
    # Resize the camera rows by area averaging where they shrink (bilinear only where a row would grow); false, the
    # default, resizes bilinearly. In the stores' signature.
    area_camera_resize: bool = False
    # JPEG quality of the stitched image in the cache store.
    cache_jpeg_quality: int = 95
    # Time between the past camera rows stacked above the current one; 0 uses the current frame only.
    past_camera_offset_us: NonNegativeInt = 0
    # Number of past camera rows; every row gets an equal share of image_height.
    num_past_camera_rows: PositiveInt = 1

    @property
    def front_camera_index(self) -> int:
        """
        Stitch position of the _F0 front camera, which must be the same for every dataset.

        Raises:
            ValueError: when a dataset has no front camera or the datasets place it differently.
        """
        positions = {
            dataset: [index for index, camera_id in enumerate(camera_ids) if camera_id.name.endswith("_F0")]
            for dataset, camera_ids in self.input_cameras.items()
        }
        distinct = {tuple(found) for found in positions.values()}
        if len(distinct) > 1 or any(len(found) != 1 for found in positions.values()):
            raise ValueError(f"every dataset needs one front (_F0) camera at the same position, got {positions}")
        return next(iter(distinct))[0] if distinct else 0

    @property
    def num_camera_rows(self) -> int:
        """Rows of the stitched image: the current frame and every past one."""
        return 1 + (self.num_past_camera_rows if self.past_camera_offset_us else 0)

    @property
    def img_vert_anchors(self) -> int:
        """Rows of the image feature map."""
        return self.image_height // _BACKBONE_BEV_STRIDE

    @property
    def img_horz_anchors(self) -> int:
        """Columns of the image feature map."""
        return self.image_width // _BACKBONE_BEV_STRIDE


@dataclass
class LidarConfig:
    """Point filtering, the sweep window and the BEV raster geometry."""

    # --- BEV raster ---
    # Resolution of the BEV raster, in pixels per meter.
    bev_pixels_per_meter: float = 4.0
    # Back edge of the BEV crop in the ego frame, in meters; x points forward.
    bev_min_x_m: float = -32.0
    # Front edge of the BEV crop, in meters.
    bev_max_x_m: float = 64.0
    # Right edge of the BEV crop, in meters; y points left.
    bev_min_y_m: float = -40.0
    # Left edge of the BEV crop, in meters.
    bev_max_y_m: float = 40.0

    # --- Point filtering ---
    # Channels of the LiDAR raster; only 1 is supported.
    lidar_in_channels: int = 1
    # Point count per BEV pixel that maps to the full raster value; higher counts are clipped.
    max_lidar_points_per_bev_pixel: int = 5
    # Drop points above this height, in meters.
    lidar_max_height_m: float = 10.0
    # Drop points below this height, in meters.
    lidar_min_height_m: float = -4.0
    # Remove the ground points, by fit_ground_plane's method.
    remove_lidar_ground_points: bool = True
    # Remove the ground by a plane fitted per segment (~10 ms per sweep); false cuts at lidar_ground_z_m.
    fit_ground_plane: bool = True
    # Ground cut height above the rear axle without fit_ground_plane, in meters.
    lidar_ground_z_m: float = 0.2

    # --- Sweep window ---
    # Spacing of the past sweeps, matched within half of it; required when lidar_horizon_us > 0.
    lidar_interval_us: PositiveInt | None = None
    # How far back the stacked past sweeps reach; 0 uses the current sweep only.
    lidar_horizon_us: NonNegativeInt = 0

    @property
    def bev_width_pixel(self) -> int:
        """Width of the BEV raster in pixels (x axis)."""
        return int(
            (self.bev_max_x_m - self.bev_min_x_m) * self.bev_pixels_per_meter,
        )

    @property
    def bev_height_pixel(self) -> int:
        """Height of the BEV raster in pixels (y axis)."""
        return int(
            (self.bev_max_y_m - self.bev_min_y_m) * self.bev_pixels_per_meter,
        )

    @property
    def lidar_bev_grid_rows(self) -> int:
        """Rows of the BEV token grid."""
        return self.bev_height_pixel // _BACKBONE_BEV_STRIDE

    @property
    def lidar_bev_grid_cols(self) -> int:
        """Columns of the BEV token grid."""
        return self.bev_width_pixel // _BACKBONE_BEV_STRIDE


@dataclass
class FourierBandsConfig:
    """
    The sine and cosine bands a condition input is read through (FourierFeatures).

    A tenth of the shortest wavelength turns the features by about 40 degrees, anywhere in the range; an input beyond a
    quarter of the longest wavelength is clamped there. Both are set from what the input can be, not from the data of
    one training.
    """

    # Wavelength of the finest band, in the input's unit.
    shortest_wavelength: float
    # Wavelength the coarsest band reaches at least, in the input's unit.
    longest_wavelength: float
    # Bands from one wavelength to its double. One already tells every value apart; two halve the error of a small
    # network that builds sharp functions of the input from them.
    bands_per_octave: PositiveInt = 2


@dataclass
class PlanningConditioningConfig:
    """Ego-state and target-point inputs of the network."""

    # End the encoder of every ego-state and target point token in a LayerNorm: the speed, velocity and acceleration
    # tokens, the target point tokens and the ego history tokens. The norm gives these tokens the size of the BEV tokens
    # but keeps only their direction, so an input change that mostly lengthens the token is lost (the speed token above
    # 20 m/s). Off (the default) leaves the encoders' outputs as they are, unbounded, so the token's size carries the
    # input's magnitude.
    normalize_condition_tokens: bool = False
    # Hidden units of the speed, velocity, acceleration and target point encoders (Linear, SiLU, Linear, norm). Behind
    # the Fourier bands 256 fit sharp functions of the input 20-35 % better than 64, which were ample for raw values.
    # None makes each encoder one linear layer, so the token is linear in its input and its size carries the
    # magnitude; a norm behind it would only bend the token from the bias's direction toward the weight's and saturate
    # at high speed, so None needs normalize_condition_tokens off.
    condition_token_hidden_dim: PositiveInt | None = None
    # Read the speed, velocity, acceleration, target point and ego history inputs through sine and cosine bands;
    # false feeds them as raw normalized values. In a trained raw-value speed encoder a step of 1 m/s turns the token
    # by 4 degrees at 5 m/s and 0.8 degrees at 45 m/s, and the norm removes up to 85 % of the change; without the norm
    # (normalize_condition_tokens off, the default) the raw value keeps its magnitude. Off by default: a raw value
    # gives the encoder a smooth function of the input, where too fine bands amplify the input's noise to full scale.
    fourier_condition_tokens: bool = False
    # Resolution: a tenth of the shortest wavelength turns the finest band by 36 degrees, so it is the smallest step a
    # token tells apart; the shortest wavelength is set so this step stays above the input's noise, else the finest
    # bands carry the noise, a code per sample the network can memorize and that clean closed-loop inputs never show.
    # Speed, in m/s: 10 cm/s steps up to 64 m/s (230 km/h). 2.5 cm/s steps (0.25 m/s wavelength) sat at about the
    # noise of a speed fitted to poses (~5 cm/s), which turned the finest band by ~70 degrees.
    speed_fourier_bands: FourierBandsConfig = field(
        default_factory=lambda: FourierBandsConfig(shortest_wavelength=1.0, longest_wavelength=256.0),
    )
    # v_x and v_y, in m/s: the speed's bands, 10 cm/s steps.
    velocity_fourier_bands: FourierBandsConfig = field(
        default_factory=lambda: FourierBandsConfig(shortest_wavelength=1.0, longest_wavelength=256.0),
    )
    # a_x and a_y, in m/s^2: 5 cm/s^2 steps up to 16 m/s^2, beyond full braking.
    acceleration_fourier_bands: FourierBandsConfig = field(
        default_factory=lambda: FourierBandsConfig(shortest_wavelength=0.5, longest_wavelength=64.0),
    )
    # Target point x and y, in meters: 50 cm steps up to 1024 m, for points far beyond today's 40 to 80 m. A point is
    # off by +-0.5 m in training (its noise) and by ~2 m on the road (map against driven path at 45 m), so 20 cm steps
    # (2 m wavelength) had their finest bands read that noise.
    target_point_fourier_bands: FourierBandsConfig = field(
        default_factory=lambda: FourierBandsConfig(shortest_wavelength=5.0, longest_wavelength=4096.0),
    )
    # Past ego positions, in meters: about 1 cm steps, which is 0.1 m/s between two poses 100 ms apart, up to 256 m.
    ego_history_fourier_bands: FourierBandsConfig = field(
        default_factory=lambda: FourierBandsConfig(shortest_wavelength=0.125, longest_wavelength=1024.0),
    )
    # Feed the ego speed as a scalar.
    use_speed_scalar: bool = True
    # Feed the ego velocity vector, in m/s.
    use_velocity_vector: bool = False
    # Feed the ego acceleration vector, in m/s^2.
    use_acceleration_vector: bool = False
    # How far back the past ego poses reach; 0 turns them off. They share one token.
    ego_history_duration_us: NonNegativeInt = 0
    # Spacing of the past ego poses; the sources store ego states every 100 ms.
    ego_history_interval_us: PositiveInt = 100_000
    # Speed in m/s that normalizes the speed input.
    max_speed_mps: float = 45.0
    # Fit the speed input to the recorded ego poses of this past window instead of reading the logged velocity, so it
    # is measured in the labels' frame on every dataset (nuPlan's logged speed runs 2-3 % above its poses). No history
    # is required: with fewer than three recorded poses in the window (log starts) the logged velocity is used. 0 reads
    # the logged velocity.
    speed_from_poses_window_us: NonNegativeInt = 500_000
    # Normalizes v_x and v_y, in m/s.
    velocity_normalization_constants: list[float] = field(
        default_factory=lambda: [45.0, 2.0],
    )
    # Normalizes a_x and a_y, in m/s^2.
    acceleration_normalization_constants: list[float] = field(
        default_factory=lambda: [4.0, 4.0],
    )
    # Normalizes the target point x and y, in meters.
    target_points_normalization_constants: list[float] = field(
        default_factory=lambda: [50.0, 50.0],
    )
    # Chance to replace each target point with NaN, which means no route intent; 1.0 drops all of them. Drawn per
    # point, so the default leaves 75 % of the posttrain's samples no point, 22.6 % one, 2.3 % two and 0.08 % all three.
    target_point_dropout_probability: float = 0.75 ** (1 / 3)
    # Training-only dropout chance per target point; when set, target_point_dropout_probability must stay 0.0.
    target_point_dropout_probabilities: list[float] | None = None
    # Target points, by distance, fed at inference, the rest read as dropped; None feeds all.
    test_time_target_point_distances_m: list[float] | None = None
    # First training epochs that drop every target point.
    unconditional_epochs: NonNegativeInt = 0
    # Training-only Gaussian shift of each target point along the route's left normal.
    target_point_lateral_noise_std_m: float = 0.0
    # Training-only shift of each target point along the route's left normal, uniform in [-max, max]; instead of the
    # Gaussian one.
    target_point_lateral_noise_max_m: NonNegativeFloat = 0.0
    # One lateral shift per sample for every target point, all to the same side, instead of one per point.
    target_point_lateral_noise_correlated: bool = True


@dataclass
class FlowMatchingConfig:
    """Flow-matching sampler and training noise of the planning decoder."""

    # Euler steps from noise to the trajectory.
    num_inference_steps: PositiveInt = 8
    # Noise draws per BEV encoder pass in training.
    num_noise_draws: PositiveInt = 4
    # Project a sample's context tokens once for all its noise draws instead of once per draw; faster, same math.
    shared_draw_context: bool = True
    # Seed of the inference noise, which is reused at every replan.
    noise_seed: int = 0
    # Scale of the initial inference noise; 0 starts from the zero state, so the plan does not depend on the seed.
    noise_temperature: NonNegativeFloat = 0.0
    # Draw new noise at every sample instead of reusing noise_seed's.
    resample_noise: bool = False
    # Trajectories averaged per plan, each from its own noise.
    num_averaged_samples: PositiveInt = 1
    # Training noise levels follow Beta(alpha, 1); 1 is uniform.
    noise_level_beta_alpha: PositiveFloat = 1.0
    # False stops the waypoints from attending to the actions; the actions still read the waypoints.
    waypoints_attend_to_actions: bool = False
    # False stops the actions from attending to the waypoints.
    actions_attend_to_waypoints: bool = True
    # False hides the target points from the waypoints and actions; only the path reads them.
    waypoints_and_actions_attend_to_target_points: bool = True
    # Re-add each query's position (its learned query and its pose time or path distance) to the attentions' queries
    # and keys in every decoder layer, as DETR does; false adds it to the queries once, before the first layer.
    query_position_in_every_layer: bool = False
    # Normalize the waypoints around the constant-velocity rollout of the speed input, with the std of the deviations
    # from it, instead of around the dataset-mean plan; the flow then learns the deviation from keeping the speed.
    constant_velocity_normalization: bool = True
    # With constant_velocity_normalization: scale the waypoints by the std of the deviations at the sample's speed,
    # interpolated between speed knots, instead of the std over all speeds; standing still the deviations are four
    # times smaller, so the loss then sees a false start.
    speed_conditional_scale: bool = True
    # With speed_conditional_scale: scale y and yaw by their std at the sample's speed too, instead of the std over all
    # speeds; standing still they are thirty times smaller, so a sideways or turning false start then costs what a
    # longitudinal one costs.
    speed_conditional_scale_lateral: bool = True
    # Zero-init the velocity heads, so every seed's first plan is the normalization mean (the constant-velocity rollout
    # with constant_velocity_normalization) instead of a seed-specific random deviation from it.
    zero_init_velocity_head: bool = True


@dataclass
class ActionConfig:
    """Unicycle actions of the planning decoder: normalization, bounds and loss terms."""

    # Mean used to normalize the acceleration action, in m/s^2.
    accel_mean_mps2: float = 0.0
    # Std used to normalize the acceleration action, in m/s^2.
    accel_std_mps2: PositiveFloat = 0.68
    # Mean used to normalize the curvature action, in 1/m.
    curvature_mean_per_m: float = 0.0
    # Std used to normalize the curvature action, in 1/m.
    curvature_std_per_m: PositiveFloat = 0.026
    # L1 between the rollout of the predicted actions and the logged poses.
    rollout_pose_loss: bool = True
    # L1 on the normalized actions.
    action_loss: bool = False
    # L1 between the speeds reached by the predicted and by the label accelerations.
    rollout_speed_loss: bool = True
    # Predict lateral acceleration (curvature times speed squared, speed at least 5 m/s) instead of curvature.
    lateral_accel_actions: bool = True
    # Std used to normalize the lateral acceleration action, in m/s^2.
    lateral_accel_std_mps2: PositiveFloat = 0.675
    # Squash the actions into the AlpaSim MPC limits below before the rollout.
    bounded: bool = True
    # Largest braking of the bounded actions, in m/s^2.
    max_brake_mps2: PositiveFloat = 9.0
    # Largest forward acceleration of the bounded actions, in m/s^2.
    max_accel_mps2: PositiveFloat = 6.0
    # Largest lateral acceleration of the bounded actions, in m/s^2.
    max_lateral_accel_mps2: PositiveFloat = 7.0


@dataclass
class PathConfig:
    """Route points evenly spaced ahead, predicted next to the waypoints."""

    # Number of path points.
    num_points: PositiveInt = 32
    # Distance between neighbouring path points along the route, in meters.
    spacing_m: PositiveFloat = 1.0
    # False stops the path from attending to the waypoints; the waypoints still attend to the path.
    path_attends_to_waypoints: bool = False
    # False stops the path from attending to the actions; the actions still attend to the path.
    path_attends_to_actions: bool = False
    # Target points, by distance, the path can see; None means all.
    visible_target_point_distances_m: list[float] | None = None


@dataclass
class PlanningConfig:
    """Planning decoder and waypoint prediction."""

    # Build the planning decoder, which predicts the waypoints.
    use_planning_decoder: bool = True
    # Hidden activation of the planner's context-token MLPs (status and target point tokens with a hidden layer, ego
    # history), a module:class path built without arguments. The SwiGLU feed-forwards and the flow decoder's
    # modulation keep SiLU.
    activation: str = "torch.nn:ReLU"
    # Start of the planner's learned queries (waypoint, action, path): a number draws them zero-mean normal with this
    # standard deviation, None, the default, uniform between 0 and 1 (a +0.5 offset per channel that stays).
    query_init_std: float | None = None
    # Start of the position embeddings of the context tokens beside the BEV cells, the status tokens (speed, target
    # points) and the registers, drawn like query_init_std. The status one is added straight onto the speed token.
    context_position_embedding_init_std: float | None = None
    # Until this epoch the planning decoder trains on detached BEV encoder features, so the BEV encoder takes the perception
    # gradients alone; at it the decoder restarts with fresh weights and its gradient reaches the BEV encoder. None trains
    # both together from the start.
    restart_epoch: NonNegativeInt | None = None
    # Layers of the planning decoder.
    num_bev_cross_attention_layers: int = 6
    # Attention heads per planning decoder layer.
    num_bev_cross_attention_heads: int = 8
    # Token width of the planning decoder.
    token_dim: int = 256
    # Hidden width of the ReLU network whose parameter count each planning decoder layer's SwiGLU feed-forward keeps
    # (its hidden width is 2/3 of this): 2048 is torch's TransformerDecoderLayer default, 8x token_dim at 256.
    feedforward_channels: PositiveInt = 2048
    # Dropout of the planning decoder's attention weights, self- and cross-attention; 0.1 is torch's default.
    attention_dropout: NonNegativeFloat = 0.1
    # Dropout of each planning decoder sublayer's output before it joins the residual stream; torch's default.
    residual_dropout: NonNegativeFloat = 0.1
    # Dropout inside the planning decoder's feed-forward network, on its hidden units; torch's default.
    feedforward_dropout: NonNegativeFloat = 0.1
    # Trajectory loss of the regression decoder: L1, or with this the heteroscedastic Student-t negative log-likelihood
    # of HT-Policies (Zhou et al. 2026, arXiv 2610.12231): a head predicts one scale per sample, and the
    # loss (d/2) log sigma^2 + ((nu + d)/2) log(1 + |r|^2 / (nu sigma^2)) over the d trajectory values down-weights the
    # samples whose residual is large for their scale. Training only, regression decoder only.
    student_t_trajectory_loss: bool = False
    # Degrees of freedom of the Student-t per trajectory value, nu = this times d; the paper's best is 4.
    student_t_dof_per_value: PositiveFloat = 4.0
    # LayerNorm on the BEV tokens the planning decoder reads, after their projection to token_dim and before DETR's
    # fixed sine position embedding, so the planner's input keeps one scale whatever the BEV encoder puts out. Off by
    # default.
    normalize_bev_tokens: bool = False
    # "module:Class" path of the planning decoder; the regression decoder needs no actions and no path config.
    planning_decoder_target: str = (
        "py123d_garage.policy.base_bev.planning_decoder.flow_planning_decoder:FlowPlanningDecoder"
    )
    # Flow-matching sampler of the planning decoder.
    flow_config: FlowMatchingConfig = field(default_factory=FlowMatchingConfig)
    # Predict the waypoints; False (flow decoder only) leaves the action rollout to drive.
    predict_waypoints: bool = True
    # Unicycle actions, with labels fitted to the trajectory; None skips them.
    unicycle_action_config: ActionConfig | None = field(default_factory=ActionConfig)
    # Path points, with labels taken from the log's route; None skips them.
    path_config: PathConfig | None = field(default_factory=PathConfig)


@dataclass
class PredictBB3DConfig:
    """What a head that predicts the labelled boxes, or draws them into its labels, takes of them."""

    # Leave out the boxes with fewer LiDAR points of the anchor sweep inside them, which no sensor may see; 0 keeps every
    # box, and a box of a log without LiDAR always counts.
    min_lidar_points: int = 0


@dataclass
class BevSemanticConfig(PredictBB3DConfig):
    """BEV semantic-segmentation auxiliary task."""

    # Predict BEV semantic segmentation.
    use_bev_semantic: bool = True
    # Supervise the past camera frames too, each frame's BEV against the map and the boxes where the agents then were; needs past camera rows.
    supervise_past_frames: bool = False
    # Class index -> (geometry kind, py123d entities); index 0 is the background.
    bev_semantic_classes: ClassVar[dict[int, tuple[str, list[MapLayer | DefaultBoxDetectionLabel]]]] = {
        1: (
            "polygon",
            [MapLayer.LANE, MapLayer.INTERSECTION, MapLayer.GENERIC_DRIVABLE],
        ),  # road
        2: ("polygon", [MapLayer.WALKWAY]),  # walkways
        3: ("linestring", [MapLayer.LANE]),  # centerline
        4: (
            "box",
            [
                DefaultBoxDetectionLabel.TRAFFIC_SIGN,
                DefaultBoxDetectionLabel.BARRIER,
                DefaultBoxDetectionLabel.TRAFFIC_CONE,
                DefaultBoxDetectionLabel.GENERIC_OBJECT,
            ],
        ),  # static objects
        5: ("box", [DefaultBoxDetectionLabel.VEHICLE]),  # vehicles
        6: ("box", [DefaultBoxDetectionLabel.PERSON]),  # pedestrians
    }
    # Keys of bev_semantic_classes to predict; the labels use 1, 2, ... in this order.
    bev_semantic_class_ids: list[int] = field(
        default_factory=lambda: [1, 2, 3, 4, 5, 6],
    )
    # Scale factor on the size of pedestrian boxes in the BEV labels.
    pedestrian_bev_extent_scale: float = 1.0
    # Minimum full length and width of a drawn pedestrian, in meters.
    pedestrian_bev_min_extent_m: float = 0.4
    # Skip map objects whose nearest vertex is further than this from the ego height; None draws all.
    map_z_gate_m: float | None = None
    # Channels of the BEV feature map that feeds the head.
    bev_feature_channels: int = 64
    # Down-sampling of the label raster relative to the BEV raster.
    bev_downsample_factor: int = 4
    # Up-sampling factor of the first up-sample of the BEV feature map.
    bev_upsample_factor: int = 2
    # Compute the loss as logsumexp over all classes minus logsumexp over the allowed ones, without the log-softmax
    # tensor: the same loss in fewer passes over the logits.
    two_logsumexp_loss: bool = True

    @property
    def selected_bev_semantic_classes(
        self,
    ) -> dict[int, tuple[str, list[MapLayer | DefaultBoxDetectionLabel]]]:
        """The selected bev_semantic_classes entries, keyed 1, 2, ... in selection order."""
        unknown = set(self.bev_semantic_class_ids) - set(self.bev_semantic_classes)
        if unknown:
            raise ValueError(f"bev_semantic_class_ids {sorted(unknown)} are no bev_semantic_classes keys.")
        return {
            index + 1: self.bev_semantic_classes[class_id] for index, class_id in enumerate(self.bev_semantic_class_ids)
        }

    @property
    def num_bev_semantic_classes(self) -> int:
        """Number of BEV semantic classes, including the background."""
        return len(self.bev_semantic_class_ids) + 1


@dataclass
class CenterNetConfig(PredictBB3DConfig):
    """CenterNet bounding-box auxiliary task."""

    # Predict bounding boxes.
    detect_boxes: bool = True
    # Supervise the past camera frames too, each frame's BEV against the boxes where the agents then were; needs past camera rows.
    supervise_past_frames: bool = False
    # Class index -> py123d box labels merged into that class.
    detection_classes: dict[int, list[DefaultBoxDetectionLabel]] = field(
        default_factory=lambda: {
            0: [DefaultBoxDetectionLabel.VEHICLE],  # vehicles
            1: [DefaultBoxDetectionLabel.PERSON],  # pedestrians
            2: [DefaultBoxDetectionLabel.TWO_WHEELER],  # bikers
            3: [
                DefaultBoxDetectionLabel.TRAFFIC_SIGN,
                DefaultBoxDetectionLabel.BARRIER,
                DefaultBoxDetectionLabel.TRAFFIC_CONE,
                DefaultBoxDetectionLabel.GENERIC_OBJECT,
            ],  # static obstacles
        },
    )
    # Keep predicted boxes above this confidence.
    box_confidence_threshold: float = 0.3
    # Max boxes in the training labels.
    max_num_boxes: int = 90
    # Heatmap focal loss with log p and log(1 - p) from the logits, so a saturated pixel keeps its gradient, instead of
    # the log of the sigmoid plus 1e-12.
    focal_loss_from_logits: bool = False
    # Predict the box yaw as its sine and cosine with one L1 loss, instead of a bin classification and a residual
    # inside the bin.
    yaw_sine_cosine: bool = False
    # Number of bins of the yaw classification; unused with yaw_sine_cosine.
    num_yaw_bins: int = 12
    # Max peaks kept from the CenterNet heatmap.
    max_center_net_detections: int = 100
    # Kernel size of the max-pooling that suppresses non-peak heatmap cells.
    center_net_max_pooling_kernel_size: int = 3
    # Channels of the BEV feature map that feeds the box head.
    box_head_input_channels: int = 64
    # Predict box velocities; needs motion cues in the input, see has_motion_cues.
    predict_box_velocity: bool = False

    @property
    def num_box_classes(self) -> int:
        """Number of box classes."""
        return len(self.detection_classes)


@dataclass
class PerspectiveHeadConfig:
    """A dense perspective head: the resolution of its labels and its decoder."""

    # Down-sampling of the head's predictions and labels relative to the input image.
    perspective_downsample_factor: int = 1
    # One linear layer from every image token to the values of its patch (LinearPerspectiveDecoder); false decodes with
    # convolutions and two up-samples (CnnPerspectiveDecoder), which the deconv_ options below size.
    linear_head: bool = False
    # Channels after the first up-sample.
    deconv_channel_num_0: int = 128
    # Channels after the second up-sample.
    deconv_channel_num_1: int = 64
    # Channels after the third up-sample.
    deconv_channel_num_2: int = 32
    # The first up-sample reaches the output size divided by this, the second the output size.
    deconv_scale_factor_0: int = 4
    # Unused since the up-samples are sized from the output; kept so the configs of trained runs still load.
    deconv_scale_factor_1: int = 8


@dataclass
class SemanticSegmentationConfig(PerspectiveHeadConfig):
    """Perspective semantic segmentation; needs the camera semantic stream."""

    # Predict perspective semantic segmentation.
    use_semantic: bool = False
    # Supervise the past camera frames too, each frame's image row against its own labels; needs past camera rows.
    supervise_past_frames: bool = False
    # Dataset class ids to keep, in order; None maps to py123d's default taxonomy.
    semantic_class_ids: list[int] | None = None
    # Number of semantic classes; must match semantic_class_ids, or the default taxonomy, minus the merged classes.
    num_semantic_classes: int = len(DefaultCameraSegmentationLabel)
    # Class id -> id it merges into, applied at read time so the cache keeps every class.
    semantic_class_merges: dict[int, int] = field(default_factory=dict)
    # Class index left out of the semantic loss and metrics.
    semantic_ignore_index: int | None = None


@dataclass
class DepthConfig(PerspectiveHeadConfig):
    """
    Perspective depth, from the camera depth stream or from LiDAR; the loss and metrics leave out the pixels without a
    label (code 0).
    """

    # Predict perspective depth.
    use_depth: bool = False
    # Supervise the past camera frames too, each frame's image row against its own labels; needs past camera rows.
    supervise_past_frames: bool = False
    # Far end of the depth color scale in the visualization, in meters; the labels keep every depth, in 5 cm codes.
    depth_max_m: float = 50.0
    # Project the stacked LiDAR sweeps into the cameras (policy.base_bev.lidar_depth) instead of reading the camera depth
    # stream of the 123D logs.
    depth_from_lidar: bool = False
    # How far back and ahead the LiDAR sweeps of a LiDAR label reach, and their spacing; None takes every sweep. The
    # future sweeps stop where the log ends.
    lidar_depth_horizon_us: int = 1_000_000
    lidar_depth_future_horizon_us: int = 1_000_000
    lidar_depth_interval_us: int | None = 200_000
    # An agent faster than this, in m/s, counts as moving: its points come only from sweeps near the camera's time.
    lidar_depth_moving_speed_mps: float = 0.5
    # How far a sweep's time may lie from a camera's for its points of moving agents to count, in us.
    lidar_depth_time_tolerance_us: int = 50_000
    # Growth of a moving agent's box, in meters, inside which its points from other times are dropped.
    lidar_depth_box_margin_m: float = 0.5
    # Side of the label window, in pixels, against whose nearest return a pixel is compared, and the share by which it
    # may lie farther before it counts as seen through a gap in the foreground.
    lidar_depth_occlusion_window_px: int = 5
    lidar_depth_occlusion_tolerance: float = 0.1


class DetrFrames(str, Enum):
    """The camera rows whose boxes the DETR decoder predicts."""

    # The current row's boxes, one query set.
    current = "current"
    # Every row's boxes, one query group per row with its own matching; the groups share the queries and tell their
    # rows apart by a learned row embedding.
    per_frame = "per_frame"
    # One query per agent with its box in every row, matched once over the agent's track (a tube).
    tube = "tube"


@dataclass
class DetrConfig(PredictBB3DConfig):
    """Auxiliary DETR box decoder: learned queries read context tokens and predict the labelled boxes."""

    # Train the decoder; it runs in training only.
    use_detr: bool = False
    # The camera rows the decoder predicts boxes of.
    frames: DetrFrames = DetrFrames.current
    # Width of the queries, to which the context tokens are projected, and of the attentions.
    embed_dims: int = 256
    # Attention heads of every decoder layer.
    num_heads: int = 8
    # Decoder layers, each a cross-attention into the context tokens, a self-attention over the queries and a
    # feed-forward network.
    num_decoder_layers: int = 4
    # Hidden width of the ReLU network whose parameter count each layer's SwiGLU feed-forward keeps (its hidden width
    # is 2/3 of this); None is 2 x embed_dims, as before it was a setting.
    feedforward_channels: PositiveInt | None = None
    # Dropout of the decoder layers' attention weights, block outputs and feed-forward network.
    dropout: float = 0.1
    # Score every layer's queries with the shared heads, each layer matched on its own, and average the losses over
    # the layers (DETR's auxiliary losses); false scores the last layer only.
    aux_loss: bool = True
    # Groups of noised copies of the labelled boxes that, in training, are decoded back to their boxes without
    # matching (DN-DETR); each group is a batch row of its own, so no group sees another or the matching queries. 0 off.
    num_denoising_groups: int = 2
    # Largest noise of a copy, as a share: of the box's larger extent for the center along x and y, of its length and
    # width, of pi for the yaw and of its speed.
    denoising_box_noise: float = 0.4
    # Probability that a copy's class is swapped for a random one.
    denoising_label_noise: float = 0.2
    # Class-loss weight of the queries matched to no box, DETR's eos_coef.
    no_object_weight: float = 0.1
    # Meters of box position per unit of the box loss and of the matching cost, in the (x, y) form; 50 makes a 5 m error
    # cost as much as 6 degrees of heading, smaller values weight the position more.
    position_scale_m: float = 10.0
    # Regress the position as the azimuth (its cos and sin) and the log of the distance instead of (x, y), so an error
    # costs in proportion to the box's distance, as a camera's depth error grows: a box 200 m away weighs no more than
    # one 20 m away.
    polar_position: bool = True
    # Units of the polar form: radians of the azimuth's (cos, sin) and of the log range per loss unit; 0.5 each costs a
    # 1 m error at 20 m as position_scale_m 10 does.
    azimuth_scale_rad: float = 0.5
    log_range_scale: float = 0.5
    # Classes whose heading enters the box loss; None for all. Signs, cones and barriers have no meaningful heading,
    # so the default takes vehicles, pedestrians and bikers.
    heading_classes: list[int] | None = field(default_factory=lambda: [0, 1, 2])
    # Compare the heading in the matching cost; false matches on class, position and size alone.
    match_heading: bool = False
    # Add to every image token an embedding of the ray its pixel sees and of its camera's position in the BEV frame
    # (PETR's idea), so the queries know where a token looks with any camera rig; needs the camera geometry.
    ray_embedding: bool = True
    # Region of the labelled box centers in the ego frame, in meters; unset ends at the BEV grid's edge. The wide store
    # keeps every box, so the labels reach 256 m ahead and to each side, and back to the grid's rear edge.
    min_x_m: float | None = None
    max_x_m: float | None = 256.0
    min_y_m: float | None = -256.0
    max_y_m: float | None = 256.0


@dataclass
class LossConfig:
    """Loss weights; the trainer normalizes them over the enabled heads."""

    # Weight of the perspective semantic segmentation loss.
    loss_weight_semantic: float = 1.0
    # Weight of the perspective depth loss, an L1 in log(1 + depth in meters).
    loss_weight_depth: float = 1.0
    # Weight of the BEV semantic segmentation loss.
    loss_weight_bev_semantic: float = 1.0
    # Weight of the box center heatmap loss.
    loss_weight_center_net_heatmap: float = 1.0
    # Weight of the box width and length loss.
    loss_weight_center_net_wh: float = 1.0
    # Weight of the box sub-pixel center offset loss.
    loss_weight_center_net_offset: float = 1.0
    # Weight of the box yaw bin loss.
    loss_weight_center_net_yaw_class: float = 1.0
    # Weight of the box yaw residual loss inside the bin.
    loss_weight_center_net_yaw_res: float = 1.0
    # Weight of the box yaw loss with yaw_sine_cosine, an L1 on the sine and cosine, in place of the two above.
    loss_weight_center_net_yaw: float = 1.0
    # Weight of the box velocity loss.
    loss_weight_center_net_velocity: float = 1.0
    # Weight of all the DETR decoder's losses together, so the decoder weighs as one head however many losses it has:
    # split between the class and the box loss by loss_weight_detr_class_to_box, and evenly between the matched and the
    # denoising queries when denoising is on.
    loss_weight_detr: float = 1.0
    # Class-loss weight per unit of box-loss weight; it also weighs the class against the box cost of the matching. The
    # box loss is an L1 in the loss units of position, extent, heading and speed.
    loss_weight_detr_class_to_box: float = 0.2
    # Weight of the waypoint loss of the planning decoder.
    loss_weight_trajectory: float = 1.0
    # Weight of the path point loss of the planning decoder.
    loss_weight_path: float = 1.0
    # Weight of the unicycle action loss of the planning decoder.
    loss_weight_action: float = 1.0


@dataclass
class BevVisualizationConfig(VisualizationConfig):
    """The shared overlay styles plus the map route."""

    # Draw the map route the target points come from into every rendered view.
    visualize_route: bool = True
    # Draw the predicted map classes; false draws them as background, for models trained without maps.
    visualize_bev_map_classes: bool = True
    # Color of the drawn route, as RGB; red like the route in the AlpaSim view.
    route_color_rgb: list[int] = field(default_factory=lambda: [214, 39, 40])
    # Line width of the drawn route, in pixels.
    route_thickness_pixel: int = 3
    # Style of the predicted path, drawn as a line under the trajectory dots.
    prediction_path_style: TrajectoryStyleConfig = field(
        default_factory=lambda: TrajectoryStyleConfig(
            color_rgb=[44, 160, 44],
            line_thickness_pixel=3,
            pose_radius_pixel=0,
        ),
    )
    # Style of the label path points.
    ground_truth_path_style: TrajectoryStyleConfig = field(
        default_factory=lambda: TrajectoryStyleConfig(
            color_rgb=[152, 223, 138],
            line_thickness_pixel=2,
            pose_radius_pixel=0,
        ),
    )


@dataclass
class BaseBevEncoderConfig:
    """What every BEV encoder's config holds; each policy's BevEncoderConfig adds its own."""

    # Epochs after which the BEV encoder is frozen in eval mode, while the heads and the planning decoder still train:
    # 0 freezes it from the first step, null never. A freeze during the training makes the trainer record its step
    # again, without the encoder's backward pass and update.
    freeze_bev_encoder_after_epochs: NonNegativeInt | None = None
    # Start the image encoder from timm's pretrained weights.
    vision_encoder_pretrained: bool = True
    # Learned tokens the BEV encoder adds to its own, which the planning decoder reads. None by default.
    num_fusion_registers: int = 0
    # Learned tokens the BEV encoder adds to its own after the fusion registers, which nothing reads: its
    # self-attention can park attention on them instead of on BEV cells. None by default.
    num_attention_sink_registers: int = 0


@dataclass
class BevPolicyConfig(AbstractPolicyConfig):
    """Inputs, auxiliary heads and planning decoder shared by the policies that plan from a BEV feature map."""

    # Camera selection and the stitched image geometry.
    camera_config: CameraConfig = field(default_factory=CameraConfig)
    # Point filtering, the sweep window and the BEV raster geometry.
    lidar_config: LidarConfig = field(default_factory=LidarConfig)
    # Ego-state and target-point inputs of the network.
    planning_conditioning_config: PlanningConditioningConfig = field(
        default_factory=PlanningConditioningConfig,
    )
    # Planning decoder and waypoint prediction.
    planning_config: PlanningConfig = field(default_factory=PlanningConfig)
    # BEV semantic-segmentation auxiliary task.
    bev_semantic_config: BevSemanticConfig = field(default_factory=BevSemanticConfig)
    # CenterNet bounding-box auxiliary task.
    box_detection_config: CenterNetConfig = field(
        default_factory=CenterNetConfig,
    )
    # Perspective semantic-segmentation auxiliary task.
    semantic_segmentation_config: SemanticSegmentationConfig = field(default_factory=SemanticSegmentationConfig)
    # Perspective depth auxiliary task.
    depth_config: DepthConfig = field(default_factory=DepthConfig)
    # DETR box decoder on the last image feature level of every frame and view, one query per box_detection_config
    # max_num_boxes; its targets are the boxes of the CenterNet labels whose center a current camera sees.
    image_detr_config: DetrConfig = field(default_factory=DetrConfig)
    # Loss weights of the heads.
    loss_config: LossConfig = field(default_factory=LossConfig)
    # Activation inside the perception heads (CenterNet, BEV semantic, perspective, DETR box MLP), a module:class path
    # built without arguments.
    head_activation: str = "torch.nn:ReLU"
    # Probability that a training sample read from the store is seen from a randomly shifted and turned ego frame
    # (camera_rotate_shift's speed-gated bounds, never below 20 km/h), with planning labels that lead back to the logged
    # drive; 0 turns the augmentation off.
    camera_rotate_shift_probability: float = 0.0
    # Epochs before the camera rotate-shift starts; 0 perturbs from the first epoch.
    camera_rotate_shift_after_epochs: NonNegativeInt = 0
    # Epochs after which the perception heads (perspective, BEV semantic, CenterNet, DETR and the top-down path) are
    # frozen in eval mode with the weights they have and skipped in training: no forward, no loss, no gradient, so no
    # unused parameter either; 0 from the first step, null never. They still run at inference, DETR excepted, which
    # runs in training only. For the part of a training whose frozen BEV encoder would learn nothing from them,
    # without dropping their weights from the checkpoint.
    freeze_perception_heads_after_epochs: NonNegativeInt | None = None
    # Options of the rendered views.
    visualization_config: BevVisualizationConfig = field(default_factory=BevVisualizationConfig)

    def __post_init__(self) -> None:
        """Rejects combinations of options that contradict each other."""
        past_offsets_us(self.lidar_config.lidar_horizon_us, self.lidar_config.lidar_interval_us)
        if self.planning_config.student_t_trajectory_loss and not self.planning_config.planning_decoder_target.endswith(
            ":RegressionPlanningDecoder",
        ):
            raise ValueError(
                "student_t_trajectory_loss is the regression decoder's; the flow decoder trains on its flow loss.",
            )
        for name, head in (
            ("bev_semantic_config", self.bev_semantic_config),
            ("box_detection_config", self.box_detection_config),
        ):
            if head.min_lidar_points > 0 and head.supervise_past_frames:
                raise ValueError(
                    f"{name}: min_lidar_points counts the anchor sweep's points, the past boxes have no count; "
                    "set it to 0 or supervise the current frame only.",
                )
        if not 0.0 <= self.camera_rotate_shift_probability <= 1.0:
            raise ValueError(
                f"camera_rotate_shift_probability must lie in [0, 1], not {self.camera_rotate_shift_probability}",
            )
        if self.camera_rotate_shift_probability > 0.0:
            if not self.planning_config.use_planning_decoder:
                raise ValueError("the camera rotate-shift needs the planning decoder: it moves the planning labels.")
            if self.planning_config.unicycle_action_config is None:
                raise ValueError("the camera rotate-shift builds its recovery labels from the unicycle actions.")
            if self.ego_history_num_steps:
                raise ValueError("the camera rotate-shift does not move an ego history into the perturbed frame.")
        if self.box_detection_config.predict_box_velocity and not self.has_motion_cues:
            raise ValueError(
                "predict_box_velocity needs motion cues: set lidar_horizon_us, or past_camera_offset_us in latent mode.",
            )
        boxes = self.box_detection_config
        if self.image_detr_config.use_detr and not boxes.detect_boxes:
            raise ValueError("image_detr_config.use_detr needs detect_boxes: its box targets come with the box labels.")
        detr = self.image_detr_config
        if detr.use_detr and detr.frames == DetrFrames.tube and detr.num_denoising_groups:
            raise ValueError("image_detr_config.frames tube has no denoising queries; set num_denoising_groups to 0.")
        conditioning = self.planning_conditioning_config
        if conditioning.target_point_lateral_noise_std_m > 0.0 and conditioning.target_point_lateral_noise_max_m > 0.0:
            raise ValueError(
                "set target_point_lateral_noise_std_m (Gaussian) or target_point_lateral_noise_max_m (uniform), not both.",
            )
        window_us = self.planning_conditioning_config.speed_from_poses_window_us
        if 0 < window_us < 200_000:
            raise ValueError(f"speed_from_poses_window_us {window_us} holds fewer than three poses at 10 Hz.")
        planning = self.planning_config
        path = planning.path_config
        if not planning.predict_waypoints and planning.unicycle_action_config is None:
            raise ValueError(
                "predict_waypoints=false needs unicycle_action_config: without waypoints the action rollout drives.",
            )
        if not planning.flow_config.waypoints_attend_to_actions and path is not None and path.path_attends_to_actions:
            raise ValueError(
                "waypoints_attend_to_actions=false needs path_attends_to_actions=false: the path queries would pass "
                "the actions on to the waypoints.",
            )
        if not planning.flow_config.actions_attend_to_waypoints and path is not None and path.path_attends_to_waypoints:
            raise ValueError(
                "actions_attend_to_waypoints=false needs path_attends_to_waypoints=false: the path queries would pass "
                "the waypoints on to the actions.",
            )
        if path is not None and path.visible_target_point_distances_m is not None:
            if path.path_attends_to_waypoints:
                raise ValueError(
                    "visible_target_point_distances_m needs path_attends_to_waypoints=false: the waypoint queries "
                    "would pass the hidden target points on to the path.",
                )
            if path.path_attends_to_actions:
                raise ValueError(
                    "visible_target_point_distances_m needs path_attends_to_actions=false: the action queries would "
                    "pass the hidden target points on to the path.",
                )
            unknown = set(path.visible_target_point_distances_m) - set(self.required_target_point_distances_m)
            if unknown:
                raise ValueError(f"visible_target_point_distances_m {sorted(unknown)} are not required target points.")
        served = self.planning_conditioning_config.test_time_target_point_distances_m
        if served is not None:
            unknown = set(served) - set(self.required_target_point_distances_m)
            if unknown:
                raise ValueError(
                    f"test_time_target_point_distances_m {sorted(unknown)} are not required target points.",
                )
        probabilities = self.planning_conditioning_config.target_point_dropout_probabilities
        if probabilities is not None:
            if len(probabilities) != len(self.required_target_point_distances_m):
                raise ValueError(
                    f"target_point_dropout_probabilities has {len(probabilities)} values for "
                    f"{len(self.required_target_point_distances_m)} target points.",
                )
            if not all(0.0 <= probability < 1.0 for probability in probabilities):
                raise ValueError(f"target_point_dropout_probabilities {probabilities} must lie in [0, 1).")
            if self.planning_conditioning_config.target_point_dropout_probability:
                raise ValueError(
                    "set target_point_dropout_probability or target_point_dropout_probabilities, not both.",
                )

    @property
    def supervises_past_bev(self) -> bool:
        """Whether a BEV head supervises the past frames' BEV, so the encoders hand it every frame's."""
        return self.bev_semantic_config.supervise_past_frames or self.box_detection_config.supervise_past_frames

    @property
    @override
    def required_cameras(self) -> dict[str, list[CameraID]]:
        """The stitched input cameras of each dataset."""
        return self.camera_config.input_cameras

    @property
    @override
    def required_camera_resolution(self) -> dict[str, tuple[PositiveInt, PositiveInt]]:
        """The size of one camera's tile in the stitched image of each dataset."""
        camera = self.camera_config
        return {
            dataset: (camera.image_width // len(camera_ids), camera.image_height // camera.num_camera_rows)
            for dataset, camera_ids in camera.input_cameras.items()
            if camera_ids
        }

    @property
    @abc.abstractmethod
    def has_motion_cues(self) -> bool:
        """Whether the input carries the ego motion, which the box velocities need."""

    @property
    @override
    def required_history_duration_us(self) -> NonNegativeInt:
        """Longest past reach of the LiDAR sweeps, ego history and past camera rows."""
        return max(
            self.lidar_config.lidar_horizon_us,
            self.planning_conditioning_config.ego_history_duration_us,
            self.camera_config.past_camera_offset_us * self.camera_config.num_past_camera_rows,
        )

    @property
    def ego_history_num_steps(self) -> NonNegativeInt:
        """Number of past ego poses fed to the planning decoder; 0 when the history is off."""
        conditioning = self.planning_conditioning_config
        return conditioning.ego_history_duration_us // conditioning.ego_history_interval_us

    @property
    @override
    def required_past_ego_state_interval_us(self) -> PositiveInt | None:
        """Spacing of the past ego poses; None when the ego history is off."""
        if not self.ego_history_num_steps:
            return None
        return self.planning_conditioning_config.ego_history_interval_us

    @property
    @override
    def required_past_camera_interval_us(self) -> PositiveInt | None:
        """Spacing of the past camera rows; None without past rows."""
        return self.camera_config.past_camera_offset_us or None

    @property
    @override
    def required_past_lidar_interval_us(self) -> PositiveInt | None:
        """Spacing of the past LiDAR sweeps; None without past sweeps."""
        if not self.lidar_config.lidar_horizon_us:
            return None
        return self.lidar_config.lidar_interval_us
