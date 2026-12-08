# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The BEV policies' supervision tensors and their builders from a scene."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, cast

import cv2
import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import torch
from py123d.api import MapAPI, SceneAPI
from py123d.datatypes import (
    BaseMapSurfaceObject,
    BoxDetectionSE3,
    BoxDetectionsSE3,
    CameraID,
    DefaultBoxDetectionLabel,
    DepthCameraMetadata,
    EgoStateSE3,
    MapLayer,
    SegmentationCameraMetadata,
)
from py123d.datatypes.map_objects.map_objects import Lane
from py123d.datatypes.sensors.camera_segmentation_label import (
    CameraSegmentationLabel,
    DefaultCameraSegmentationLabel,
)
from py123d.geometry import (
    BoundingBoxSE2Index,
    Point3D,
    Point3DIndex,
    PoseSE2,
)
from py123d.geometry.transform import abs_to_rel_points_3d_array, abs_to_rel_se2_array, rel_to_abs_points_3d_array
from py123d.geometry.utils.bounding_box_utils import (
    bbse2_array_to_corners_array,
)
from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from py123d_garage.api.abstract_policy_tensors import AbstractLabels
from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig, PathConfig
from py123d_garage.policy.base_bev.features import build_camera_geometry, camera_frame_rows, project_pillars
from py123d_garage.policy.base_bev.lidar_depth import lidar_depth_m
from py123d_garage.policy.base_bev.perception_decoder.bev_centernet_decoder import (
    CenterNetLabels,
    gaussian_radius,
    gen_gaussian_target,
)
from py123d_garage.policy.base_bev.perception_decoder.bev_semantic_decoder import (
    BevSemanticLabels,
)
from py123d_garage.policy.base_bev.perception_decoder.detr_decoder import DetrBoxLabels
from py123d_garage.py123d_help.scene_readers import anchor_ego_state_se3, sample_ego_se2
from py123d_garage.py123d_help.scene_readers.sensors import sweep_in_anchor_frame
from py123d_garage.py123d_help.scene_readers.sweep_positions import anchor_sweep
from py123d_garage.py123d_help.scene_readers.target_points import get_target_point_poses

# IoU a box shifted by the heatmap Gaussian's radius still keeps with its label box.
_CENTER_NET_GAUSSIAN_MIN_OVERLAP: float = 0.3
# Height above the ground at which a box center is projected into the cameras to decide whether they see the box.
# Meters per depth code: a 16-bit code covers 0 to 3.3 km, below the LiDAR labels' own error at 5 cm.
DEPTH_STEP_M = 0.05
MAX_DEPTH_CODE = 65535
_BOX_CENTER_HEIGHT_M = 1.0


@dataclass(frozen=True)
class BevLabels(AbstractLabels):
    """The BEV policies' supervision tensors; fields of disabled heads are None."""

    # Future ego poses (x, y, yaw) relative to the anchor.
    trajectory: jt.Float[torch.Tensor, "*batch poses columns"] | None = None
    # Normalized unicycle (acceleration, curvature) per trajectory pose.
    action: jt.Float[torch.Tensor, "*batch poses 2"] | None = None
    # (x, y, route heading) every path_config.spacing_m along the route ahead.
    path: jt.Float[torch.Tensor, "*batch path_points 3"] | None = None
    # Perspective class id per pixel, before semantic_class_merges.
    semantic: jt.UInt8[torch.Tensor, "*batch semantic_height semantic_width"] | None = None
    # 16-bit depth codes (depth_m_to_codes) of the rows the depth head predicts; 0 is no depth.
    depth: jt.Integer[torch.Tensor, "*batch depth_height semantic_width"] | None = None
    # BEV semantic class raster with its map and box-annotation flags, (frames, ...) per sample: the current frame
    # alone, or every camera frame oldest first when bev_semantic_config.supervise_past_frames holds.
    bev_semantic: BevSemanticLabels | None = None
    # CenterNet label maps of the annotated boxes, (frames, ...) per sample, as bev_semantic by its own gate.
    center_net: CenterNetLabels | None = None
    # The boxes whose center a current camera sees, in the image DETR decoder's slots.
    image_detr: DetrBoxLabels | None = None

    def current_frame(self) -> BevLabels:
        """
        The batched labels with the BEV semantic and CenterNet labels of the current frame alone, without the frame
        dimension, as the visualization reads them.

        Returns:
            the labels.
        """
        return dataclasses.replace(
            self,
            bev_semantic=None if self.bev_semantic is None else self.bev_semantic.apply(lambda tensor: tensor[:, -1]),
            center_net=None if self.center_net is None else self.center_net.apply(lambda tensor: tensor[:, -1]),
        )


def build_trajectory_label(
    scene_api: SceneAPI,
    config: BevPolicyConfig,
) -> jt.Float[torch.Tensor, "poses 3"]:
    """
    The ego's future poses relative to the anchor.

    Args:
        scene_api: scene anchored at the current frame.
        config: BEV policy config.

    Returns:
        the future trajectory as (x, y, yaw).
    """
    trajectory_se2 = sample_ego_se2(
        scene_api=scene_api,
        offsets_us=config.trajectory_offsets_us,
        relative_to_anchor=True,
    )
    return torch.tensor(trajectory_se2.pose_se2_array, dtype=torch.float32)


def build_path_label(
    scene_api: SceneAPI,
    path_config: PathConfig,
) -> jt.Float[torch.Tensor, "path_points 3"]:
    """
    The log's driven path ahead of the ego at evenly spaced distances.

    Args:
        scene_api: scene anchored at the current frame.
        path_config: number and spacing of the path points.

    Returns:
        (x, y, route heading) per path point in the anchor rear-axle frame.
    """
    distances_m = [path_config.spacing_m * (index + 1) for index in range(path_config.num_points)]
    return torch.tensor(get_target_point_poses(scene_api, distances_m), dtype=torch.float32)


def semantic_class_ids(config: BevPolicyConfig) -> list[int]:
    """
    The stored class ids in order: semantic_class_ids, or the default taxonomy's values.

    Args:
        config: BEV policy config.

    Returns:
        the stored class ids.
    """
    class_ids = config.semantic_segmentation_config.semantic_class_ids
    if class_ids is None:
        return [int(member.value) for member in DefaultCameraSegmentationLabel]
    return list(class_ids)


def semantic_classes(config: BevPolicyConfig) -> list[int]:
    """
    The predicted class ids in order: the stored ids minus the merged ones.

    Args:
        config: BEV policy config.

    Returns:
        the predicted class ids.
    """
    class_ids = semantic_class_ids(config)
    merges = config.semantic_segmentation_config.semantic_class_merges
    unknown = (merges.keys() | set(merges.values())) - set(class_ids)
    assert not unknown, f"semantic_class_merges names {sorted(unknown)}, not in semantic_class_ids {class_ids}"
    return [class_id for class_id in class_ids if class_id not in merges]


def depth_m_to_codes(
    depth_m: jt.Float[torch.Tensor, "*batch height width"],
) -> jt.Int32[torch.Tensor, "*batch height width"]:
    """
    Quantizes depth in meters to 16-bit codes of DEPTH_STEP_M each; 0 is no depth.

    Args:
        depth_m: depth in meters, 0 where a pixel has none.

    Returns:
        the code of every pixel, held as int32; a depth beyond the last code takes the last code.
    """
    return depth_m.double().div(DEPTH_STEP_M).round().clamp_(0, MAX_DEPTH_CODE).to(torch.int32)


def depth_codes_to_m(
    depth_codes: jt.Integer[torch.Tensor, "*batch height width"],
) -> jt.Float[torch.Tensor, "*batch height width"]:
    """
    Restores meters from 16-bit depth codes.

    Args:
        depth_codes: the code of every pixel.

    Returns:
        depth in meters, 0 where a pixel has none.
    """
    return depth_codes.double().mul(DEPTH_STEP_M).float()


def merge_semantic_classes(
    semantic: jt.UInt8[torch.Tensor, "*batch height width"],
    config: BevPolicyConfig,
) -> jt.UInt8[torch.Tensor, "*batch height width"]:
    """
    Folds merged classes into their targets and renumbers the pixels to indices into semantic_classes.

    Args:
        semantic: label as built or cached, in the unmerged taxonomy.
        config: BEV policy config.

    Returns:
        the label with every pixel's index into semantic_classes.
    """
    merges = config.semantic_segmentation_config.semantic_class_merges
    if not merges:
        return semantic
    native = config.semantic_segmentation_config.semantic_class_ids is not None
    classes = semantic_classes(config)
    lookup = torch.zeros(256, dtype=torch.uint8)
    for index, class_id in enumerate(semantic_class_ids(config)):
        stored = index if native else class_id
        lookup[stored] = classes.index(merges.get(class_id, class_id))
    return lookup.to(semantic.device)[semantic.long()]


@functools.cache
def _semantic_lookup(
    label_class: type[CameraSegmentationLabel],
    class_ids: tuple[int, ...] | None,
) -> jt.Int16[npt.NDArray[np.int16], " 256"]:
    """
    Lookup table from native class id to its position in class_ids or its default-taxonomy value.

    Args:
        label_class: the dataset's segmentation label enum.
        class_ids: native ids to keep, in order; None maps to the default taxonomy.

    Returns:
        the mapped value per native id, -1 for unmapped ids.
    """
    lookup = np.full(256, -1, dtype=np.int16)
    if class_ids is None:
        for member in label_class:
            lookup[int(member.value)] = int(member.to_default().value)
    else:
        for index, class_id in enumerate(class_ids):
            lookup[class_id] = index
    return lookup


def _map_semantic(
    image: jt.UInt8[npt.NDArray[np.uint8], "height width"],
    label_class: type[CameraSegmentationLabel],
    class_ids: list[int] | None,
) -> jt.UInt8[npt.NDArray[np.uint8], "height width"]:
    """
    Maps native class ids to their positions in class_ids, or to the default taxonomy.

    Args:
        image: segmentation frame of native class ids.
        label_class: the dataset's segmentation label enum.
        class_ids: native ids to keep, in order; None maps to the default taxonomy.

    Returns:
        the frame with every pixel mapped.

    Raises:
        ValueError: if class_ids holds an id label_class does not name, or the frame has an unmapped id.
    """
    if class_ids is not None:
        foreign_ids = set(class_ids) - {int(member.value) for member in label_class}
        if foreign_ids:
            raise ValueError(f"semantic_class_ids {sorted(foreign_ids)} are no {label_class.__name__} members")
    mapped = _semantic_lookup(label_class, None if class_ids is None else tuple(class_ids))[image]
    unknown_ids = np.unique(image[mapped < 0])
    if unknown_ids.size:
        raise ValueError(f"semantic frame contains class ids {unknown_ids.tolist()} with no mapped class")
    return mapped.astype(np.uint8)


def build_perspective_labels(
    scene_api: SceneAPI,
    config: BevPolicyConfig,
) -> tuple[
    jt.UInt8[torch.Tensor, "semantic_height semantic_width"] | None,
    jt.Int32[torch.Tensor, "semantic_height semantic_width"] | None,
]:
    """
    Perspective semantic and depth labels, stitched row by row like the camera feature, each at its head's resolution:
    the camera streams resized with nearest interpolation, or the depth from LiDAR (depth_from_lidar).

    Args:
        scene_api: scene anchored at the current frame.
        config: BEV policy config.

    Returns:
        the semantic label in unmerged class ids and the depth label as 16-bit codes (depth_m_to_codes); None for
        a disabled label.
    """
    semantic_config = config.semantic_segmentation_config
    depth_config = config.depth_config
    camera_config = config.camera_config
    input_cameras = camera_config.input_cameras[scene_api.scene_metadata.dataset]
    frame_rows = camera_frame_rows(scene_api, config)

    def label_grid(downsample_factor: int) -> tuple[int, int]:
        """The label width and the rows per camera row at a head's down-sampling."""
        width = camera_config.image_width // downsample_factor
        height = camera_config.image_height // downsample_factor
        if height % len(frame_rows):
            raise ValueError(
                f"the {height} perspective label rows do not split into the {len(frame_rows)} rows of the stitched "
                "image; image_height / (1 + num_past_camera_rows) must be a multiple of perspective_downsample_factor.",
            )
        return width, height // len(frame_rows)

    def label_canvas(
        at_iteration: Callable[..., Any],
        at_timestamp: Callable[..., Any],
        decode: Callable[[Any, CameraID], npt.NDArray[Any]],
        downsample_factor: int,
    ) -> npt.NDArray[Any]:
        """Stitches every row from the frames its camera row shows: the anchor row at iteration 0, a past row by timestamp."""
        width, row_height = label_grid(downsample_factor)
        rows: list[npt.NDArray[Any]] = []
        for row_index, frames in enumerate(frame_rows):
            images: list[npt.NDArray[Any]] = []
            for camera_id, frame in zip(input_cameras, frames, strict=True):
                camera = (
                    at_iteration(0, camera_id)
                    if row_index == len(frame_rows) - 1
                    else at_timestamp(frame.timestamp, camera_id, criteria="exact")
                )
                assert camera is not None, (
                    f"Camera {camera_id.name} has no label frame at {frame.timestamp.time_us} us for label computation!"
                )
                images.append(decode(camera, camera_id))
            rows.append(
                cv2.resize(np.concatenate(images, axis=1), (width, row_height), interpolation=cv2.INTER_NEAREST),
            )
        return np.concatenate(rows, axis=0)

    semantic: torch.Tensor | None = None
    if semantic_config.use_semantic:
        num_classes = len(semantic_classes(config))
        assert num_classes == semantic_config.num_semantic_classes, (
            f"num_semantic_classes {semantic_config.num_semantic_classes} is not the {num_classes} classes of "
            "semantic_classes"
        )

        def decode_semantic(camera: Any, camera_id: CameraID) -> npt.NDArray[np.uint8]:
            """Maps one semantic frame's native class ids."""
            del camera_id
            metadata = camera.metadata
            assert isinstance(metadata, SegmentationCameraMetadata)
            return _map_semantic(camera.image, metadata.segmentation_label_class, semantic_config.semantic_class_ids)

        semantic = torch.as_tensor(
            label_canvas(
                scene_api.get_camera_semantic_at_iteration,
                scene_api.get_camera_semantic_at_timestamp,
                decode_semantic,
                semantic_config.perspective_downsample_factor,
            ),
            dtype=torch.uint8,
        )

    depth: torch.Tensor | None = None
    if depth_config.use_depth and depth_config.depth_from_lidar:
        box_array, _, box_speeds = extract_relative_bounding_boxes(scene_api, anchor_ego_state_se3(scene_api))
        depth_m = lidar_depth_m(scene_api, frame_rows, config, box_array, box_speeds)
        # Depth 0 marks a pixel without a return; a return nearer than one code still counts.
        depth = torch.where(depth_m > 0, depth_m_to_codes(depth_m).clamp(min=1), 0)
    elif depth_config.use_depth:

        def decode_depth(camera: Any, camera_id: CameraID) -> npt.NDArray[np.float32]:
            """Decodes one depth frame to meters, checking it is stored as the cache codec expects."""
            metadata = camera.metadata
            assert isinstance(metadata, DepthCameraMetadata)
            assert not metadata.has_invalid, (
                f"Depth of {camera_id.name} has an invalid sentinel, which no depth code stands for"
            )
            return metadata.decode_depth(camera.image)

        depth = depth_m_to_codes(
            torch.as_tensor(
                label_canvas(
                    scene_api.get_camera_depth_at_iteration,
                    scene_api.get_camera_depth_at_timestamp,
                    decode_depth,
                    depth_config.perspective_downsample_factor,
                ),
                dtype=torch.float32,
            ),
        )

    return semantic, depth


def build_bev_labels(
    scene_api: SceneAPI,
    config: BevPolicyConfig,
) -> tuple[BevSemanticLabels | None, CenterNetLabels | None]:
    """
    The BEV-semantic and CenterNet labels of one scene, config-gated like the heads.

    Args:
        scene_api: scene anchored at the current frame.
        config: BEV policy config.

    Returns:
        the BEV-semantic and CenterNet labels; None for a disabled head.
    """
    ego_state_se3 = anchor_ego_state_se3(scene_api)
    # None when the log annotates no boxes at this frame, unlike an annotated frame without agents.
    box_detections_se3 = scene_api.get_box_detections_se3_at_iteration(0)
    has_box_annotations = torch.tensor(box_detections_se3 is not None)
    bbse2_array, bbse2_labels, bbse2_speeds = _relative_bounding_boxes(box_detections_se3, ego_state_se3)

    bev_semantic: BevSemanticLabels | None = None
    if config.bev_semantic_config.use_bev_semantic:
        semantic_boxes, semantic_labels = bbse2_array, bbse2_labels
        min_lidar_points = config.bev_semantic_config.min_lidar_points
        if min_lidar_points > 0:
            points = box_lidar_points(scene_api, box_detections_se3, ego_state_se3)
            seen = (points < 0) | (points >= min_lidar_points)
            semantic_boxes = bbse2_array[seen]
            semantic_labels = [label for label, kept in zip(bbse2_labels, seen, strict=True) if kept]
        map_api = scene_api.get_map_api()
        map_metadata = scene_api.get_map_metadata() if map_api is not None else None
        z_gate_m = config.bev_semantic_config.map_z_gate_m if map_metadata and map_metadata.map_has_z else None
        bev_semantic = BevSemanticLabels(
            bev_semantic=_compute_bev_semantic_map(
                map_api,
                ego_state_se3,
                semantic_boxes,
                semantic_labels,
                config,
                z_gate_m,
            ),
            bev_semantic_has_map=torch.tensor(map_api is not None),
            bev_semantic_has_box_annotations=has_box_annotations,
        )

    center_net: CenterNetLabels | None = None
    if config.box_detection_config.detect_boxes:
        center_net = replace(
            _compute_center_net_labels(bbse2_array, bbse2_labels, bbse2_speeds, config),
            center_net_has_box_annotations=has_box_annotations,
        )

    return bev_semantic, center_net


def build_past_boxes_and_rasters(
    scene_api: SceneAPI,
    past_times_us: list[int],
    config: BevPolicyConfig,
    draw_rasters: bool,
) -> tuple[
    list[
        tuple[
            jt.Float64[npt.NDArray[np.float64], "num_boxes 5"],
            list[DefaultBoxDetectionLabel],
            jt.Float64[npt.NDArray[np.float64], " num_boxes"],
            list[str | None],
        ]
    ],
    list[jt.UInt8[torch.Tensor, "bev_height bev_width"]],
]:
    """
    The boxes and, with draw_rasters, the BEV semantic rasters at past times, in the anchor's BEV frame.

    The map is the anchor's; the boxes are the annotations nearest each time, where the agents then were.

    Args:
        scene_api: scene anchored at the current frame.
        past_times_us: the times, e.g. the past camera rows', oldest first.
        config: BEV policy config, whose grid the rasters cover.
        draw_rasters: also draw the BEV semantic raster of every time.

    Returns:
        per time the boxes (x, y, yaw, length, width), their labels, speeds and track tokens, and per time the raster
        when drawn.
    """
    ego_state_se3 = anchor_ego_state_se3(scene_api)
    map_api = scene_api.get_map_api() if draw_rasters else None
    map_metadata = scene_api.get_map_metadata() if map_api is not None else None
    z_gate_m = config.bev_semantic_config.map_z_gate_m if map_metadata and map_metadata.map_has_z else None
    boxes: list[
        tuple[
            jt.Float64[npt.NDArray[np.float64], "num_boxes 5"],
            list[DefaultBoxDetectionLabel],
            jt.Float64[npt.NDArray[np.float64], " num_boxes"],
            list[str | None],
        ]
    ] = []
    rasters: list[torch.Tensor] = []
    for time_us in past_times_us:
        box_detections_se3 = scene_api.get_box_detections_se3_at_timestamp(time_us, criteria="nearest")
        array, labels, speeds = _relative_bounding_boxes(box_detections_se3, ego_state_se3)
        boxes.append((array, labels, speeds, box_track_tokens(box_detections_se3)))
        if draw_rasters:
            rasters.append(
                torch.as_tensor(
                    _compute_bev_semantic_map(map_api, ego_state_se3, array, labels, config, z_gate_m),
                    dtype=torch.uint8,
                ),
            )
    return boxes, rasters


def _compute_center_net_labels(
    bbse2_array: jt.Float64[npt.NDArray[np.float64], "num_boxes 5"],
    bbse2_labels: list[DefaultBoxDetectionLabel],
    bbse2_speeds: jt.Float64[npt.NDArray[np.float64], " num_boxes"],
    config: BevPolicyConfig,
) -> CenterNetLabels:
    """
    Rasterizes the boxes into CenterNet label maps on the down-sampled BEV raster.

    Args:
        bbse2_array: ego-relative boxes (x, y, yaw, length, width).
        bbse2_labels: label of each box.
        bbse2_speeds: speed of each box in m/s.
        config: BEV policy config.

    Returns:
        the CenterNet labels; boxes of no detection class or off the raster are skipped.
    """
    down = config.bev_semantic_config.bev_downsample_factor
    height = config.lidar_config.bev_height_pixel // down
    width = config.lidar_config.bev_width_pixel // down
    pixels_per_meter = config.lidar_config.bev_pixels_per_meter / down

    label_to_class = {
        label: class_idx
        for class_idx, labels in config.box_detection_config.detection_classes.items()
        for label in labels
    }

    heatmap = np.zeros(
        (config.box_detection_config.num_box_classes, height, width),
        dtype=np.float32,
    )
    wh = np.zeros((2, height, width), dtype=np.float32)
    offset = np.zeros((2, height, width), dtype=np.float32)
    yaw = np.zeros((2, height, width), dtype=np.float32)
    velocity = np.zeros((1, height, width), dtype=np.float32)
    pixel_weight = np.zeros((2, height, width), dtype=np.float32)
    num_boxes = 0

    for box, label, speed in zip(
        bbse2_array,
        bbse2_labels,
        bbse2_speeds,
        strict=True,
    ):
        class_idx = label_to_class.get(label)
        if class_idx is None:
            continue
        col = (box[BoundingBoxSE2Index.X] - config.lidar_config.bev_min_x_m) * pixels_per_meter
        row = (box[BoundingBoxSE2Index.Y] - config.lidar_config.bev_min_y_m) * pixels_per_meter
        # floor, not int(), so col/row in (-1, 0) do not land on index 0.
        col_idx, row_idx = math.floor(col), math.floor(row)
        if not (0 <= col_idx < width and 0 <= row_idx < height):
            continue

        length_px = box[BoundingBoxSE2Index.LENGTH] * pixels_per_meter
        width_px = box[BoundingBoxSE2Index.WIDTH] * pixels_per_meter
        radius = max(
            1,
            gaussian_radius(
                [width_px, length_px],
                _CENTER_NET_GAUSSIAN_MIN_OVERLAP,
            ),
        )
        gen_gaussian_target(heatmap[class_idx], [col_idx, row_idx], radius)

        wh[:, row_idx, col_idx] = (length_px, width_px)
        offset[:, row_idx, col_idx] = (col - col_idx, row - row_idx)
        box_yaw = float(box[BoundingBoxSE2Index.YAW])
        yaw[:, row_idx, col_idx] = (math.sin(box_yaw), math.cos(box_yaw))
        velocity[0, row_idx, col_idx] = speed
        pixel_weight[:, row_idx, col_idx] = 1.0
        num_boxes += 1

    return CenterNetLabels(
        center_net_heatmap=torch.as_tensor(heatmap),
        center_net_wh=torch.as_tensor(wh),
        center_net_offset=torch.as_tensor(offset),
        center_net_yaw=torch.as_tensor(yaw),
        center_net_pixel_weight=torch.as_tensor(pixel_weight),
        center_net_avg_factor=torch.tensor(num_boxes, dtype=torch.float32),
        center_net_has_box_annotations=torch.tensor(True),
        center_net_velocity=torch.as_tensor(velocity) if config.box_detection_config.predict_box_velocity else None,
    )


def _decode_center_net_labels(
    center_net: CenterNetLabels,
    config: BevPolicyConfig,
) -> tuple[jt.Float[torch.Tensor, "num_boxes 6"], jt.Int64[torch.Tensor, " num_boxes"]]:
    """
    The boxes one sample's CenterNet label maps encode: the inverse of _compute_center_net_labels.

    Each box sits at the cell its center fell in, with its sub-cell offset, size, yaw sine and cosine and speed stored
    at that cell and a heatmap peak of one in its class channel. Two boxes in one cell keep only the later one.

    Args:
        center_net: one sample's labels, without a batch dimension.
        config: BEV policy config the labels were built with.

    Returns:
        the boxes as (x, y, length, width, yaw, speed) in meters, radians and m/s in the ego frame, and each box's
        detection class.
    """
    lidar = config.lidar_config
    pixels_per_meter = lidar.bev_pixels_per_meter / config.bev_semantic_config.bev_downsample_factor
    rows, cols = torch.nonzero(center_net.center_net_pixel_weight[0] > 0, as_tuple=True)
    # The first class with a peak; two classes peak at one cell only when boxes of both share it.
    classes = (center_net.center_net_heatmap[:, rows, cols] >= 1.0).to(torch.int64).argmax(dim=0)
    offset = center_net.center_net_offset[:, rows, cols]
    x = (cols + offset[0]) / pixels_per_meter + lidar.bev_min_x_m
    y = (rows + offset[1]) / pixels_per_meter + lidar.bev_min_y_m
    length, width = center_net.center_net_wh[:, rows, cols] / pixels_per_meter
    yaw_sin, yaw_cos = center_net.center_net_yaw[:, rows, cols]
    yaw = torch.atan2(yaw_sin, yaw_cos)
    velocity = center_net.center_net_velocity
    speed = velocity[0, rows, cols] if velocity is not None else torch.zeros_like(x)
    return torch.stack([x, y, length, width, yaw, speed], dim=1).float(), classes


def image_detr_label_region(config: BevPolicyConfig) -> tuple[float, float, float, float]:
    """
    The region of the image DETR decoder's box centers: the DETR config's bounds, the BEV grid's where unset.

    Args:
        config: BEV policy config.

    Returns:
        min x, max x, min y and max y in meters in the ego frame.
    """
    detr, grid = config.image_detr_config, config.lidar_config
    return (
        grid.bev_min_x_m if detr.min_x_m is None else detr.min_x_m,
        grid.bev_max_x_m if detr.max_x_m is None else detr.max_x_m,
        grid.bev_min_y_m if detr.min_y_m is None else detr.min_y_m,
        grid.bev_max_y_m if detr.max_y_m is None else detr.max_y_m,
    )


def seen_detr_boxes(
    boxes: jt.Float[torch.Tensor, "num_boxes 6"],
    camera_geometry: dict[str, torch.Tensor],
    config: BevPolicyConfig,
    row: int,
) -> jt.Bool[torch.Tensor, " num_boxes"]:
    """
    Which boxes the image DETR decoder is trained on in one camera row: those in the label region whose center a camera
    of that row sees.

    A box counts as seen when its center, a meter above the ground, projects inside the image of one of the row's
    cameras.

    Args:
        boxes: the boxes at the row's time as (x, y, length, width, yaw, speed) in the frame of camera_from_bev.
        camera_geometry: the sample's camera_from_bev and camera_model, every row's.
        config: BEV policy config.
        row: the camera row, 0 the oldest.

    Returns:
        per box, whether it is a target.
    """
    min_x_m, max_x_m, min_y_m, max_y_m = image_detr_label_region(config)
    x, y = boxes[:, 0], boxes[:, 1]
    inside = (x >= min_x_m) & (x <= max_x_m) & (y >= min_y_m) & (y <= max_y_m)
    camera_from_bev, camera_model = camera_geometry["camera_from_bev"], camera_geometry["camera_model"]
    box_centers = torch.cat([boxes[:, :2], torch.full((len(boxes), 1), _BOX_CENTER_HEIGHT_M)], dim=1)
    _, in_view = project_pillars(box_centers, camera_from_bev[None, row : row + 1], camera_model[None, row : row + 1])
    return inside & in_view[0, 0].any(dim=0)


def padded_detr_slots(
    boxes: jt.Float[torch.Tensor, "num_boxes 6"],
    classes: jt.Int64[torch.Tensor, " num_boxes"],
    config: BevPolicyConfig,
) -> tuple[jt.Int64[torch.Tensor, " slots"], jt.Float[torch.Tensor, "slots 6"]]:
    """
    The boxes in max_num_boxes slots, nearest first; the farthest beyond the slots drop, the rest pad as no object.

    Args:
        boxes: (x, y, length, width, yaw, speed) per box.
        classes: each box's detection class.
        config: BEV policy config.

    Returns:
        the class per slot, num_box_classes on the padding, and the box per slot, zero on the padding.
    """
    num_slots = config.box_detection_config.max_num_boxes
    nearest_first = torch.argsort(torch.hypot(boxes[:, 0], boxes[:, 1]))[:num_slots]
    padded_boxes = torch.zeros(num_slots, 6)
    padded_classes = torch.full((num_slots,), config.box_detection_config.num_box_classes, dtype=torch.int64)
    padded_boxes[: len(nearest_first)] = boxes[nearest_first]
    padded_classes[: len(nearest_first)] = classes[nearest_first]
    return padded_classes, padded_boxes


def image_detr_labels(
    boxes: jt.Float[torch.Tensor, "num_boxes 6"],
    classes: jt.Int64[torch.Tensor, " num_boxes"],
    has_box_annotations: jt.Bool[torch.Tensor, ""],
    camera_geometry: dict[str, torch.Tensor],
    config: BevPolicyConfig,
) -> DetrBoxLabels:
    """
    The image DETR decoder's targets of the current camera row: its seen boxes, nearest first.

    Args:
        boxes: the boxes at the current time as (x, y, length, width, yaw, speed) in the frame of camera_from_bev.
        classes: each box's detection class.
        has_box_annotations: whether the source annotates boxes.
        camera_geometry: the sample's camera_from_bev and camera_model.
        config: BEV policy config.

    Returns:
        the padded labels, one frame.
    """
    seen = seen_detr_boxes(boxes, camera_geometry, config, config.camera_config.num_camera_rows - 1)
    padded_classes, padded_boxes = padded_detr_slots(boxes[seen], classes[seen], config)
    return DetrBoxLabels(
        detr_box_classes=padded_classes[None],
        detr_boxes=padded_boxes[None],
        detr_has_box_annotations=has_box_annotations,
    )


def build_image_detr_labels(
    scene_api: SceneAPI,
    cached: dict[str, torch.Tensor],
    center_net: CenterNetLabels,
    config: BevPolicyConfig,
) -> DetrBoxLabels:
    """
    The image DETR decoder's targets from the boxes of the CenterNet labels, which end at the BEV grid.

    Args:
        scene_api: scene anchored at the current frame, read for the cameras unless they are cached.
        cached: the sample's cached tensors.
        center_net: the sample's CenterNet labels.
        config: BEV policy config.

    Returns:
        the padded labels.
    """
    min_x_m, max_x_m, min_y_m, max_y_m = image_detr_label_region(config)
    grid = config.lidar_config
    if (
        min_x_m < grid.bev_min_x_m
        or max_x_m > grid.bev_max_x_m
        or min_y_m < grid.bev_min_y_m
        or max_y_m > grid.bev_max_y_m
    ):
        raise ValueError(
            "the CenterNet labels end at the BEV grid; DETR labels past it need the raw boxes of the augmented BEVFormer.",
        )
    boxes, classes = _decode_center_net_labels(center_net, config)
    camera_from_bev, camera_model = (
        (cached["camera_from_bev"], cached["camera_model"])
        if "camera_from_bev" in cached
        else build_camera_geometry(scene_api, camera_frame_rows(scene_api, config), config)
    )
    return image_detr_labels(
        boxes,
        classes,
        center_net.center_net_has_box_annotations,
        {"camera_from_bev": camera_from_bev, "camera_model": camera_model},
        config,
    )


def _compute_bev_semantic_map(
    map_api: MapAPI | None,
    ego_state_se3: EgoStateSE3,
    bbse2_array: jt.Float64[npt.NDArray[np.float64], "num_boxes 5"],
    bbse2_labels: list[DefaultBoxDetectionLabel],
    config: BevPolicyConfig,
    z_gate_m: float | None = None,
) -> jt.UInt8[torch.Tensor, "height width"]:
    """
    Computes the BEV semantic raster; without a map only the box classes are drawn.

    Args:
        map_api: the scene's map, or None.
        ego_state_se3: the anchor's ego state.
        bbse2_array: ego-relative boxes (x, y, yaw, length, width).
        bbse2_labels: label of each box.
        config: BEV policy config.
        z_gate_m: height window around the ego that map objects must lie in; None draws all.

    Returns:
        the class index of every BEV pixel, later classes drawn over earlier ones.
    """
    bev_semantic_map = np.zeros(
        (
            config.lidar_config.bev_height_pixel,
            config.lidar_config.bev_width_pixel,
        ),
        dtype=np.uint8,
    )
    for label, (
        entity_type,
        layers,
    ) in config.bev_semantic_config.selected_bev_semantic_classes.items():
        if entity_type == "polygon":
            if map_api is None:
                continue
            entity_mask = _compute_map_polygon_mask(
                map_api,
                ego_state_se3,
                cast("list[MapLayer]", layers),
                config,
                z_gate_m,
            )
        elif entity_type == "linestring":
            if map_api is None:
                continue
            entity_mask = _compute_map_linestring_mask(
                map_api,
                ego_state_se3,
                cast("list[MapLayer]", layers),
                config,
                z_gate_m,
            )
        else:
            entity_mask = _compute_box_mask(
                bbse2_array,
                bbse2_labels,
                cast("list[DefaultBoxDetectionLabel]", layers),
                config,
            )
        bev_semantic_map[entity_mask] = label

    return torch.as_tensor(bev_semantic_map)


def _bev_query_radius(config: BevPolicyConfig) -> float:
    """
    Map query radius covering the BEV grid, from its largest boundary extent.

    Args:
        config: BEV policy config.

    Returns:
        the radius in meters.
    """
    return max(
        abs(config.lidar_config.bev_min_x_m),
        config.lidar_config.bev_max_x_m,
        abs(config.lidar_config.bev_min_y_m),
        config.lidar_config.bev_max_y_m,
    )


def _within_z_gate(
    vertices_xyz: jt.Float64[npt.NDArray[np.float64], "n 3"],
    ego_point_3d: Point3D,
    z_gate_m: float,
) -> bool:
    """
    Whether the vertex nearest to the ego in XY lies within z_gate_m of the ego height.

    Args:
        vertices_xyz: the map object's vertices.
        ego_point_3d: the ego rear-axle position.
        z_gate_m: the allowed height difference in meters.

    Returns:
        whether the map object is on the ego's level.
    """
    nearest = np.argmin(
        np.hypot(
            vertices_xyz[:, Point3DIndex.X] - ego_point_3d.x,
            vertices_xyz[:, Point3DIndex.Y] - ego_point_3d.y,
        ),
    )
    return bool(abs(float(vertices_xyz[nearest, Point3DIndex.Z]) - ego_point_3d.z) <= z_gate_m)


def _compute_map_polygon_mask(
    map_api: MapAPI,
    ego_state_se3: EgoStateSE3,
    layers: list[MapLayer],
    config: BevPolicyConfig,
    z_gate_m: float | None = None,
) -> jt.Bool[npt.NDArray[np.bool_], "bev_height bev_width"]:
    """
    Binary BEV mask of the given polygon map layers, skipping objects outside the z gate.

    Args:
        map_api: the scene's map.
        ego_state_se3: the anchor's ego state.
        layers: the polygon map layers to draw.
        config: BEV policy config.
        z_gate_m: height window around the ego that map objects must lie in; None draws all.

    Returns:
        the mask of pixels covered by the layers.
    """
    ego_pose_se2 = ego_state_se3.rear_axle_se2
    ego_point_3d = ego_state_se3.rear_axle_3d

    map_object_dict = map_api.get_map_objects_in_radius(
        point=ego_state_se3.rear_axle_2d,
        radius=_bev_query_radius(config),
        layers=layers,  # type: ignore[arg-type]
    )
    mask = np.zeros(
        (
            config.lidar_config.bev_height_pixel,
            config.lidar_config.bev_width_pixel,
        ),
        dtype=np.uint8,
    )
    for layer in layers:
        for map_object in map_object_dict[layer]:
            assert isinstance(map_object, BaseMapSurfaceObject), "Map object should be polygon type!"
            if z_gate_m is not None and not _within_z_gate(map_object.outline_3d.array, ego_point_3d, z_gate_m):
                continue
            polygon = cast(
                Polygon,
                _geometry_local_coords(
                    map_object.shapely_polygon,
                    ego_pose_se2,
                ),
            )
            exterior = np.array(polygon.exterior.coords).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [_coords_to_pixel(exterior, config)], color=255)  # type: ignore[arg-type]
    return mask > 0


def _compute_map_linestring_mask(
    map_api: MapAPI,
    ego_state_se3: EgoStateSE3,
    layers: list[MapLayer],
    config: BevPolicyConfig,
    z_gate_m: float | None = None,
) -> jt.Bool[npt.NDArray[np.bool_], "bev_height bev_width"]:
    """
    Binary BEV mask of the given linestring map layers, skipping lanes outside the z gate.

    Args:
        map_api: the scene's map.
        ego_state_se3: the anchor's ego state.
        layers: the lane map layers whose centerlines to draw.
        config: BEV policy config.
        z_gate_m: height window around the ego that lanes must lie in; None draws all.

    Returns:
        the mask of pixels on the centerlines.
    """
    ego_pose_se2 = ego_state_se3.rear_axle_se2
    ego_point_3d = ego_state_se3.rear_axle_3d
    map_object_dict = map_api.get_map_objects_in_radius(
        point=ego_state_se3.rear_axle_2d,
        radius=_bev_query_radius(config),
        layers=layers,  # type: ignore[arg-type]
    )
    mask = np.zeros(
        (
            config.lidar_config.bev_height_pixel,
            config.lidar_config.bev_width_pixel,
        ),
        dtype=np.uint8,
    )
    for layer in layers:
        for map_object in map_object_dict[layer]:
            lane = cast(Lane, map_object)
            if z_gate_m is not None and not _within_z_gate(lane.centerline_3d.array, ego_point_3d, z_gate_m):
                continue
            linestring: LineString = _geometry_local_coords(
                lane.centerline_2d.linestring,
                ego_pose_se2,
            )  # type: ignore[assignment]
            points = np.array(linestring.coords).reshape((-1, 1, 2))
            cv2.polylines(
                mask,
                [_coords_to_pixel(points, config)],
                isClosed=False,
                color=255,
                thickness=2,
            )  # type: ignore[arg-type]
    return mask > 0


def _compute_box_mask(
    bbse2_array: jt.Float64[npt.NDArray[np.float64], "num_boxes 5"],
    bbse2_labels: list[DefaultBoxDetectionLabel],
    layers: list[DefaultBoxDetectionLabel],
    config: BevPolicyConfig,
) -> jt.Bool[npt.NDArray[np.bool_], "bev_height bev_width"]:
    """
    Binary BEV mask of the boxes with the given labels; pedestrians are scaled up to stay visible.

    Args:
        bbse2_array: ego-relative boxes (x, y, yaw, length, width).
        bbse2_labels: label of each box.
        layers: the box labels to draw.
        config: BEV policy config.

    Returns:
        the mask of pixels covered by the boxes.
    """
    mask = np.zeros(
        (
            config.lidar_config.bev_height_pixel,
            config.lidar_config.bev_width_pixel,
        ),
        dtype=np.uint8,
    )

    layer_set = set(layers)
    keep = np.fromiter(
        (label in layer_set for label in bbse2_labels),
        dtype=bool,
        count=len(bbse2_labels),
    )
    if keep.any():
        boxes = bbse2_array[keep].copy()
        kept_labels = [label for label in bbse2_labels if label in layer_set]
        for box, label in zip(boxes, kept_labels, strict=True):
            if label == DefaultBoxDetectionLabel.PERSON:
                box[BoundingBoxSE2Index.LENGTH] = max(
                    box[BoundingBoxSE2Index.LENGTH] * config.bev_semantic_config.pedestrian_bev_extent_scale,
                    config.bev_semantic_config.pedestrian_bev_min_extent_m,
                )
                box[BoundingBoxSE2Index.WIDTH] = max(
                    box[BoundingBoxSE2Index.WIDTH] * config.bev_semantic_config.pedestrian_bev_extent_scale,
                    config.bev_semantic_config.pedestrian_bev_min_extent_m,
                )
        for box_corners in bbse2_array_to_corners_array(boxes):
            cv2.fillPoly(
                mask,
                [_coords_to_pixel(box_corners.reshape((-1, 1, 2)), config)],
                color=255,
            )  # type: ignore[arg-type]
    return mask > 0


def extract_relative_bounding_boxes(
    scene_api: SceneAPI,
    ego_state_se3: EgoStateSE3,
) -> tuple[
    jt.Float64[npt.NDArray[np.float64], "num_boxes 5"],
    list[DefaultBoxDetectionLabel],
    jt.Float64[npt.NDArray[np.float64], " num_boxes"],
]:
    """
    The anchor tick's box detections as ego-relative SE2 arrays with labels and speeds.

    Args:
        scene_api: scene anchored at the current frame.
        ego_state_se3: the anchor's ego state.

    Returns:
        the boxes (x, y, yaw, length, width), their labels and speeds; empty without annotations.
    """
    return _relative_bounding_boxes(scene_api.get_box_detections_se3_at_iteration(0), ego_state_se3)


def _positive_boxes(box_detections_se3: BoxDetectionsSE3) -> list[BoxDetectionSE3]:
    """
    The boxes with positive extents, in the order _relative_bounding_boxes keeps them.

    Args:
        box_detections_se3: the frame's box detections.

    Returns:
        the boxes.
    """
    # CARLA exports some boxes with non-positive extents.
    return [
        box_detection
        for box_detection in box_detections_se3.box_detections
        if box_detection.bounding_box_se2.array[BoundingBoxSE2Index.LENGTH] > 0
        and box_detection.bounding_box_se2.array[BoundingBoxSE2Index.WIDTH] > 0
    ]


def box_track_tokens(box_detections_se3: BoxDetectionsSE3 | None) -> list[str | None]:
    """
    Each box's track token, in the order of _relative_bounding_boxes.

    Args:
        box_detections_se3: the frame's box detections; None for a frame without annotations.

    Returns:
        the token per box; None for a box without one.
    """
    if box_detections_se3 is None:
        return []
    return [box_detection.attributes.track_token or None for box_detection in _positive_boxes(box_detections_se3)]


def box_lidar_points(
    scene_api: SceneAPI,
    box_detections_se3: BoxDetectionsSE3 | None,
    ego_state_se3: EgoStateSE3,
) -> jt.Float64[npt.NDArray[np.float64], " num_boxes"]:
    """
    The LiDAR points of the anchor sweep inside each box's 3D extent, in the order of _relative_bounding_boxes.

    Args:
        scene_api: scene anchored at the current frame.
        box_detections_se3: the frame's box detections; None for a frame without annotations.
        ego_state_se3: the anchor's ego state; the sweep is moved into its rear-axle frame.

    Returns:
        the count per box; -1 for every box when the frame has no LiDAR sweep.
    """
    if box_detections_se3 is None:
        return np.zeros(0, dtype=np.float64)
    boxes = _positive_boxes(box_detections_se3)
    sweep = anchor_sweep(scene_api)
    if sweep is None:
        return np.full(len(boxes), -1.0)
    # The sweep's points lie in the ego frame at the sweep's time, which can sit tens of ms off the anchor's.
    sweep_xyz = sweep_in_anchor_frame(scene_api, sweep, ego_state_se3).astype(np.float64)
    points = rel_to_abs_points_3d_array(ego_state_se3.rear_axle_se3, sweep_xyz)
    counts = np.zeros(len(boxes), dtype=np.float64)
    for index, box_detection in enumerate(boxes):
        box = box_detection.bounding_box_se3
        center = box.center_se3
        half_extent = np.array([box.length, box.width, box.height]) / 2.0
        # Only the points within the box's half diagonal of its center can lie inside it.
        near = np.sum(np.square(points - center.point_3d.array), axis=-1) <= float(np.sum(np.square(half_extent)))
        local = abs_to_rel_points_3d_array(center, points[near])
        counts[index] = float(np.all(np.abs(local) <= half_extent, axis=-1).sum())
    return counts


def _relative_bounding_boxes(
    box_detections_se3: BoxDetectionsSE3 | None,
    ego_state_se3: EgoStateSE3,
) -> tuple[
    jt.Float64[npt.NDArray[np.float64], "num_boxes 5"],
    list[DefaultBoxDetectionLabel],
    jt.Float64[npt.NDArray[np.float64], " num_boxes"],
]:
    """
    Box detections as ego-relative SE2 arrays with labels and speeds.

    Args:
        box_detections_se3: the frame's box detections; None for a frame without annotations.
        ego_state_se3: the ego state whose rear axle is the origin.

    Returns:
        the boxes (x, y, yaw, length, width), their labels and speeds; empty for None.
    """
    if box_detections_se3 is None:
        return np.zeros((0, len(BoundingBoxSE2Index)), dtype=np.float64), [], np.zeros(0, dtype=np.float64)
    box_detections_se2 = [box_detection.box_detection_se2 for box_detection in _positive_boxes(box_detections_se3)]

    bbse2_array = np.zeros(
        (len(box_detections_se2), len(BoundingBoxSE2Index)),
        dtype=np.float64,
    )
    bbse2_labels: list[DefaultBoxDetectionLabel] = []
    bbse2_speeds = np.zeros(len(box_detections_se2), dtype=np.float64)
    for box_idx, box_detection in enumerate(box_detections_se2):
        bbse2_array[box_idx] = box_detection.bounding_box_se2.array
        bbse2_labels.append(box_detection.attributes.default_label)
        velocity_2d = box_detection.velocity_2d
        if velocity_2d is not None:
            bbse2_speeds[box_idx] = float(np.linalg.norm(velocity_2d.array))

    se2_slice = BoundingBoxSE2Index.SE2
    bbse2_array[..., se2_slice] = abs_to_rel_se2_array(
        origin=ego_state_se3.rear_axle_se2,
        pose_se2_array=bbse2_array[..., se2_slice],
    )

    return bbse2_array, bbse2_labels, bbse2_speeds


def _geometry_local_coords(
    geometry: BaseGeometry,
    origin: PoseSE2,
) -> BaseGeometry:
    """
    Transforms a shapely geometry into the local coordinates of the origin pose.

    Args:
        geometry: the geometry in global coordinates.
        origin: the pose of the local frame.

    Returns:
        the geometry in the local frame.
    """
    cos, sin = np.cos(origin.yaw), np.sin(origin.yaw)
    translated_geometry = affinity.affine_transform(
        geometry,
        [1, 0, 0, 1, -origin.x, -origin.y],
    )
    return affinity.affine_transform(
        translated_geometry,
        [cos, sin, -sin, cos, 0, 0],
    )


def _coords_to_pixel(
    coords: npt.NDArray[np.float64],
    config: BevPolicyConfig,
) -> npt.NDArray[np.int32]:
    """
    Transforms ego-frame (x, y) coordinates into (column, row) pixel indices of the BEV raster.

    Args:
        coords: ego-frame coordinates, (x, y) in the last axis.
        config: BEV policy config.

    Returns:
        the pixel indices, same shape as coords.
    """
    pixel = np.empty_like(coords)
    pixel[..., 0] = (
        coords[..., 0] - config.lidar_config.bev_min_x_m
    ) * config.lidar_config.bev_pixels_per_meter  # column = x
    pixel[..., 1] = (
        coords[..., 1] - config.lidar_config.bev_min_y_m
    ) * config.lidar_config.bev_pixels_per_meter  # row = y
    return pixel.astype(np.int32)
