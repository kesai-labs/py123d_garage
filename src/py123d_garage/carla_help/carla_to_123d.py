# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Conversions from CARLA's left-handed frames (y right) to 123D's ISO 8855 frames (y left)."""

from __future__ import annotations

import carla
import jaxtyping as jt
import numpy as np
import numpy.typing as npt
from py123d.datatypes import EgoStateSE3Metadata, TrafficLightStatus
from py123d.geometry import EulerAngles, PoseSE3, Quaternion, Vector3D
from py123d.geometry.transform import translate_se3_along_body_frame
from py123d.geometry.utils.rotation_utils import (
    get_quaternion_array_from_rotation_matrices,
    get_rotation_matrices_from_euler_array,
)
from py123d.parser.utils.sensor_utils.camera_conventions import convert_camera_convention

_TRAFFIC_LIGHT_STATUS: dict[carla.TrafficLightState, TrafficLightStatus] = {
    carla.TrafficLightState.Green: TrafficLightStatus.GREEN,
    carla.TrafficLightState.Yellow: TrafficLightStatus.YELLOW,
    carla.TrafficLightState.Red: TrafficLightStatus.RED,
    carla.TrafficLightState.Off: TrafficLightStatus.OFF,
    carla.TrafficLightState.Unknown: TrafficLightStatus.UNKNOWN,
}


def traffic_light_status(state: carla.TrafficLightState) -> TrafficLightStatus:
    """
    Converts a CARLA traffic light state.

    Args:
        state: the CARLA state.

    Returns:
        the 123D status; UNKNOWN for a state 123D has no status for.
    """
    return _TRAFFIC_LIGHT_STATUS.get(state, TrafficLightStatus.UNKNOWN)


def iso_quaternion(roll_deg: float, pitch_deg: float, yaw_deg: float) -> Quaternion:
    """
    Converts a CARLA rotation to ISO 8855.

    Args:
        roll_deg: CARLA roll in degrees.
        pitch_deg: CARLA pitch in degrees.
        yaw_deg: CARLA yaw in degrees.

    Returns:
        the rotation with pitch and yaw inverted.
    """
    euler_angles = EulerAngles(roll=np.deg2rad(roll_deg), pitch=-np.deg2rad(pitch_deg), yaw=-np.deg2rad(yaw_deg))
    return Quaternion.from_rotation_matrix(euler_angles.rotation_matrix)


def iso_pose(x: float, y: float, z: float, roll_deg: float, pitch_deg: float, yaw_deg: float) -> PoseSE3:
    """
    Converts a CARLA pose to ISO 8855.

    Args:
        x: CARLA x in meters.
        y: CARLA y in meters.
        z: CARLA z in meters.
        roll_deg: CARLA roll in degrees.
        pitch_deg: CARLA pitch in degrees.
        yaw_deg: CARLA yaw in degrees.

    Returns:
        the pose with y, pitch and yaw inverted.
    """
    quaternion = iso_quaternion(roll_deg, pitch_deg, yaw_deg)
    return PoseSE3(x=x, y=-y, z=z, qw=quaternion.qw, qx=quaternion.qx, qy=quaternion.qy, qz=quaternion.qz)


def actor_center_pose(actor: carla.Actor) -> PoseSE3:
    """
    Reads the pose of an actor's box center.

    Args:
        actor: a CARLA actor with a bounding box.

    Returns:
        the global ISO 8855 pose of the box center.
    """
    transform = actor.get_transform()
    location, rotation = transform.location, transform.rotation
    pose = iso_pose(location.x, location.y, location.z, rotation.roll, rotation.pitch, rotation.yaw)
    box_location = actor.bounding_box.location
    return translate_se3_along_body_frame(pose, Vector3D(x=box_location.x, y=-box_location.y, z=box_location.z))


def actor_center_poses(actors: list[carla.Actor]) -> list[PoseSE3]:
    """
    Reads the poses of many actors' box centers at once, bit for bit equal to actor_center_pose per actor.

    Args:
        actors: CARLA actors with bounding boxes.

    Returns:
        the global ISO 8855 pose of each box center.
    """
    if not actors:
        return []
    transforms = [actor.get_transform() for actor in actors]
    boxes = [actor.bounding_box.location for actor in actors]
    degrees = np.array([[t.rotation.roll, t.rotation.pitch, t.rotation.yaw] for t in transforms], dtype=np.float64)
    euler_angles = np.stack([np.deg2rad(degrees[:, 0]), -np.deg2rad(degrees[:, 1]), -np.deg2rad(degrees[:, 2])], -1)
    quaternions = get_quaternion_array_from_rotation_matrices(get_rotation_matrices_from_euler_array(euler_angles))
    # PoseSE3.rotation_matrix takes the single-quaternion path of py123d, which normalizes by 1 / sqrt(q . q)
    # computed per quaternion; the batched normalization of py123d rounds differently.
    inverse_norms = 1.0 / np.sqrt(np.array([quaternion.dot(quaternion) for quaternion in quaternions]))
    qw, qx, qy, qz = (quaternions[:, index] * inverse_norms for index in range(4))
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    rotations = np.stack(
        [
            np.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], -1),
            np.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], -1),
            np.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], -1),
        ],
        -2,
    )
    box_offsets = np.array([[box.x, -box.y, box.z] for box in boxes], dtype=np.float64)
    positions = np.array([[t.location.x, -t.location.y, t.location.z] for t in transforms], dtype=np.float64)
    centers = positions + (rotations @ box_offsets[..., None])[..., 0]
    return [
        PoseSE3.from_array(np.concatenate([center, quaternion]), copy=False)
        for center, quaternion in zip(centers, quaternions, strict=True)
    ]


def ego_metadata(vehicle: carla.Vehicle, imu_on_ground: bool = False) -> EgoStateSE3Metadata:
    """
    Measures the ego blueprint.

    Args:
        vehicle: the ego vehicle.
        imu_on_ground: the IMU origin lies on the ground under the rear axle instead of at axle height.

    Returns:
        box size, wheelbase and the rear axle as the IMU origin.
    """
    box = vehicle.bounding_box
    transform = vehicle.get_transform()
    wheels = vehicle.get_physics_control().wheels
    # CARLA 0.9 gives a wheel's position in centimeters, CARLA 1.0 its location in meters.
    wheel_locations = [wheel.location if hasattr(wheel, "location") else wheel.position / 100.0 for wheel in wheels]
    forward = transform.get_forward_vector()
    wheels_along_forward = sorted(
        (location.x - transform.location.x) * forward.x + (location.y - transform.location.y) * forward.y
        for location in wheel_locations
    )
    rear_axle = 0.5 * (wheels_along_forward[0] + wheels_along_forward[1])
    front_axle = 0.5 * (wheels_along_forward[2] + wheels_along_forward[3])
    # The axle stands a wheel radius above the road, where the vehicle's origin lies. The wheels' own height is not
    # used: the ego is measured right after its spawn, before it has settled on its suspension.
    axle_height = float(
        np.mean([wheel.wheel_radius if hasattr(wheel, "wheel_radius") else wheel.radius for wheel in wheels]) / 100.0,
    )
    if imu_on_ground:
        axle_height = 0.0
    return EgoStateSE3Metadata(
        vehicle_name=vehicle.type_id.replace(".", "_"),
        width=2 * box.extent.y,
        length=2 * box.extent.x,
        height=2 * box.extent.z,
        wheel_base=front_axle - rear_axle,
        center_to_imu_se3=PoseSE3(
            x=box.location.x - rear_axle,
            y=0.0,
            z=box.location.z - axle_height,
            qw=1.0,
            qx=0.0,
            qy=0.0,
            qz=0.0,
        ),
        rear_axle_to_imu_se3=PoseSE3.identity(),
    )


def mount_to_imu(
    x: float,
    y: float,
    z: float,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    vehicle: carla.Vehicle,
    metadata: EgoStateSE3Metadata,
) -> PoseSE3:
    """
    Converts a sensor mount in CARLA's vehicle frame to the rear-axle frame.

    Args:
        x: mount x in meters.
        y: mount y in meters.
        z: mount z in meters.
        roll_deg: mount roll in degrees.
        pitch_deg: mount pitch in degrees.
        yaw_deg: mount yaw in degrees.
        vehicle: the ego vehicle.
        metadata: the ego's metadata.

    Returns:
        the mount's ISO 8855 pose in the rear-axle frame.
    """
    box_location = vehicle.bounding_box.location
    return iso_pose(
        x - box_location.x + metadata.rear_axle_to_center_longitudinal,
        y,
        z - box_location.z + metadata.rear_axle_to_center_vertical,
        roll_deg,
        pitch_deg,
        yaw_deg,
    )


def camera_to_imu(mount: PoseSE3) -> PoseSE3:
    """
    Converts a camera mount to the 123D extrinsic.

    Args:
        mount: the mount's ISO 8855 pose in the rear-axle frame.

    Returns:
        the same pose in the OpenCV camera convention.
    """
    return convert_camera_convention(mount, from_convention="pXpZmY", to_convention="pZmYpX")


def mount_rotation(roll_deg: float, pitch_deg: float, yaw_deg: float) -> jt.Float[npt.NDArray, "3 3"]:
    """
    Builds the rotation of a sensor mount.

    Args:
        roll_deg: mount roll in degrees.
        pitch_deg: mount pitch in degrees.
        yaw_deg: mount yaw in degrees.

    Returns:
        the rotation from the sensor frame to CARLA's vehicle frame.
    """
    roll, pitch, yaw = np.deg2rad(roll_deg), np.deg2rad(pitch_deg), np.deg2rad(yaw_deg)
    rotation_x = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
    rotation_y = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
    rotation_z = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return rotation_z @ rotation_y @ rotation_x
