"""Minimal stub for the carla package, covering only the APIs this repo uses.

The carla client is a binary module without stubs, so every attribute is unknown to static analysis without this
file.
"""

from enum import Enum
from typing import Any

class Vector3D:
    x: float
    y: float
    z: float
    def __truediv__(self, other: float) -> Vector3D: ...

class Location(Vector3D):
    def distance(self, other: Location) -> float: ...

class Rotation:
    pitch: float
    yaw: float
    roll: float

class Transform:
    location: Location
    rotation: Rotation
    def get_forward_vector(self) -> Vector3D: ...
    def get_right_vector(self) -> Vector3D: ...
    def get_up_vector(self) -> Vector3D: ...

class BoundingBox:
    location: Location
    extent: Vector3D

class TrafficLightState(Enum):
    Red = 0
    Yellow = 1
    Green = 2
    Off = 3
    Unknown = 4

class Actor:
    id: int
    type_id: str
    attributes: dict[str, str]
    bounding_box: BoundingBox
    def get_transform(self) -> Transform: ...
    def get_location(self) -> Location: ...
    def get_velocity(self) -> Vector3D: ...
    def get_acceleration(self) -> Vector3D: ...
    def get_angular_velocity(self) -> Vector3D: ...

class Vehicle(Actor):
    def get_physics_control(self) -> Any: ...
    def get_control(self) -> VehicleControl: ...

class World:
    def get_map(self) -> Any: ...
    def get_actors(self) -> Any: ...

class VehicleControl:
    throttle: float
    steer: float
    brake: float
    hand_brake: bool
    reverse: bool
    manual_gear_shift: bool
    gear: int
    def __init__(
        self,
        throttle: float = ...,
        steer: float = ...,
        brake: float = ...,
        hand_brake: bool = ...,
        reverse: bool = ...,
        manual_gear_shift: bool = ...,
        gear: int = ...,
    ) -> None: ...
