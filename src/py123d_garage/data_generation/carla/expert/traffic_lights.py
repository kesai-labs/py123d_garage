# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Traffic-light phases and the stop lines of lights and stop signs."""

from __future__ import annotations

import logging
import math

import carla
import numpy as np

LOG = logging.getLogger(__name__)

# Training: green ~ U(3, 10) s, yellow ~ U(2, 3) s, one phase per pair of opposing approaches.
LIGHT_GREEN_S, LIGHT_YELLOW_S, LIGHT_ALL_RED_S = (5.0, 10.0), 3.0, 1.0

LIGHT_PHASE_AXIS_DEG = 45.0

TRIGGER_SPAN_FRACTION = 0.9

JUNCTION_ADVANCE_STEP_M = 0.5

MAX_JUNCTION_ADVANCE_STEPS = 400


def _light_stop_waypoints(light, carla_map):
    """One waypoint per lane of the light's trigger volume, advanced to the junction entry."""
    base, trigger = light.get_transform(), light.trigger_volume
    lanes = []
    for x in np.arange(
        -TRIGGER_SPAN_FRACTION * trigger.extent.x,
        TRIGGER_SPAN_FRACTION * trigger.extent.x,
        1.0,
    ):
        wp = carla_map.get_waypoint(
            base.transform(trigger.location + carla.Location(x=float(x))),
        )
        if wp is not None and (not lanes or (lanes[-1].road_id, lanes[-1].lane_id) != (wp.road_id, wp.lane_id)):
            lanes.append(wp)
    stops = []
    for wp in lanes:
        for _ in range(MAX_JUNCTION_ADVANCE_STEPS):
            ahead = wp.next(JUNCTION_ADVANCE_STEP_M)
            if wp.is_junction or not ahead or ahead[0].is_junction:
                break
            wp = ahead[0]
        stops.append(wp)
    return stops


class LightPhases:
    """
    Cycles the traffic lights as in the OpenGigaFlow training maps: the opposing approaches of a junction share a
    green, and a red lasts one short phase instead of one green per approach.
    """

    def __init__(self, lights: list, geometry: list[dict], seed: int):
        self.rng = np.random.default_rng(seed)
        yaw = {g["id"]: g["stop_waypoints"][0]["yaw_deg"] for g in geometry if g["stop_waypoints"]}
        self.lights = lights
        self.junctions = []
        self.state: dict[int, tuple[str, float]] = {}
        grouped = set()
        for light in lights:
            if light.id in grouped:
                continue
            group = list(light.get_group_traffic_lights())
            grouped.update(member.id for member in group)
            phases: list[tuple[float, list]] = []
            for member in group:
                member.freeze(True)
                axis = yaw.get(member.id, 0.0) % 180.0
                for phase_axis, members in phases:
                    if abs((axis - phase_axis + 90.0) % 180.0 - 90.0) <= LIGHT_PHASE_AXIS_DEG:
                        members.append(member)
                        break
                else:
                    phases.append((axis, [member]))
            junction = {
                "phases": [members for _, members in phases],
                "index": int(self.rng.integers(len(phases))),
                "state": "Green",
                "since": 0.0,
                "until": float(self.rng.uniform(0.0, LIGHT_GREEN_S[1])),
            }
            self.junctions.append(junction)
            self._apply(junction)
        LOG.info(
            "Light phases: %d junctions, %d lights, %s phases per junction",
            len(self.junctions),
            len(lights),
            sorted({len(j["phases"]) for j in self.junctions}),
        )

    def _apply(self, junction: dict):
        for index, members in enumerate(junction["phases"]):
            name = junction["state"] if index == junction["index"] else "Red"
            for member in members:
                member.set_state(getattr(carla.TrafficLightState, name))
                self.state[member.id] = (name, junction["since"])

    def step(self, time_s: float):
        """Advances every junction: green, yellow, all red, then the next phase's green."""
        for junction in self.junctions:
            if time_s < junction["until"]:
                continue
            if junction["state"] == "Green":
                junction["state"], duration = "Yellow", LIGHT_YELLOW_S
            elif junction["state"] == "Yellow":
                junction["state"], duration = "Red", LIGHT_ALL_RED_S
            else:
                junction["index"] = (junction["index"] + 1) % len(junction["phases"])
                junction["state"] = "Green"
                duration = float(self.rng.uniform(*LIGHT_GREEN_S))
            junction["since"], junction["until"] = time_s, time_s + duration
            self._apply(junction)

    def states(self) -> list:
        return [[i, name] for i, (name, _) in self.state.items()]

    def timers(self, time_s: float) -> list:
        """Per light: id, seconds in its state, the yellow duration."""
        return [[i, time_s - since, LIGHT_YELLOW_S] for i, (_, since) in self.state.items()]

    def release(self):
        for light in self.lights:
            if light.is_alive:
                light.freeze(False)


def light_geometry(lights, carla_map) -> list[dict]:
    return [
        {
            "id": light.id,
            "stop_waypoints": [
                {
                    "x": wp.transform.location.x,
                    "y": wp.transform.location.y,
                    "z": wp.transform.location.z,
                    "yaw_deg": wp.transform.rotation.yaw,
                    "lane_width": wp.lane_width,
                }
                for wp in _light_stop_waypoints(light, carla_map)
            ],
        }
        for light in lights
    ]


def stop_sign_geometry(world, carla_map) -> list[dict]:
    signs = []
    for actor in world.get_actors().filter("traffic.stop"):
        center = actor.get_transform().transform(actor.trigger_volume.location)
        wp = carla_map.get_waypoint(
            center,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if wp is None:
            continue
        forward = wp.transform.get_forward_vector()
        e = actor.trigger_volume.extent
        signs.append(
            {
                "center": [center.x, center.y, center.z],
                "extent": [e.x, e.y, e.z],
                "yaw_deg": actor.get_transform().rotation.yaw,
                "lane": [
                    wp.transform.location.x,
                    wp.transform.location.y,
                    wp.transform.location.z,
                    math.degrees(math.atan2(forward.y, forward.x)),
                ],
            },
        )
    return signs
