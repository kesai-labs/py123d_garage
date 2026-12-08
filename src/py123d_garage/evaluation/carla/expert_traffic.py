# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The data generation expert's traffic, pedestrians and traffic light phases around an evaluated ego."""

from __future__ import annotations

from typing import Any

from safetensors import safe_open
from safetensors.torch import load_file

from py123d_garage.data_generation.carla.expert.constants import PARTNER_MAX_ABS_DZ
from py123d_garage.data_generation.carla.expert.driver import ExpertDriver
from py123d_garage.data_generation.carla.expert.expert_agent import SNAPSHOT_ACTORS, actor_state, partner_row
from py123d_garage.data_generation.carla.expert.geometry import to_sim_xy
from py123d_garage.data_generation.carla.expert.observation import WorldSnapshot
from py123d_garage.data_generation.carla.expert.pedestrians import ExpertWalkers
from py123d_garage.data_generation.carla.expert.policy import ExpertPolicy
from py123d_garage.data_generation.carla.expert.road_map import load_road_map
from py123d_garage.data_generation.carla.expert.telemetry import ExpertTelemetry
from py123d_garage.data_generation.carla.expert.traffic import ExpertFleet, TrafficBehavior
from py123d_garage.data_generation.carla.expert.traffic_lights import LightPhases, light_geometry, stop_sign_geometry

TELEMETRY_PERIOD_S = 10.0
TWO_WHEELER_FRACTION = 0.2


class ExpertTraffic:
    """
    Keeps the expert's traffic vehicles and pedestrians around the ego and cycles the traffic lights as the expert
    does. The expert plans the ego too, as one agent of its batch, but its pedals are dropped: the evaluated policy
    drives the ego.
    """

    def __init__(
        self,
        vehicle: Any,
        sparse_plan: list[tuple[Any, Any]],
        dense_plan: list[tuple[Any, Any]],
        weights_file: str,
        num_vehicles: int,
        num_pedestrians: int,
        radius_m: float,
        road_map_cache_dir: str,
    ) -> None:
        """
        Spawns nothing yet: the traffic fills in around the ego from the first step on.

        Args:
            vehicle: the ego actor.
            sparse_plan: the leaderboard's route as (transform, road option) pairs.
            dense_plan: the leaderboard's dense route as (transform, road option) pairs.
            weights_file: the expert's safetensors weights.
            num_vehicles: traffic vehicles kept within radius_m of the ego.
            num_pedestrians: pedestrians kept within radius_m of the ego.
            radius_m: radius around the ego the traffic is kept in.
            road_map_cache_dir: directory of built road maps; empty builds the map every time.
        """
        self._vehicle = vehicle
        self._world = vehicle.get_world()
        carla_map = self._world.get_map()
        self._lights = list(self._world.get_actors().filter("traffic.traffic_light"))
        self._dt = self._world.get_settings().fixed_delta_seconds
        activation = (safe_open(weights_file, "pt").metadata() or {}).get("design.trunk_activation", "relu")
        policy = ExpertPolicy(load_file(weights_file), activation)
        self._telemetry = ExpertTelemetry(TELEMETRY_PERIOD_S, "")
        road = load_road_map(carla_map, road_map_cache_dir)
        lights_geometry = light_geometry(self._lights, carla_map)
        ego = ExpertDriver(policy, road)
        ego.actor_id = vehicle.id
        box = vehicle.bounding_box
        ego.init_route(
            {
                "tick_dt": self._dt,
                "ego": {
                    "extent": [box.extent.x, box.extent.y, box.extent.z],
                    "box_z": box.location.z,
                    "blueprint": vehicle.type_id,
                    "state": actor_state(vehicle),
                },
                "sparse_plan": [[t.location.x, t.location.y, t.location.z] for t, _ in sparse_plan],
                "dense_plan": [[t.location.x, t.location.y, t.location.z] for t, _ in dense_plan],
                "lights": lights_geometry,
                "stop_signs": stop_sign_geometry(self._world, carla_map),
            },
        )
        self._light_phases = LightPhases(self._lights, lights_geometry, 0)
        self._fleet = ExpertFleet(
            policy,
            road,
            self._world,
            ego,
            num_vehicles,
            radius_m,
            TWO_WHEELER_FRACTION,
            [(TrafficBehavior(), 1.0)],
            self._telemetry,
            seed=0,
        )
        self._walkers = (
            ExpertWalkers(road, self._world, num_pedestrians, radius_m, self._telemetry, 0)
            if num_pedestrians > 0
            else None
        )
        self._step = -1

    def _snapshot(self) -> WorldSnapshot:
        ego_z = self._vehicle.get_location().z
        rows, static = [], []
        for actor in self._world.get_actors():
            if actor.type_id.startswith(SNAPSHOT_ACTORS) and abs(actor.get_location().z - ego_z) <= PARTNER_MAX_ABS_DZ:
                rows.append(partner_row(actor))
                if actor.type_id.startswith("static"):
                    static.append(actor.id)
        time_s = self._step * self._dt
        self._light_phases.step(time_s)
        return WorldSnapshot(
            rows,
            self._light_phases.states(),
            self._light_phases.timers(time_s),
            time_s,
            self._dt,
            frozenset(static),
        )

    def step(self) -> None:
        """Moves the traffic, the pedestrians and the traffic lights by one tick."""
        self._step += 1
        snapshot = self._snapshot()
        ego_row = actor_state(self._vehicle)
        if self._walkers is not None:
            self._walkers.step(snapshot, to_sim_xy(ego_row[0], ego_row[1]))
        self._fleet.step(snapshot, ego_row, self._vehicle.get_control().gear)

    def destroy(self) -> None:
        """Removes the traffic and the pedestrians and hands the traffic lights back to CARLA."""
        self._fleet.destroy()
        if self._walkers is not None:
            self._walkers.destroy()
        self._light_phases.release()
        self._telemetry.close()
