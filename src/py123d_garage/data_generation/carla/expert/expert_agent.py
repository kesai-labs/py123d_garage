# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Leaderboard agent that drives CARLA with the OpenGigaFlow policy and records the route as a 123D log."""

from __future__ import annotations

import logging
import pathlib
import time
import xml.etree.ElementTree as ET

import carla
import numpy as np
import torch
from leaderboard.autoagents import autonomous_agent
from safetensors import safe_open
from safetensors.torch import load_file
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.timer import GameTime

from py123d_garage.carla_help.sensor_rig import sensor_specs
from py123d_garage.common.config_help import load_config
from py123d_garage.common.logging_setup import setup_logging
from py123d_garage.config.schema.data_generation.carla_config import CarlaDataGenerationConfig
from py123d_garage.data_generation.carla.expert.constants import PARTNER_MAX_ABS_DZ
from py123d_garage.data_generation.carla.expert.driver import ExpertDriver
from py123d_garage.data_generation.carla.expert.geometry import to_sim_xy
from py123d_garage.data_generation.carla.expert.observation import WorldSnapshot
from py123d_garage.data_generation.carla.expert.pedestrians import ExpertWalkers
from py123d_garage.data_generation.carla.expert.policy import ExpertPolicy
from py123d_garage.data_generation.carla.expert.recorder import ExpertRecorder
from py123d_garage.data_generation.carla.expert.road_map import load_road_map
from py123d_garage.data_generation.carla.expert.telemetry import ExpertTelemetry
from py123d_garage.data_generation.carla.expert.traffic import ExpertFleet, RandomizedRewards, TrafficBehavior
from py123d_garage.data_generation.carla.expert.traffic_lights import LightPhases, light_geometry, stop_sign_geometry

LOG = logging.getLogger(__name__)
# Actor types the policy sees as partners.
SNAPSHOT_ACTORS = ("vehicle", "walker.pedestrian", "static.prop")


def get_entry_point():
    return "ExpertAgent"


def actor_state(actor) -> list[float]:
    tf, v, av, acc = (
        actor.get_transform(),
        actor.get_velocity(),
        actor.get_angular_velocity(),
        actor.get_acceleration(),
    )
    return [
        tf.location.x,
        tf.location.y,
        tf.location.z,
        tf.rotation.yaw,
        v.x,
        v.y,
        v.z,
        av.z,
        acc.x,
        acc.y,
    ]


def partner_row(actor) -> list[float]:
    box = actor.bounding_box
    return [
        *actor_state(actor),
        box.location.z,
        box.extent.x,
        box.extent.y,
        box.extent.z,
        1.0 if actor.type_id.startswith("walker") else 0.0,
        1.0 if actor.attributes.get("number_of_wheels") == "2" else 0.0,
        float(actor.id),
    ]


def _route_names(routes_file: str) -> tuple[str, str]:
    """The route's id and the type of its first scenario (the folder name where the file has none)."""
    route_id, scenario_name = "0", pathlib.Path(routes_file).parent.name
    try:
        root = ET.parse(routes_file).getroot()
    except (ET.ParseError, OSError):
        return route_id, scenario_name
    route, scenario = root.find(".//route"), root.find(".//scenario")
    if route is not None and route.get("id"):
        route_id = route.get("id")
    if scenario is not None and scenario.get("type"):
        scenario_name = scenario.get("type")
    return route_id, scenario_name


class ExpertAgent(autonomous_agent.AutonomousAgent):
    """Drives the leaderboard ego with the OpenGigaFlow policy and records the route as a py123d log."""

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        setup_logging()
        self.track = autonomous_agent.Track.MAP
        self.validate_sensors = False
        self.config = load_config(CarlaDataGenerationConfig, "collect_carla", args=[])
        weights = self.config.expert_weights_file
        LOG.info(f"Expert policy: {weights}")
        torch.set_num_threads(2)
        activation = (safe_open(weights, "pt").metadata() or {}).get("design.trunk_activation", "relu")
        self.policy = ExpertPolicy(load_file(weights), activation)
        self.route_id, self.scenario_name = _route_names(self.config.routes_file)
        self.fleet, self.recorder, self.step = None, None, -1

    def sensors(self):
        return sensor_specs(self.config, self.config.camera_interval_us)

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        super().set_global_plan(global_plan_gps, global_plan_world_coord)
        self.dense_plan = global_plan_world_coord

    def _init_route(self):
        self.vehicle = CarlaDataProvider.get_hero_actor()
        self.world = self.vehicle.get_world()
        carla_map = self.world.get_map()
        self.lights = list(self.world.get_actors().filter("traffic.traffic_light"))
        self.dt = self.world.get_settings().fixed_delta_seconds
        cfg = self.config
        self.telemetry = ExpertTelemetry(cfg.telemetry_interval_us / 1e6, cfg.telemetry_dir)
        started = time.perf_counter()
        road = load_road_map(carla_map, cfg.road_map_cache_dir)
        lights_geometry = light_geometry(self.lights, carla_map)
        LOG.info(
            "Route %s on %s: %d lanes (%.1f km), %d road edges, %d traffic lights; map built in %.1f s",
            self.route_id,
            carla_map.name,
            len(road.lanes),
            sum(lane.length for lane in road.lanes) / 1e3,
            len(road.edges),
            len(self.lights),
            time.perf_counter() - started,
        )
        ego = ExpertDriver(self.policy, road)
        ego.actor_id = self.vehicle.id
        box = self.vehicle.bounding_box
        ego.init_route(
            {
                "tick_dt": self.dt,
                "ego": {
                    "extent": [box.extent.x, box.extent.y, box.extent.z],
                    "box_z": box.location.z,
                    "blueprint": self.vehicle.type_id,
                    "state": actor_state(self.vehicle),
                },
                "sparse_plan": [[t.location.x, t.location.y, t.location.z] for t, _ in self._global_plan_world_coord],
                "dense_plan": [[t.location.x, t.location.y, t.location.z] for t, _ in self.dense_plan],
                "lights": lights_geometry,
                "stop_signs": stop_sign_geometry(self.world, carla_map),
            },
        )
        seed = int(self.route_id) if self.route_id.isdigit() else 0
        self.light_phases = LightPhases(self.lights, lights_geometry, seed) if cfg.expert_traffic_light_phases else None
        self.fleet = ExpertFleet(
            self.policy,
            road,
            self.world,
            ego,
            cfg.num_traffic_vehicles,
            cfg.traffic_radius_m,
            cfg.two_wheeler_fraction,
            [
                (
                    RandomizedRewards() if cfg.randomize_traffic_rewards else TrafficBehavior(),
                    1.0,
                ),
            ],
            self.telemetry,
            seed=seed,
        )
        self.walkers = (
            ExpertWalkers(
                road,
                self.world,
                cfg.num_pedestrians,
                cfg.traffic_radius_m,
                self.telemetry,
                seed,
            )
            if cfg.num_pedestrians > 0
            else None
        )
        LOG.info(
            "Traffic: %d agents and %d pedestrians within %.0f m, light phases %s",
            cfg.num_traffic_vehicles,
            cfg.num_pedestrians,
            cfg.traffic_radius_m,
            "by the expert" if self.light_phases is not None else "by CARLA",
        )
        town = carla_map.name.split("/")[-1].removesuffix("_Opt")
        route = f"route{self.route_id}" if self.route_id.isdigit() else self.route_id
        log_name = f"{town}_{route}"
        split = f"{cfg.split}/{self.scenario_name}"
        self.recorder = ExpertRecorder(cfg, self.vehicle, self.world, log_name, split)
        LOG.info(f"Recording log {log_name} in split {split}")

    def _snapshot(self) -> WorldSnapshot:
        """
        Every vehicle, walker and static prop within PARTNER_MAX_ABS_DZ of the ego's height. Scenarios place
        their props (cones, warning signs) while the route runs, so the props are read every tick.
        """
        ego_z = self.vehicle.get_location().z
        rows, static = [], []
        for actor in self.world.get_actors():
            if actor.type_id.startswith(SNAPSHOT_ACTORS) and abs(actor.get_location().z - ego_z) <= PARTNER_MAX_ABS_DZ:
                rows.append(partner_row(actor))
                if actor.type_id.startswith("static"):
                    static.append(actor.id)
        time_s = self.step * self.dt
        if self.light_phases is not None:
            self.light_phases.step(time_s)
            states = self.light_phases.states()
            timers = self.light_phases.timers(time_s)
        else:
            states = [[light.id, light.get_state().name] for light in self.lights]
            timers = [[light.id, light.get_elapsed_time(), light.get_yellow_time()] for light in self.lights]
        return WorldSnapshot(rows, states, timers, time_s, self.dt, frozenset(static))

    def __call__(self):
        """
        Plans before it waits for the tick's sensor data: the policy needs only the world state, so the server
        renders the sensors while the policy runs.
        """
        recorder = self.recorder
        control = self.run_step(None, GameTime.get_time())
        input_data = self.sensor_interface.get_data(GameTime.get_frame())
        if recorder is not None:
            with self.telemetry.timed("record"):
                recorder.record(input_data, self.step)
        control.manual_gear_shift = False
        return control

    def run_step(self, input_data, timestamp):
        self.step += 1
        if self.fleet is None:
            self._init_route()
            return carla.VehicleControl(steer=0.0, throttle=0.0, brake=1.0)
        telemetry = self.telemetry
        with telemetry.timed("snapshot"):
            snapshot = self._snapshot()
            ego_row = actor_state(self.vehicle)
        if self.walkers is not None:
            with telemetry.timed("pedestrians"):
                self.walkers.step(snapshot, to_sim_xy(ego_row[0], ego_row[1]))
        steer, throttle, brake = self.fleet.step(
            snapshot,
            ego_row,
            self.vehicle.get_control().gear,
        )
        drivers, behaviors = self.fleet.drivers()
        telemetry.tick(
            snapshot.time_s,
            drivers,
            behaviors,
            self.fleet.last_rows,
            self.fleet.ego_row,
            self.walkers.speeds() if self.walkers is not None else np.zeros(0),
            self.walkers.states if self.walkers is not None else None,
        )
        return carla.VehicleControl(steer=steer, throttle=throttle, brake=brake)

    def destroy(self, results=None):
        if self.fleet is not None:
            self.fleet.destroy()
            if self.walkers is not None:
                self.walkers.destroy()
            if self.light_phases is not None:
                self.light_phases.release()
            self.telemetry.close()
            self.fleet = None
        if self.recorder is not None:
            self.recorder.close(self.dense_plan)
            self.recorder = None
