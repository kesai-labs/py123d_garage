# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Drives a lane path with stops and curves in Town01 with the evaluation's MPC, once per CARLA 1.0 vehicle that has
pedal gains, and prints how well each vehicle tracks. Run from py123d_garage with a CARLA 1.0 server on port 2000:
PYTHONPATH=lib/carla/simulators/1.0/python_client python lib/carla/tools/check_mpc_tracking.py
"""

from __future__ import annotations

import math
import sys

import carla
import numpy as np

from py123d_garage.carla_help.vehicle_gains import PEDAL_GAINS
from py123d_garage.evaluation.carla.mpc import TrajectoryMpc

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
TICK_S = 0.05
PATH_LENGTH_M = 600.0
CRUISE_SPEED_MPS = 9.0
# Speed in a curve keeps the lateral acceleration at this value.
CURVE_LATERAL_ACCELERATION_MPS2 = 2.0
# The reference stops for two seconds at these distances along the path.
STOPS_M = (150.0, 380.0)
STOP_S = 2.0
REFERENCE_ACCELERATION_MPS2, REFERENCE_BRAKING_MPS2 = 1.5, 2.0
TRAJECTORY_OFFSETS_US = [500_000 * (index + 1) for index in range(8)]


def lane_path(carla_map: carla.Map, start: carla.Waypoint) -> np.ndarray:
    """Points every 0.5 m along the lanes from a waypoint, turning at junctions by a fixed random draw."""
    rng = np.random.default_rng(0)
    waypoint, points = start, []
    while 0.5 * len(points) < PATH_LENGTH_M:
        points.append((waypoint.transform.location.x, waypoint.transform.location.y))
        following = waypoint.next(0.5)
        if not following:
            break
        waypoint = following[int(rng.integers(len(following)))]
    return np.array(points)


def speed_profile(path: np.ndarray, arc_m: np.ndarray) -> np.ndarray:
    """The reference speed at every path point: cruise, slower in curves, zero at the stops, with gentle ramps."""
    headings = np.unwrap(np.arctan2(np.gradient(path[:, 1]), np.gradient(path[:, 0])))
    curvature = np.abs(np.gradient(headings, 0.5))
    curvature = np.convolve(curvature, np.ones(21) / 21, mode="same")
    speeds = np.minimum(CRUISE_SPEED_MPS, np.sqrt(CURVE_LATERAL_ACCELERATION_MPS2 / np.maximum(curvature, 1e-4)))
    for stop_m in STOPS_M:
        speeds[int(np.searchsorted(arc_m, stop_m))] = 0.0
    speeds[-1] = 0.0
    for index in range(len(speeds) - 2, -1, -1):
        speeds[index] = min(speeds[index], math.sqrt(speeds[index + 1] ** 2 + 2 * REFERENCE_BRAKING_MPS2 * 0.5))
    for index in range(1, len(speeds)):
        speeds[index] = min(speeds[index], math.sqrt(speeds[index - 1] ** 2 + 2 * REFERENCE_ACCELERATION_MPS2 * 0.5))
    return speeds


client = carla.Client("localhost", PORT)
client.set_timeout(120.0)
world = client.load_world("Town01_Opt")
settings = world.get_settings()
settings.synchronous_mode, settings.fixed_delta_seconds, settings.no_rendering_mode = True, TICK_S, True
world.apply_settings(settings)
carla_map = world.get_map()
start_waypoint = carla_map.get_waypoint(carla_map.get_spawn_points()[0].location)
path = lane_path(carla_map, start_waypoint)
# lane pieces in junctions are not exactly 0.5 m apart
arc_m = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
profile = speed_profile(path, arc_m)
print(f"path of {arc_m[-1]:.0f} m, stops at {STOPS_M}")
print("vehicle                       finished  cross-track mean/max m  speed error rms m/s  stop overshoot m  steer change rms  time s")
for blueprint in sys.argv[2:] or [name for name in PEDAL_GAINS if "_20" not in name and "2017" not in name]:
    start = start_waypoint.transform
    start.location.z += 0.3
    vehicle = world.spawn_actor(world.get_blueprint_library().find(blueprint), start)
    for _ in range(30):
        vehicle.apply_control(carla.VehicleControl(brake=1.0))
        world.tick()
    rear_axle_x = -PEDAL_GAINS[blueprint][6] + vehicle.bounding_box.location.x
    mpc = TrajectoryMpc(blueprint, TRAJECTORY_OFFSETS_US, TICK_S)
    progress, stopped_s, stops_done = 0, 0.0, 0
    cross_track, speed_errors, steers, stop_overshoots = [], [], [], []
    for tick in range(int(240.0 / TICK_S)):
        transform, velocity = vehicle.get_transform(), vehicle.get_velocity()
        yaw = math.radians(transform.rotation.yaw)
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        rear_axle = np.array([transform.location.x, transform.location.y]) + rear_axle_x * forward
        speed = float(velocity.x * forward[0] + velocity.y * forward[1])
        window = path[progress : progress + 60]
        distances = np.linalg.norm(window - rear_axle, axis=1)
        progress += int(np.argmin(distances))
        # the vehicle starts beside the path's first point
        if tick * TICK_S > 2.0:
            # distance to the path's piece at the nearest point, not to the point itself
            piece = path[min(progress + 1, len(path) - 1)] - path[max(progress - 1, 0)]
            normal = np.array([-piece[1], piece[0]]) / np.linalg.norm(piece)
            cross_track.append(abs(float((rear_axle - path[progress]) @ normal)))
            speed_errors.append(speed - profile[progress])
        if progress >= len(path) - 6:
            break
        # The trajectory a policy would predict: along the path from the ego's place on it, at the reference speeds.
        # At a stop the reference waits before it goes on.
        waiting = stops_done < len(STOPS_M) and arc_m[progress] > STOPS_M[stops_done] - 1.5 and speed < 0.3
        stopped_s = stopped_s + TICK_S if waiting else 0.0
        if stopped_s >= STOP_S:
            stop_overshoots.append(arc_m[progress] - STOPS_M[stops_done])
            stops_done, stopped_s = stops_done + 1, 0.0
        position_m, reference_speed, trajectory = arc_m[progress], max(speed, 0.0), []
        clock_s = 0.0
        for offset_us in TRAJECTORY_OFFSETS_US:
            while clock_s < offset_us / 1e6:
                index = min(int(np.searchsorted(arc_m, position_m)), len(path) - 1)
                target = profile[index]
                if stops_done < len(STOPS_M) and position_m >= STOPS_M[stops_done] - 0.25:
                    target = 0.0
                elif target < 0.3:
                    # past a stop that is done: pull away
                    target = REFERENCE_ACCELERATION_MPS2 * TICK_S + reference_speed
                # a vehicle that is late brakes harder than the profile to make the stop
                change = np.clip(target - reference_speed, -2 * REFERENCE_BRAKING_MPS2 * TICK_S, REFERENCE_ACCELERATION_MPS2 * TICK_S)
                reference_speed = max(reference_speed + change, 0.0)
                position_m = min(position_m + reference_speed * TICK_S, arc_m[-1])
                clock_s += TICK_S
            point = np.array([np.interp(position_m, arc_m, path[:, 0]), np.interp(position_m, arc_m, path[:, 1])])
            offset = point - rear_axle
            # CARLA's y points right; the MPC's frame has y to the left.
            trajectory.append((offset @ forward, -(offset @ np.array([-forward[1], forward[0]]))))
        steer, throttle, brake = mpc.step(np.array(trajectory), speed, vehicle.get_control().gear)
        steers.append(steer)
        vehicle.apply_control(carla.VehicleControl(steer=steer, throttle=throttle, brake=brake))
        world.tick()
    finished = progress >= len(path) - 6
    print(
        f"{blueprint.removeprefix('vehicle.'):<28}  {'yes' if finished else 'NO ':<8}  "
        f"{np.mean(cross_track):.3f} / {np.max(cross_track):.3f}          {np.sqrt(np.mean(np.square(speed_errors))):.2f}"
        f"                 {max(stop_overshoots, default=float('nan')):+.1f}              {np.sqrt(np.mean(np.square(np.diff(steers)))):.4f}            {tick * TICK_S:.0f}",
        flush=True,
    )
    vehicle.destroy()
settings.synchronous_mode, settings.fixed_delta_seconds, settings.no_rendering_mode = False, None, False
world.apply_settings(settings)
