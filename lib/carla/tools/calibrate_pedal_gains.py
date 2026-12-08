# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Measures the open-loop pedal gains of CARLA 1.0 vehicles on the Town06 highway and prints them as entries of
PEDAL_GAINS in carla_help/vehicle_gains.py. Run from py123d_garage with a CARLA 1.0 server on port 2000:
PYTHONPATH=lib/carla/simulators/1.0/python_client python lib/carla/tools/calibrate_pedal_gains.py
"""

from __future__ import annotations

import math
import sys

import carla
import numpy as np

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
TICK_S = 0.05
# Every four-wheeled vehicle but the truck, the fire truck and the bus.
BLUEPRINTS = [
    "vehicle.ambulance.ford",
    "vehicle.dodge.charger",
    "vehicle.dodgecop.charger",
    "vehicle.kia.niro",
    "vehicle.lincoln.mkz",
    "vehicle.mini.cooper",
    "vehicle.nissan.patrol",
    "vehicle.sprinter.mercedes",
    "vehicle.taxi.ford",
    "vehicle.tesla.model3",
    "vehicle.ue4.audi.tt",
    "vehicle.ue4.chevrolet.impala",
    "vehicle.ue4.ford.crown",
    "vehicle.ue4.ford.mustang",
    "vehicle.ue4.mercedes.ccc",
]
THROTTLES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0]
# The throttle response bends upwards; the line is fitted over the accelerations the expert asks for.
FIT_ACCELERATION_MPS2 = (-0.3, 3.0)
# Brakes and speeds of town driving: harder brakes reach the grip limit, and drag grows with speed.
BRAKES = [0.1, 0.2, 0.3, 0.4]
BRAKE_SPEEDS_MPS = (14.0, 3.0)
COAST_SPEED_MPS = 10.0
STEERS = [0.05, 0.1, 0.2]
STEER_SPEEDS_MPS = [3.0, 8.0, 14.0, 20.0]
MAX_SPEED_MPS = 30.0
# Samples this long after a gear change are dropped: the clutch is open.
SHIFT_SETTLE_S = 0.6
SPEED_BIN_MPS = 3.0
DEBUG = False


def straight_start(carla_map: carla.Map) -> tuple[carla.Transform, float]:
    """The start of the longest straight and flat lane piece, and its length."""
    best_start, best_length = None, 0.0
    for start in carla_map.generate_waypoints(50.0):
        if start.is_junction:
            continue
        waypoint, length = start, 0.0
        yaw, z = start.transform.rotation.yaw, start.transform.location.z
        while length < 2000.0:
            following = waypoint.next(10.0)
            if not following:
                break
            waypoint = following[0]
            yaw_change = (waypoint.transform.rotation.yaw - yaw + 180.0) % 360.0 - 180.0
            if abs(yaw_change) > 0.5 or abs(waypoint.transform.location.z - z) > 0.3:
                break
            length += 10.0
        if length > best_length:
            best_start, best_length = start.transform, length
    best_start.location.z += 0.3
    return best_start, best_length


class Run:
    """One vehicle on the straight, reset to its start before every measurement."""

    def __init__(self, world: carla.World, blueprint: str, start: carla.Transform, length: float) -> None:
        self.world, self.start, self.length = world, start, length
        self.vehicle = world.spawn_actor(world.get_blueprint_library().find(blueprint), start)
        self.forward = start.get_forward_vector()
        self.reset()

    def reset(self) -> None:
        self.vehicle.set_transform(self.start)
        self.vehicle.set_target_velocity(carla.Vector3D())
        self.vehicle.set_target_angular_velocity(carla.Vector3D())
        for _ in range(40):
            self.tick(0.0, 1.0, 0.0)

    def tick(self, throttle: float, brake: float, steer: float) -> tuple[float, int, float, float]:
        """Applies the control for one tick; returns the forward speed, the gear, the yaw rate and the distance."""
        self.vehicle.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer))
        self.world.tick()
        velocity, location = self.vehicle.get_velocity(), self.vehicle.get_location()
        transform_forward = self.vehicle.get_transform().get_forward_vector()
        speed = velocity.x * transform_forward.x + velocity.y * transform_forward.y
        distance = (location.x - self.start.location.x) * self.forward.x + (
            location.y - self.start.location.y
        ) * self.forward.y
        yaw_rate = math.radians(self.vehicle.get_angular_velocity().z)
        return speed, self.vehicle.get_control().gear, yaw_rate, distance

    def reach(self, speed_mps: float) -> bool:
        """Accelerates at full throttle to a speed; False where the straight ends first."""
        while True:
            speed, _, _, distance = self.tick(1.0, 0.0, 0.0)
            if speed >= speed_mps:
                return True
            if distance > 0.5 * self.length:
                return False


def measure(run: Run) -> tuple[list, float, float, float, float]:
    """The gains of one vehicle, in the order of a PEDAL_GAINS entry without its last two values."""
    # throttle: (speed, gear, throttle, acceleration) samples of full runs at every throttle level
    samples = []
    for throttle in THROTTLES:
        run.reset()
        speeds, gears = [], []
        while True:
            speed, gear, _, distance = run.tick(throttle, 0.0, 0.0)
            speeds.append(speed)
            gears.append(gear)
            if speed > MAX_SPEED_MPS or distance > 0.75 * run.length or len(speeds) > 1500:
                break
        speeds, gears = np.array(speeds), np.array(gears)
        # central difference over 0.3 s
        acceleration = (speeds[6:] - speeds[:-6]) / (6 * TICK_S)
        speeds, gears = speeds[3:-3], gears[3:-3]
        settle = round(SHIFT_SETTLE_S / TICK_S)
        changed = np.flatnonzero(np.diff(gears) != 0) + 1
        keep = np.ones(len(speeds), bool)
        keep[:settle] = False
        for index in changed:
            keep[max(index - 3, 0) : index + settle] = False
        samples += [
            (s, g, throttle, a) for s, g, a, k in zip(speeds, gears, acceleration, keep, strict=True) if k and g > 0
        ]
    samples = np.array(samples)
    if DEBUG:
        for gear in range(1, int(samples[:, 1].max()) + 1):
            for bin_low in np.arange(0.0, MAX_SPEED_MPS, SPEED_BIN_MPS):
                row = samples[(samples[:, 1] == gear) & (samples[:, 0] >= bin_low) & (samples[:, 0] < bin_low + SPEED_BIN_MPS)]
                if len(row):
                    means = {t: round(float(row[row[:, 2] == t, 3].mean()), 2) for t in THROTTLES if (row[:, 2] == t).any()}
                    print(f"# gear {gear} speed {bin_low:.0f}-{bin_low + SPEED_BIN_MPS:.0f}: {means}", file=sys.stderr)
    gear_tables = []
    for gear in range(1, int(samples[:, 1].max()) + 1):
        in_gear = samples[samples[:, 1] == gear]
        knots = []
        if len(in_gear):
            low, high = np.percentile(in_gear[:, 0], [2, 98])
            for bin_low in np.arange(low, max(high, low + 1e-3), SPEED_BIN_MPS):
                in_bin = in_gear[(in_gear[:, 0] >= bin_low) & (in_gear[:, 0] < bin_low + SPEED_BIN_MPS)]
                levels = [
                    (throttle, float(np.median(in_bin[in_bin[:, 2] == throttle, 3])))
                    for throttle in np.unique(in_bin[:, 2])
                ]
                levels = np.array([level for level in levels if FIT_ACCELERATION_MPS2[0] < level[1] < FIT_ACCELERATION_MPS2[1]])
                if len(levels) < 2:
                    continue
                # acceleration = per_throttle * (throttle - holding)
                per_throttle, offset = np.polyfit(levels[:, 0], levels[:, 1], 1)
                if per_throttle > 0.5:
                    knots.append((float(in_bin[:, 0].mean()), float(-offset / per_throttle), float(per_throttle)))
        gear_tables.append(knots)
    # a gear the runs never held long enough takes the table of the gear below
    for gear_index, knots in enumerate(gear_tables):
        if not knots:
            gear_tables[gear_index] = gear_tables[gear_index - 1]
    gears = [
        (
            tuple(round(k[0], 1) for k in knots),
            tuple(round(float(np.clip(k[1], 0.0, 0.95)), 3) for k in knots),
            tuple(round(k[2], 2) for k in knots),
        )
        for knots in gear_tables
    ]

    # engine braking: the deceleration with both pedals released, at town speed
    run.reset()
    run.reach(COAST_SPEED_MPS)
    coasting = np.array([run.tick(0.0, 0.0, 0.0)[0] for _ in range(50)])[10:]
    engine_braking = -float(np.polyfit(np.arange(len(coasting)) * TICK_S, coasting, 1)[0])

    # brake: deceleration = brake / brake_per_mps2 + engine braking
    brake_points = []
    for brake in BRAKES:
        run.reset()
        run.reach(BRAKE_SPEEDS_MPS[0])
        braking = []
        while True:
            speed = run.tick(0.0, brake, 0.0)[0]
            braking.append(speed)
            if speed < BRAKE_SPEEDS_MPS[1] or len(braking) > 400:
                break
        braking = np.array(braking)[8:]
        brake_points.append((brake, -float(np.polyfit(np.arange(len(braking)) * TICK_S, braking, 1)[0])))
    brake_points = np.array(brake_points)
    brake_per_mps2 = float(
        np.sum(brake_points[:, 0] * (brake_points[:, 1] - engine_braking))
        / np.sum((brake_points[:, 1] - engine_braking) ** 2),
    )
    if DEBUG:
        print(f"# coasting {engine_braking:.2f}, brake -> deceleration {np.round(brake_points, 2).tolist()}", file=sys.stderr)

    # steer: curvature = steer * (at rest + per speed * speed)
    steer_points = []
    for target_speed in STEER_SPEEDS_MPS:
        for steer in STEERS:
            run.reset()
            if not run.reach(target_speed):
                continue
            readings = [run.tick(0.0, 0.0, steer) for _ in range(24)][10:]
            speed = float(np.mean([r[0] for r in readings]))
            yaw_rate = float(np.mean([r[2] for r in readings]))
            steer_points.append((speed, yaw_rate / speed / steer))
    steer_points = np.array(steer_points)
    per_speed, at_rest = np.polyfit(steer_points[:, 0], steer_points[:, 1], 1)
    return gears, engine_braking, brake_per_mps2, float(at_rest), float(per_speed)


client = carla.Client("localhost", PORT)
client.set_timeout(120.0)
world = client.load_world("Town06_Opt")
settings = world.get_settings()
settings.synchronous_mode, settings.fixed_delta_seconds, settings.no_rendering_mode = True, TICK_S, True
world.apply_settings(settings)
start, length = straight_start(world.get_map())
print(f"# straight of {length:.0f} m at {start.location}", file=sys.stderr)
for blueprint in sys.argv[2:] or BLUEPRINTS:
    run = Run(world, blueprint, start, length)
    physics = run.vehicle.get_physics_control()
    transform = run.vehicle.get_transform()
    forward = transform.get_forward_vector()
    wheels_along = sorted(
        (wheel.location.x - transform.location.x) * forward.x + (wheel.location.y - transform.location.y) * forward.y
        for wheel in physics.wheels
    )
    rear_axle_to_center = run.vehicle.bounding_box.location.x - 0.5 * (wheels_along[0] + wheels_along[1])
    gears, engine_braking, brake_per_mps2, at_rest, per_speed = measure(run)
    run.vehicle.destroy()
    print(f'    "{blueprint}": (')
    print("        [")
    for gear in gears:
        print(f"            {gear},")
    print("        ],")
    for value in (physics.gear_change_time, engine_braking, brake_per_mps2, at_rest, per_speed, rear_axle_to_center):
        print(f"        {round(float(value), 4)},")
    print("    ),", flush=True)
settings.synchronous_mode, settings.fixed_delta_seconds, settings.no_rendering_mode = False, None, False
world.apply_settings(settings)
