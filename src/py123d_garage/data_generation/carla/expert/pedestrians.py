# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Scripted pedestrians kept around the ego."""

from __future__ import annotations

import math

import carla
import numpy as np
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from py123d_garage.data_generation.carla.expert.geometry import segment_distance
from py123d_garage.data_generation.carla.expert.observation import WorldSnapshot
from py123d_garage.data_generation.carla.expert.road_map import RoadMap
from py123d_garage.data_generation.carla.expert.telemetry import ExpertTelemetry
from py123d_garage.data_generation.carla.expert.traffic import DESPAWN_MARGIN_M

# Scripted pedestrians: the legs of the OpenGigaFlow simulator (kerb walk, stand, slow and fast crossing), chained so a
# pedestrian stays in the world instead of popping in next to a car.
WALKER_MODES = ("kerb_walk", "stand", "slow_cross", "fast_cross")

WALKER_MODE_PROBS = (0.9, 0.05, 0.04, 0.01)

# A lane's sidewalks are searched this far to each side; a pedestrian keeps this far from a sidewalk's borders.
SIDEWALK_SEARCH_M, SIDEWALK_STEP_M, SIDEWALK_MARGIN_M = 18.0, 0.5, 0.4

KERB_WALK_M, KERB_WALK_SPEED_MPS, KERB_WALK_BEND_M = (8.0, 25.0), (0.7, 1.7), 0.5

SLOW_CROSS_SPEED_MPS, SLOW_CROSS_WAIT_S, SLOW_CROSS_SKEW_RAD = (
    (0.8, 2.0),
    (0.0, 5.0),
    0.6,
)

FAST_CROSS_SPEED_MPS, FAST_CROSS_WAIT_S = (2.8, 4.8), (0.0, 0.6)

BACK_TO_SIDEWALK_SPEED_MPS = (1.2, 1.8)

WALKER_RAMP_S, WALKER_LINGER_S, WALKER_STAND_S = (0.3, 0.7), (0.0, 1.0), (3.0, 10.0)

# A crossing starts with no vehicle this close to its path (training: a crosser appears 12 m ahead of a car).
CROSS_CLEAR_M = 12.0

WALKER_SPAWN_MIN_M, WALKER_CLEARANCE_M, WALKER_SPAWNS_PER_TICK = 30.0, 2.0, 4

# A leg is walked only when rays at knee and chest height, across the walker's width, reach its end without hitting a
# static object of the level (benches, planters, lamps, tree trunks, bins). Boxes would not do: a tree's box holds its
# canopy and a lamp's box its arm over the road.
WALKER_RADIUS_M, WALKER_RAY_HEIGHTS_M = 0.35, (0.5, 1.2)

WALKER_PASSABLE_LABELS = frozenset(
    {
        carla.CityObjectLabel.NONE,
        carla.CityObjectLabel.Roads,
        carla.CityObjectLabel.Sidewalks,
        carla.CityObjectLabel.RoadLines,
        carla.CityObjectLabel.Ground,
        carla.CityObjectLabel.Terrain,
        carla.CityObjectLabel.Water,
        carla.CityObjectLabel.Pedestrians,
        carla.CityObjectLabel.Rider,
    },
)


class ExpertWalkers:
    """
    Pedestrians kept around the ego. Each one chains scripted legs on the sidewalks of one lane: it walks along the
    sidewalk, stands and now and then crosses the road, steered with CARLA walker controls.
    """

    def __init__(
        self,
        road: RoadMap,
        world,
        count: int,
        radius_m: float,
        telemetry: ExpertTelemetry,
        seed: int,
    ):
        self.road, self.world, self.count, self.radius_m = road, world, count, radius_m
        self.telemetry = telemetry
        self.rng = np.random.default_rng(seed + 1)
        self.blueprints = list(
            world.get_blueprint_library().filter("walker.pedestrian.*"),
        )
        self.carla_map = world.get_map()
        self.sidewalks: dict[tuple[int, int], dict] = {}
        self.arc = [
            np.concatenate(
                [[0.0], np.cumsum(np.hypot(np.diff(lane.x), np.diff(lane.y)))],
            )
            for lane in road.lanes
        ]
        self.lanes = np.array(
            [i for i, lane in enumerate(road.lanes) if not lane.is_junction and self.arc[i][-1] > KERB_WALK_M[0]],
        )
        self.lane_mid = np.array(
            [
                [
                    np.mean(road.lanes[i].x),
                    np.mean(road.lanes[i].y),
                    0.5 * self.arc[i][-1],
                ]
                for i in self.lanes
            ],
        ).reshape(-1, 3)
        self.walkers: dict[int, dict] = {}

    # -- geometry ----------------------------------------------------------------------------------------------------

    def _site(self, lane_idx: int, s: float) -> dict | None:
        """
        The lane point at arc length s with the sidewalk on its right (side 1.0) and its left (side -1.0): the
        distance to the sidewalk's centre, its usable half width and its height, None without a sidewalk.
        """
        arc, lane = self.arc[lane_idx], self.road.lanes[lane_idx]
        if not 0.0 <= s <= arc[-1]:
            return None
        k = int(np.clip(np.searchsorted(arc, s, side="right") - 1, 0, len(arc) - 2))
        f = (s - arc[k]) / max(arc[k + 1] - arc[k], 1e-6)
        x = lane.x[k] + f * (lane.x[k + 1] - lane.x[k])
        y = lane.y[k] + f * (lane.y[k + 1] - lane.y[k])
        z = lane.z[k] + f * (lane.z[k + 1] - lane.z[k])
        heading = math.atan2(lane.y[k + 1] - lane.y[k], lane.x[k + 1] - lane.x[k])
        rx, ry = math.sin(heading), -math.cos(heading)
        key = (lane_idx, round(s))
        if key not in self.sidewalks:
            self.sidewalks[key] = {side: self._sidewalk(x, y, z, side * rx, side * ry) for side in (1.0, -1.0)}
        return {"x": x, "y": y, "z": z, "rx": rx, "ry": ry, "walk": self.sidewalks[key]}

    def _sidewalk(
        self,
        x: float,
        y: float,
        z: float,
        dx: float,
        dy: float,
    ) -> tuple | None:
        """
        The first sidewalk along the direction (dx, dy) from a lane point: distance to its centre, usable half
        width, height.
        """
        for reach in np.arange(1.5, SIDEWALK_SEARCH_M, SIDEWALK_STEP_M):
            waypoint = self.carla_map.get_waypoint(
                carla.Location(
                    x=float(x + dx * reach),
                    y=float(-(y + dy * reach)),
                    z=float(z),
                ),
                project_to_road=False,
                lane_type=carla.LaneType.Sidewalk,
            )
            if waypoint is None:
                continue
            centre = waypoint.transform.location
            distance = (centre.x - x) * dx + (-centre.y - y) * dy
            half = max(0.5 * waypoint.lane_width - SIDEWALK_MARGIN_M, 0.0)
            return float(distance), float(half), float(centre.z)
        return None

    @staticmethod
    def _walk_point(
        site: dict,
        side: float,
        across: float,
    ) -> tuple[float, float] | None:
        """The point on a site's sidewalk, `across` (-1 to 1) of its usable half width from its centre."""
        sidewalk = site["walk"][side]
        if sidewalk is None:
            return None
        reach = sidewalk[0] + across * sidewalk[1]
        return site["x"] + side * site["rx"] * reach, site["y"] + side * site["ry"] * reach

    def _path_clear(self, walker: dict, target: tuple[float, float], target_z: float) -> bool:
        """Whether the walker can walk straight from where it stands to the target without hitting a static object."""
        dx, dy = target[0] - walker["x"], target[1] - walker["y"]
        path = max(math.hypot(dx, dy), 1e-6)
        ux, uy = dx / path, dy / path
        end_x, end_y = target[0] + ux * WALKER_RADIUS_M, target[1] + uy * WALKER_RADIUS_M
        rays = [(0.0, height) for height in WALKER_RAY_HEIGHTS_M]
        rays += [(offset, WALKER_RAY_HEIGHTS_M[0]) for offset in (-WALKER_RADIUS_M, WALKER_RADIUS_M)]
        for offset, height in rays:
            hits = self.world.cast_ray(
                carla.Location(
                    x=float(walker["x"] - uy * offset),
                    y=float(-(walker["y"] + ux * offset)),
                    z=float(walker["z"] + height),
                ),
                carla.Location(
                    x=float(end_x - uy * offset),
                    y=float(-(end_y + ux * offset)),
                    z=float(target_z + height),
                ),
            )
            if any(hit.label not in WALKER_PASSABLE_LABELS for hit in hits):
                self.telemetry.count("walker_leg_blocked")
                return False
        return True

    def _spot_free(self, x: float, y: float, z: float) -> bool:
        """Whether no static object stands on the sidewalk at a point."""
        hits = self.world.cast_ray(
            carla.Location(x=x, y=-y, z=z + 2.0 * WALKER_RAY_HEIGHTS_M[1]),
            carla.Location(x=x, y=-y, z=z),
        )
        return all(hit.label in WALKER_PASSABLE_LABELS for hit in hits)

    # -- legs --------------------------------------------------------------------------------------------------------

    def _stand(self, walker: dict, seconds: float):
        walker["leg"] = {
            "mode": "stand",
            "path": 0.0,
            "speed": 0.0,
            "wait": seconds,
            "ramp": 1.0,
        }
        walker["t"] = 0.0

    def _move(self, walker: dict, mode: str, target: tuple, speed: float, wait: float):
        dx, dy = target[0] - walker["x"], target[1] - walker["y"]
        path = math.hypot(dx, dy)
        walker["leg"] = {
            "mode": mode,
            "start": (walker["x"], walker["y"]),
            "dir": (dx / max(path, 1e-6), dy / max(path, 1e-6)),
            "path": path,
            "speed": speed,
            "wait": wait,
            "ramp": float(self.rng.uniform(*WALKER_RAMP_S)),
        }
        walker["facing"] = walker["leg"]["dir"]
        walker["t"] = 0.0

    def _plan(self, walker: dict, vehicles: np.ndarray):
        """The walker's next leg from where it stands."""
        if self._back_to_sidewalk(walker):
            return
        rng = self.rng
        mode = str(rng.choice(WALKER_MODES, p=WALKER_MODE_PROBS))
        if mode in ("slow_cross", "fast_cross") and self._cross(walker, mode, vehicles):
            return
        if mode != "stand" and self._kerb_walk(walker):
            return
        seconds = WALKER_STAND_S if mode == "stand" else WALKER_LINGER_S
        self._stand(walker, float(rng.uniform(*seconds)))

    def _back_to_sidewalk(self, walker: dict) -> bool:
        """
        A walk to the nearer sidewalk of the walker's lane when it stands on a driving lane. A crossing that took too
        long ends where the walker is; from the middle of the road a crossing is refused while a vehicle waits for it
        and a kerb walk bends too far, so the walker and the vehicle would wait for each other. Like a person caught on
        the road, it neither waits for vehicles nor needs a straight kerb.
        """
        location = carla.Location(x=walker["x"], y=-walker["y"], z=walker["z"])
        if self.carla_map.get_waypoint(location, project_to_road=False, lane_type=carla.LaneType.Driving) is None:
            return False
        site = self._site(walker["lane"], walker["s"])
        if site is None:
            return False
        targets = [
            (math.hypot(point[0] - walker["x"], point[1] - walker["y"]), side, point)
            for side in (walker["side"], -walker["side"])
            if (point := self._walk_point(site, side, 0.0)) is not None
        ]
        if not targets:
            return False
        _, side, target = min(targets)
        walker["side"], walker["across"] = side, 0.0
        self._move(walker, "back_to_sidewalk", target, float(self.rng.uniform(*BACK_TO_SIDEWALK_SPEED_MPS)), 0.0)
        self.telemetry.count("walker_back_to_sidewalk")
        return True

    def _kerb_walk(self, walker: dict) -> bool:
        """A straight walk along the sidewalk, in the walker's direction or back; shorter where the road bends."""
        lane, s, side = walker["lane"], walker["s"], walker["side"]
        length = float(self.rng.uniform(*KERB_WALK_M))
        for across in (walker["across"], float(self.rng.uniform(-1.0, 1.0))):
            for walk in (length, 0.5 * length, 0.25 * length):
                for sign in (walker["sign"], -walker["sign"]):
                    mid, end = (
                        self._site(lane, s + sign * 0.5 * walk),
                        self._site(lane, s + sign * walk),
                    )
                    if mid is None or end is None:
                        continue
                    target = self._walk_point(end, side, across)
                    mid_point = self._walk_point(mid, side, across)
                    if target is None or mid_point is None:
                        continue
                    bend = math.hypot(
                        0.5 * (walker["x"] + target[0]) - mid_point[0],
                        0.5 * (walker["y"] + target[1]) - mid_point[1],
                    )
                    if bend > KERB_WALK_BEND_M or not self._path_clear(walker, target, end["walk"][side][2]):
                        continue
                    walker["sign"], walker["s"], walker["across"] = sign, s + sign * walk, across
                    speed = float(self.rng.uniform(*KERB_WALK_SPEED_MPS))
                    self._move(walker, "kerb_walk", target, speed, 0.0)
                    return True
        return False

    def _cross(self, walker: dict, mode: str, vehicles: np.ndarray) -> bool:
        """A crossing to the sidewalk on the other side; refused with a vehicle near its path."""
        rng, lane, s, side = self.rng, walker["lane"], walker["s"], walker["side"]
        site = self._site(lane, s)
        if site is None or site["walk"][side] is None or site["walk"][-side] is None:
            return False
        slow = mode == "slow_cross"
        skew = float(rng.uniform(0.0, SLOW_CROSS_SKEW_RAD)) if slow else 0.0
        width = site["walk"][side][0] + site["walk"][-side][0]
        shift = float(rng.choice([-1.0, 1.0])) * math.tan(skew) * width
        across = float(rng.uniform(-1.0, 1.0))
        end = self._site(lane, s + shift)
        target = None if end is None else self._walk_point(end, -side, across)
        if target is None or end is None:
            shift, end, target = 0.0, site, self._walk_point(site, -side, across)
        if not self._path_clear(walker, target, end["walk"][-side][2]):
            return False
        if (
            len(vehicles)
            and np.min(
                segment_distance(
                    vehicles[:, 0],
                    vehicles[:, 1],
                    walker["x"],
                    walker["y"],
                    target[0],
                    target[1],
                ),
            )
            <= CROSS_CLEAR_M
        ):
            self.telemetry.count("walker_crossing_refused")
            return False
        speed = rng.uniform(*(SLOW_CROSS_SPEED_MPS if slow else FAST_CROSS_SPEED_MPS))
        wait = rng.uniform(*(SLOW_CROSS_WAIT_S if slow else FAST_CROSS_WAIT_S))
        walker["s"], walker["side"], walker["across"] = s + shift, -side, across
        self._move(walker, mode, target, float(speed), float(wait))
        self.telemetry.count(f"walker_{mode}")
        return True

    # -- population --------------------------------------------------------------------------------------------------

    def _spawn(self, ego_xy: tuple[float, float]) -> bool:
        distance = np.hypot(
            self.lane_mid[:, 0] - ego_xy[0],
            self.lane_mid[:, 1] - ego_xy[1],
        )
        near = np.flatnonzero(distance <= self.radius_m + self.lane_mid[:, 2])
        if len(near) == 0:
            return False
        pick = int(self.rng.choice(near))
        lane = int(self.lanes[pick])
        s = float(self.rng.uniform(0.0, self.arc[lane][-1]))
        site = self._site(lane, s)
        if site is None:
            return False
        sides = [side for side in (1.0, -1.0) if site["walk"][side] is not None]
        if not sides:
            self.telemetry.count("walker_no_sidewalk")
            return False
        side = float(self.rng.choice(sides))
        across = float(self.rng.uniform(-1.0, 1.0))
        x, y = self._walk_point(site, side, across)
        z = site["walk"][side][2]
        to_ego = math.hypot(x - ego_xy[0], y - ego_xy[1])
        if not WALKER_SPAWN_MIN_M <= to_ego <= self.radius_m:
            return False
        if any(math.hypot(w["x"] - x, w["y"] - y) < WALKER_CLEARANCE_M for w in self.walkers.values()):
            return False
        if not self._spot_free(x, y, z):
            self.telemetry.count("walker_spawn_blocked")
            return False
        blueprint = self.blueprints[int(self.rng.integers(len(self.blueprints)))]
        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "false")
        blueprint.set_attribute("role_name", "gigaflow_walker")
        sign = float(self.rng.choice([-1.0, 1.0]))
        facing = (-sign * site["ry"], sign * site["rx"])
        yaw = -math.degrees(math.atan2(facing[1], facing[0]))
        actor = self.world.try_spawn_actor(
            blueprint,
            carla.Transform(
                carla.Location(x=x, y=-y, z=z + 1.0),
                carla.Rotation(yaw=yaw),
            ),
        )
        if actor is None:
            return False
        walker = {
            "actor": actor,
            "lane": lane,
            "s": s,
            "side": side,
            "across": across,
            "sign": sign,
            "x": x,
            "y": y,
            "z": z,
            "facing": facing,
            "speed": 0.0,
        }
        self._stand(walker, float(self.rng.uniform(*WALKER_LINGER_S)))
        self.walkers[actor.id] = walker
        self.telemetry.count("walker_spawn")
        return True

    def step(self, snapshot: WorldSnapshot, ego_xy: tuple[float, float]):
        """Despawns and spawns pedestrians around the ego and applies one tick of every pedestrian's leg."""
        for actor_id in [
            i
            for i, w in self.walkers.items()
            if math.hypot(w["x"] - ego_xy[0], w["y"] - ego_xy[1]) > self.radius_m + DESPAWN_MARGIN_M
            or not w["actor"].is_alive
        ]:
            walker = self.walkers.pop(actor_id)
            self.telemetry.count("walker_despawn")
            if walker["actor"].is_alive:
                walker["actor"].destroy()
        for _ in range(WALKER_SPAWNS_PER_TICK):
            if len(self.walkers) >= self.count:
                break
            self._spawn(ego_xy)
        vehicles = np.stack([snapshot.x, snapshot.y], 1)[~snapshot.is_walker]
        commands = []
        for actor_id, walker in self.walkers.items():
            row = snapshot.index.get(actor_id)
            if row is not None:
                walker["x"], walker["y"], walker["z"] = (
                    float(snapshot.x[row]),
                    float(snapshot.y[row]),
                    float(snapshot.z[row]),
                )
            leg = walker["leg"]
            walker["t"] += snapshot.dt
            moving = walker["t"] - leg["wait"]
            speed = 0.0
            if leg["path"] > 0.0 and moving >= 0.0:
                done = (walker["x"] - leg["start"][0]) * leg["dir"][0] + (walker["y"] - leg["start"][1]) * leg["dir"][1]
                if done >= leg["path"] or moving > 2.0 * leg["path"] / leg["speed"] + 3.0:
                    self._stand(walker, float(self.rng.uniform(*WALKER_LINGER_S)))
                else:
                    speed = leg["speed"] * min(1.0, moving / leg["ramp"])
            elif leg["path"] == 0.0 and moving >= 0.0:
                self._plan(walker, vehicles)
            walker["speed"] = speed
            fx, fy = walker["facing"]
            control = carla.WalkerControl(
                direction=carla.Vector3D(x=fx, y=-fy, z=0.0),
                speed=speed,
            )
            commands.append(carla.command.ApplyWalkerControl(actor_id, control))
        if commands:
            CarlaDataProvider.get_client().apply_batch(commands)

    def speeds(self) -> np.ndarray:
        """The speed every pedestrian was commanded this tick."""
        return np.array([w["speed"] for w in self.walkers.values()])

    def states(self) -> list[dict]:
        """Every pedestrian's position, commanded speed and leg, for the trace."""
        return [
            {
                "id": int(actor_id),
                "x": round(float(w["x"]), 2),
                "y": round(float(w["y"]), 2),
                "speed": round(float(w["speed"]), 2),
                "leg": w["leg"]["mode"],
                "leg_s": round(float(w["t"]), 1),
            }
            for actor_id, w in self.walkers.items()
        ]

    def destroy(self):
        for walker in self.walkers.values():
            if walker["actor"].is_alive:
                walker["actor"].destroy()
        self.walkers.clear()
