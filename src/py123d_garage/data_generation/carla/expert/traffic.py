# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""OpenGigaFlow traffic agents kept around the ego."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import carla
import numpy as np
import torch
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from py123d_garage.data_generation.carla.expert.constants import (
    EGO_FEATURES,
    MAX_STOPPED_SECONDS,
    NUM_GOALS,
    STOPPED_SPEED,
    YELLOW_MIN_S,
)
from py123d_garage.data_generation.carla.expert.driver import (
    CLEAN_COEFS,
    ExpertDriver,
    junction_goals,
    override_kinematic,
    sample_reward_coefs,
)
from py123d_garage.data_generation.carla.expert.geometry import resample, wrap_angle
from py123d_garage.data_generation.carla.expert.observation import ExpertObserver, WorldSnapshot
from py123d_garage.data_generation.carla.expert.policy import ExpertPolicy
from py123d_garage.data_generation.carla.expert.road_map import RoadMap
from py123d_garage.data_generation.carla.expert.telemetry import ExpertTelemetry

LOG = logging.getLogger(__name__)

# Traffic: OpenGigaFlow agents around the ego, posed by the jerk model.
# Four-wheeled blueprints of these base types are too big for the traffic.
BIG_BASE_TYPES = ("truck", "bus")


def _sharp(samples: np.ndarray) -> bool:
    """Whether a lane's centre line, sampled every LANE_SAMPLE_M, turns faster than a SHARP_RADIUS_M circle."""
    span = max(round(SHARP_WINDOW_M / LANE_SAMPLE_M), 1)
    if len(samples) <= span + 1:
        return False
    heading = np.unwrap(np.arctan2(*np.diff(samples, axis=0)[:, ::-1].T))
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(samples, axis=0).T))])[:-1]
    turn = np.abs(heading[span:] - heading[:-span])
    run = arc[span:] - arc[:-span]
    return bool(np.any(turn > run / SHARP_RADIUS_M))


def traffic_blueprints(library, night: bool) -> tuple[list, list, list]:
    """
    The car, bicycle and motorbike blueprints the traffic draws from: every vehicle of the server but the trucks and
    buses. At night only vehicles with lights drive, so a kind may be empty.
    """
    cars, bicycles, motorbikes = [], [], []
    for blueprint in sorted(library.filter("vehicle.*"), key=lambda blueprint: blueprint.id):
        if night and not blueprint.get_attribute("has_lights").as_bool():
            continue
        base_type = blueprint.get_attribute("base_type").as_str().lower()
        if blueprint.get_attribute("number_of_wheels").as_int() == 2:
            (bicycles if base_type == "bicycle" else motorbikes).append(blueprint)
        elif base_type not in BIG_BASE_TYPES:
            cars.append(blueprint)
    return cars, bicycles, motorbikes


BICYCLE_SPEED_LIMIT_MPS = 6.0
# Bicycles ride on roads up to this speed limit (50 km/h): none are spawned on faster roads, and their routes turn onto
# one only where there is no other way. Motorbikes ride everywhere.
BICYCLE_ROAD_LIMIT_MPS = 50.0 / 3.6

SPAWN_MIN_DISTANCE_M, SPAWN_CLEARANCE_M, DESPAWN_MARGIN_M = 25.0, 10.0, 40.0

# A traffic agent starts at speed: no vehicle in its lane this far ahead.
SPAWN_AHEAD_CLEARANCE_M, SPAWN_AHEAD_HALF_WIDTH_M = 30.0, 2.5
# and its speed lets it stop behind the nearest one with this braking (15 m/s needs 66 m: an agent spawned at that
# speed 50 m behind a queue swerved into the oncoming lane).
SPAWN_BRAKING_MPS2 = 2.0


# A successor turning more than this is a turn; a route never takes two turns to the same side in a row.
ROUTE_TURN_RAD = 0.5
# A traffic agent's route is walked in pieces of this length; its goals follow from the junctions on it.
ROUTE_PIECE_M = 300.0
STUCK_SECONDS = 60.0
JAM_DISTANCE_M, JAM_SECONDS = 10.0, 120.0
# A route picks a successor by its congestion: the vehicles within LANE_CATCH_M of the successor and of the lanes after
# it, per VEHICLE_SPACING_M of their length. A full lane weighs exp(-CONGESTION_WEIGHT) of an empty one, a lane
# narrower than NARROW_LANE_M or bending tighter than SHARP_RADIUS_M (over SHARP_WINDOW_M) TIGHT_LANE_WEIGHT of another:
# vehicles crawl through such a lane and the traffic behind them backs up.
LANE_SAMPLE_M, LANE_CATCH_M, VEHICLE_SPACING_M = 2.0, 2.5, 8.0
CONGESTION_WEIGHT = 3.0
NARROW_LANE_M, SHARP_RADIUS_M, SHARP_WINDOW_M, TIGHT_LANE_WEIGHT = 3.0, 6.0, 4.0, 0.25
# Once the ego has waited EGO_WAIT_SECONDS, no new agent is routed into a junction within EGO_JUNCTION_RADIUS_M of it:
# new agents refilled the roundabout the ego waited to enter.
EGO_WAIT_SECONDS, EGO_JUNCTION_RADIUS_M = 20.0, 40.0


@dataclass(frozen=True)
class TrafficBehavior:
    """
    How a traffic agent drives. The base behaviour is the policy with the clean reward weights.

    A subclass changes what the policy is conditioned on (`coefs`), or acts on its agent every tick before the
    observation is built (`on_tick`): its goals, its speed limit, what it sees.
    """

    name: str = "normal"

    def coefs(self, rng: np.random.Generator) -> np.ndarray:
        """Reward coefficients of a new agent."""
        return CLEAN_COEFS

    def on_tick(self, agent: ExpertDriver, snapshot: WorldSnapshot, ego: ExpertDriver):
        """Called for the behaviour's agent every tick."""


@dataclass(frozen=True)
class RandomizedRewards(TrafficBehavior):
    """The trainer's randomised reward weights: every driving style of the training, careless ones included."""

    name: str = "randomized"

    def coefs(self, rng: np.random.Generator) -> np.ndarray:
        return sample_reward_coefs(rng)


class ExpertFleet:
    """
    The ego and the traffic agents, all driven by one batched policy call per tick. Every new agent draws one of
    the behaviours by its weight.
    """

    def __init__(
        self,
        policy: ExpertPolicy,
        road: RoadMap,
        world,
        ego: ExpertDriver,
        num_agents: int,
        radius_m: float,
        two_wheeler_fraction: float,
        behaviors: list[tuple[TrafficBehavior, float]],
        telemetry: ExpertTelemetry,
        seed: int,
    ):
        self.policy, self.road, self.world, self.ego = policy, road, world, ego
        self.behaviors = [b for b, _ in behaviors]
        weights = np.array([w for _, w in behaviors], np.float64)
        self.behavior_probs = weights / weights.sum()
        self.behavior: dict[int, TrafficBehavior] = {}
        self.telemetry = telemetry
        self.tail: dict[int, tuple] = {}
        self.num_agents, self.radius_m, self.two_wheeler_fraction = (
            num_agents,
            radius_m,
            two_wheeler_fraction,
        )
        self.rng = np.random.default_rng(seed)
        self.cars, self.bicycles, self.motorbikes = traffic_blueprints(
            world.get_blueprint_library(),
            night=world.get_weather().sun_altitude_angle < 0.0,
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy.to(self.device)
        self.observer: ExpertObserver | None = None
        self.stopped: dict[int, float] = {}
        self.yellow_onset: dict[int, float] = {}
        self.agents: dict[int, ExpertDriver] = {}
        self.actors: dict[int, object] = {}
        self.cursor: dict[int, tuple] = {}
        self.anchor: dict[int, tuple[float, float, float]] = {}
        lanes = road.lanes
        self.vehicle_xy = np.zeros((0, 2))
        self.lane_samples = [
            resample(np.stack([lane.x, lane.y], 1).astype(np.float64), LANE_SAMPLE_M) for lane in lanes
        ]
        self.tight = [
            (lane.width is not None and float(np.mean(lane.width)) < NARROW_LANE_M) or _sharp(samples)
            for lane, samples in zip(lanes, self.lane_samples, strict=True)
        ]
        self.lane_points = np.concatenate(
            [
                np.stack([np.full(len(lane.x) - 1, i), np.arange(len(lane.x) - 1)], 1)
                for i, lane in enumerate(lanes)
                if not getattr(lane, "is_junction", False)
            ],
        )
        self.lane_point_xy = np.array(
            [(lanes[i].x[k], lanes[i].y[k]) for i, k in self.lane_points],
        ).reshape(-1, 2)

    # -- routes ------------------------------------------------------------------------------------------------------

    def _successor(self, lane, last_turn: float, max_limit: float) -> tuple[int, float]:
        """
        A random successor of a lane that does not turn to the side of the walk's last turn, and the new last turn.
        Successors with a speed limit above max_limit are taken only where there is no other.
        """
        turns = [wrap_angle(self.road.lanes[j].heading[-1] - lane.heading[-1]) for j in lane.successors]
        allowed = [
            j
            for j, turn in zip(lane.successors, turns, strict=True)
            if abs(turn) < ROUTE_TURN_RAD or turn * last_turn <= 0.0
        ]
        allowed = allowed or lane.successors
        slow = [j for j in allowed if self.road.lanes[j].speed_limit <= max_limit]
        candidates = slow or allowed
        weights = np.array(
            [
                math.exp(-CONGESTION_WEIGHT * self._congestion(j)) * (TIGHT_LANE_WEIGHT if self.tight[j] else 1.0)
                for j in candidates
            ],
        )
        lane_idx = int(self.rng.choice(candidates, p=weights / weights.sum()))
        turn = turns[lane.successors.index(lane_idx)]
        return lane_idx, turn if abs(turn) >= ROUTE_TURN_RAD else last_turn

    def _congestion(self, lane_idx: int) -> float:
        """The vehicles on a lane and on its successors per VEHICLE_SPACING_M of their length."""
        if len(self.vehicle_xy) == 0:
            return 0.0
        ahead = [lane_idx, *self.road.lanes[lane_idx].successors]
        samples = np.concatenate([self.lane_samples[j] for j in ahead])
        length = sum(self.road.lanes[j].length for j in ahead)
        distance = np.hypot(
            samples[:, None, 0] - self.vehicle_xy[None, :, 0],
            samples[:, None, 1] - self.vehicle_xy[None, :, 1],
        ).min(axis=0)
        return float(np.count_nonzero(distance < LANE_CATCH_M)) * VEHICLE_SPACING_M / max(length, VEHICLE_SPACING_M)

    def _into_waiting_junction(self, points: np.ndarray, lanes: np.ndarray, ego_xy: tuple[float, float]) -> bool:
        """Whether a route enters a junction near the ego while the ego has waited EGO_WAIT_SECONDS."""
        if self.ego.seconds_stopped < EGO_WAIT_SECONDS:
            return False
        junction = np.array([self.road.lanes[int(lane)].is_junction for lane in lanes], bool)
        near = np.hypot(points[:, 0] - ego_xy[0], points[:, 1] - ego_xy[1]) < EGO_JUNCTION_RADIUS_M
        return bool(np.any(junction & near))

    def _route(
        self,
        length_m: float,
        lane_idx: int,
        k: int,
        last_turn: float,
        max_limit: float,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int, float]]:
        """
        The lane points after point k of a lane along a random successor walk, length_m long (shorter at a dead
        end): points (x, y, z), the lane of each and the cursor to continue from.
        """
        points, lanes, travelled = [], [], 0.0
        for _ in range(10000):
            lane = self.road.lanes[lane_idx]
            if k + 1 >= len(lane.x):
                if not lane.successors:
                    break
                lane_idx, last_turn = self._successor(lane, last_turn, max_limit)
                k = 0
                continue
            travelled += math.hypot(
                lane.x[k + 1] - lane.x[k],
                lane.y[k + 1] - lane.y[k],
            )
            k += 1
            points.append((lane.x[k], lane.y[k], lane.z[k]))
            lanes.append(lane_idx)
            if travelled >= length_m:
                break
        cursor = (lane_idx, k, last_turn, max_limit)
        return (
            np.array(points, np.float64).reshape(-1, 3),
            np.array(lanes, np.int64),
            cursor,
        )

    def _goals(self, points: np.ndarray, lanes: np.ndarray) -> tuple[np.ndarray, tuple]:
        """The goals of a piece of route and the route's tail behind the last goal (kept for the next piece)."""
        junction = np.array([self.road.lanes[int(lane)].is_junction for lane in lanes])
        goals, last = junction_goals(points, junction, end=False)
        arc = np.concatenate(
            [[0.0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))],
        )
        keep = max(int(np.searchsorted(arc, last)) - 1, 0)
        return goals, (points[keep:], lanes[keep:])

    # -- population --------------------------------------------------------------------------------------------------

    def _maintain(self, snapshot: WorldSnapshot, ego_xy: tuple[float, float]):
        self.vehicle_xy = np.array([[a.x, a.y] for a in self.agents.values()] + [list(ego_xy)], np.float64)
        for aid, a in list(self.agents.items()):
            if math.hypot(a.x - ego_xy[0], a.y - ego_xy[1]) > self.radius_m + DESPAWN_MARGIN_M:
                reason = "far"
            elif a.seconds_stopped > STUCK_SECONDS:
                reason = "stuck"
            elif self._jammed(aid, a, snapshot.time_s):
                reason = "jammed"
            elif a.goals_left() == 0:
                reason = "no_goals"
            else:
                continue
            LOG.debug(
                "Despawn agent %d (%s, %s) at (%.0f, %.0f)",
                aid,
                self.behavior[aid].name,
                reason,
                a.x,
                a.y,
            )
            self.telemetry.count(f"despawn_{reason}")
            self.actors.pop(aid).destroy()
            self.agents.pop(aid)
            self.behavior.pop(aid)
            self.cursor.pop(aid, None)
            self.tail.pop(aid, None)
            self.anchor.pop(aid, None)
        missing = self.num_agents - len(self.agents)
        if missing <= 0:
            return
        occupied = np.stack([snapshot.x, snapshot.y], 1) if len(snapshot.x) else np.zeros((0, 2))
        occupied = np.concatenate(
            [
                occupied,
                [[a.x, a.y] for a in self.agents.values()] or np.zeros((0, 2)),
                [ego_xy],
            ],
        )
        points = self.lane_points
        lanes = self.road.lanes
        px, py = self.lane_point_xy[:, 0], self.lane_point_xy[:, 1]
        dist = np.hypot(px - ego_xy[0], py - ego_xy[1])
        candidates = np.flatnonzero(
            (dist >= SPAWN_MIN_DISTANCE_M) & (dist <= self.radius_m),
        )
        self.rng.shuffle(candidates)
        spawned = 0
        for c in candidates:
            if spawned >= missing:
                break
            max_speed = math.inf
            if len(occupied):
                dx, dy = occupied[:, 0] - px[c], occupied[:, 1] - py[c]
                heading = lanes[points[c][0]].heading[points[c][1]]
                ahead = dx * math.cos(heading) + dy * math.sin(heading)
                side = -dx * math.sin(heading) + dy * math.cos(heading)
                in_lane = (ahead > 0.0) & (np.abs(side) < SPAWN_AHEAD_HALF_WIDTH_M)
                free = float(ahead[in_lane].min()) if in_lane.any() else math.inf
                if np.min(np.hypot(dx, dy)) < SPAWN_CLEARANCE_M or free < SPAWN_AHEAD_CLEARANCE_M:
                    continue
                # the agent can stop behind what stands in its lane with SPAWN_BRAKING_MPS2
                max_speed = math.sqrt(
                    2.0 * SPAWN_BRAKING_MPS2 * (free - SPAWN_CLEARANCE_M),
                )
            if self._spawn(int(points[c][0]), int(points[c][1]), max_speed, ego_xy):
                occupied = np.concatenate([occupied, [[px[c], py[c]]]])
                spawned += 1

    def _jammed(self, aid: int, agent: ExpertDriver, time_s: float) -> bool:
        """
        Whether an agent has stayed within JAM_DISTANCE_M of one point for JAM_SECONDS. A car crawling in a jam (a full
        roundabout) moves often enough to keep its standstill timer short, so only this catches it.
        """
        x, y, since = self.anchor.setdefault(aid, (agent.x, agent.y, time_s))
        if math.hypot(agent.x - x, agent.y - y) >= JAM_DISTANCE_M:
            self.anchor[aid] = (agent.x, agent.y, time_s)
            return False
        return time_s - since > JAM_SECONDS

    def _spawn(self, lane_idx: int, k: int, max_speed: float, ego_xy: tuple[float, float]) -> bool:
        lane = self.road.lanes[lane_idx]
        u = self.rng.random()
        slow_road = lane.speed_limit <= BICYCLE_ROAD_LIMIT_MPS
        if u < self.two_wheeler_fraction * 0.5 and slow_road and self.bicycles:
            bp, cap = self.rng.choice(self.bicycles), BICYCLE_SPEED_LIMIT_MPS
        elif u < self.two_wheeler_fraction and self.motorbikes:
            bp, cap = self.rng.choice(self.motorbikes), None
        else:
            bp, cap = self.rng.choice(self.cars), None
        if bp.has_attribute("color"):
            bp.set_attribute(
                "color",
                self.rng.choice(bp.get_attribute("color").recommended_values),
            )
        bp.set_attribute("role_name", "gigaflow")
        heading = float(
            math.atan2(lane.y[k + 1] - lane.y[k], lane.x[k + 1] - lane.x[k]),
        )
        x, y, z = float(lane.x[k]), float(lane.y[k]), float(lane.z[k])
        max_limit = BICYCLE_ROAD_LIMIT_MPS if cap is not None else math.inf
        points, lanes, cursor = self._route(ROUTE_PIECE_M, lane_idx, k, 0.0, max_limit)
        points = np.concatenate([[[x, y, z]], points])
        lanes = np.concatenate([[lane_idx], lanes])
        goals, tail = self._goals(points, lanes) if len(points) >= 2 else (np.zeros((0, 5)), None)
        if len(goals) == 0:
            self.telemetry.count("spawn_no_route")
            return False
        if self._into_waiting_junction(points, lanes, ego_xy):
            self.telemetry.count("spawn_into_ego_junction")
            return False
        transform = carla.Transform(
            carla.Location(x=x, y=-y, z=z + 0.3),
            carla.Rotation(yaw=-math.degrees(heading)),
        )
        actor = self.world.try_spawn_actor(bp, transform)
        if actor is None:
            self.telemetry.count("spawn_refused")
            return False
        actor.set_simulate_physics(False)
        behavior = self.behaviors[int(self.rng.choice(len(self.behaviors), p=self.behavior_probs))]
        limit = lane.speed_limit if cap is None else min(lane.speed_limit, cap)
        agent = ExpertDriver(self.policy, self.road)
        box = actor.bounding_box
        agent.init_kinematic(
            actor.id,
            2 * box.extent.x,
            2 * box.extent.y,
            x,
            y,
            z,
            heading,
            min(self.rng.uniform(0.5, 1.0) * limit, max_speed),
            goals,
            self.ego.controls,
            self.ego.dt,
            behavior.coefs(self.rng),
            cap,
        )
        self.agents[actor.id], self.actors[actor.id], self.cursor[actor.id] = (
            agent,
            actor,
            cursor,
        )
        agent.route_lanes = {int(lane) for lane in lanes}
        self.tail[actor.id] = tail
        self.behavior[actor.id] = behavior
        self.telemetry.count("spawn")
        LOG.debug(
            "Spawn agent %d (%s, %s) at (%.0f, %.0f)",
            actor.id,
            behavior.name,
            bp.id,
            x,
            y,
        )
        return True

    # -- tick --------------------------------------------------------------------------------------------------------

    def _stopped_seconds(self, snapshot: WorldSnapshot) -> np.ndarray:
        """
        Seconds every walker has stood still, tracked across ticks by actor id. Vehicles read 0, as in the
        OpenGigaFlow CARLA evaluation: a queue at a long red light must not look broken down. Static props read
        the longest time: with 0 the ego waited behind a construction site as behind a car that just stopped.
        """
        moving = np.hypot(snapshot.vx, snapshot.vy) >= STOPPED_SPEED
        stopped = {
            int(aid): 0.0 if move else self.stopped.get(int(aid), 0.0) + snapshot.dt
            for aid, move, walker in zip(
                snapshot.actor_ids,
                moving,
                snapshot.is_walker,
                strict=True,
            )
            if walker
        }
        self.stopped = stopped
        seconds = np.array([stopped.get(int(aid), 0.0) for aid in snapshot.actor_ids])
        return np.where(snapshot.is_static, MAX_STOPPED_SECONDS, seconds)

    def _yellow_remaining(self, snapshot: WorldSnapshot) -> dict[int, float]:
        """Yellow seconds left per light id; lights without a yellow time get YELLOW_MIN_S from the onset."""
        yellow, onset = {}, {}
        for lid, elapsed, total in snapshot.light_timers:
            lid = int(lid)
            if snapshot.light_states.get(lid) != 2:
                continue
            onset[lid] = self.yellow_onset.get(lid, snapshot.time_s)
            if total < 1e6:
                yellow[lid] = max(total - elapsed, 0.0)
            else:
                yellow[lid] = max(
                    YELLOW_MIN_S - (snapshot.time_s - onset[lid]),
                    snapshot.dt,
                )
        self.yellow_onset = onset
        return yellow

    def step(
        self,
        snapshot: WorldSnapshot,
        ego_row: list,
        ego_gear: int,
    ) -> tuple[float, float, float]:
        ego_state = self.ego.ego_state(ego_row)
        with self.telemetry.timed("population"):
            self._maintain(snapshot, ego_state[:2])
        with self.telemetry.timed("prepare"):
            for aid, agent in self.agents.items():
                if agent.goals_left() > NUM_GOALS:
                    continue
                points, lanes, self.cursor[aid] = self._route(
                    ROUTE_PIECE_M,
                    *self.cursor[aid],
                )
                if len(points) == 0:
                    continue
                goals, self.tail[aid] = self._goals(
                    np.concatenate([self.tail[aid][0], points]),
                    np.concatenate([self.tail[aid][1], lanes]),
                )
                agent.route_lanes |= {int(lane) for lane in lanes}
                if len(goals):
                    agent.extend_goals(goals)
            for aid, agent in self.agents.items():
                self.behavior[aid].on_tick(agent, snapshot, self.ego)
                override_kinematic(snapshot, agent)
            drivers = [self.ego, *list(self.agents.values())]
            prepared = [self.ego.prepare(ego_state, snapshot.time_s)] + [
                a.prepare(a.kinematic_state(), snapshot.time_s) for a in self.agents.values()
            ]
        if self.observer is None:
            self.observer = ExpertObserver(self.road, self.ego.controls, self.device)
        with self.telemetry.timed("observe"):
            rows, lanes = self.observer.observe(
                np.array([p[0] for p in prepared], np.float64),
                np.stack([p[1] for p in prepared]),
                np.stack([p[2] for p in prepared]),
                np.stack([d.reward_row for d in drivers]),
                snapshot,
                self._stopped_seconds(snapshot),
                self._yellow_remaining(snapshot),
            )
        for driver, lane in zip(drivers, lanes, strict=True):
            driver.current_lane = int(lane)
        with self.telemetry.timed("policy"), torch.no_grad():
            actions = self.policy.mean_action(self.policy.logits(rows)).cpu().numpy()
        self.last_rows = rows[:, :EGO_FEATURES].cpu().numpy()
        self.ego_row = rows[0].cpu().numpy()
        with self.telemetry.timed("apply"):
            commands = []
            for driver, action in zip(drivers, actions, strict=True):
                driver.act(action)
                if driver.kinematic:
                    tf = carla.Transform(
                        carla.Location(x=driver.x, y=-driver.y, z=driver.z),
                        carla.Rotation(yaw=-math.degrees(driver.heading)),
                    )
                    commands.append(carla.command.ApplyTransform(driver.actor_id, tf))
            if commands:
                CarlaDataProvider.get_client().apply_batch(commands)
        return self.ego.pedals(ego_gear)

    def drivers(self) -> tuple[list[ExpertDriver], list[str]]:
        """The ego and the traffic agents in the order of `last_rows`, and the agents' behaviour names."""
        return [self.ego, *self.agents.values()], [self.behavior[aid].name for aid in self.agents]

    def destroy(self):
        for actor in self.actors.values():
            if actor.is_alive:
                actor.destroy()
        self.agents.clear()
        self.actors.clear()
        self.behavior.clear()
