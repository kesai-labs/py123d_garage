# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""One policy-driven agent: route goals, stop-sign state, the jerk model and the ego's pedals."""

from __future__ import annotations

import math

import numpy as np

from py123d_garage.carla_help.vehicle_gains import PEDAL_GAINS
from py123d_garage.data_generation.carla.expert.constants import (
    ACCEL_LAT_LIMIT,
    ACCEL_LONG_LIMIT,
    BASE_MAX_SPEED,
    CONDITIONING_SPEED_SCALE,
    GOAL_RADIUS,
    JERK_LAT,
    JERK_LONG,
    MAX_BACKWARD_SPEED,
    MAX_SPEED,
    MAX_STEERING_ANGLE,
    MAX_STEERING_RATE,
    NUM_GOALS,
    ROUTE_MAX_LATERAL,
    STANDSTILL_JERK_DEADBAND,
    STANDSTILL_SPEED,
    STEERING_LIMIT,
    STOPPED_SPEED,
    WHEELBASE_PER_LENGTH,
    Z_BUFFER,
)
from py123d_garage.data_generation.carla.expert.geometry import (
    ego_frame,
    segment_distance,
    to_sim_heading,
    to_sim_xy,
    wrap_angle,
)
from py123d_garage.data_generation.carla.expert.observation import WorldSnapshot, build_controls
from py123d_garage.data_generation.carla.expert.policy import ExpertPolicy
from py123d_garage.data_generation.carla.expert.road_map import RoadMap

# Clean-eval reward coefficients, normalised into the context row (training bounds; speed: [1/2, 2]).
_REWARD = [  # value, low, high
    (GOAL_RADIUS, 2.0, 12.0),
    (3.0, 0.0, 20.0),
    (3.0, 0.0, 3.0),
    (3.0, 0.0, 3.0),
    (0.05, 0.0, 0.1),
    (0.025, 2.5e-4, 2.5e-2),
    (1.0, 0.0, 1.0),
    (0.0075, 2.5e-4, 7.5e-3),
    (0.0, -0.5, 0.5),
    (0.0025, 0.0, 5e-3),
    (0.005, 2.5e-4, 7.5e-3),
    (1.0, 0.0, 1.0),
    (2.5e-5, 0.0, 5e-5),
    (0.1, 0.0, 0.1),
    (1.0, 0.8, 1.25),
    (1.0, 0.8, 1.25),
    (1.0, 0.666, 1.5),
    (
        MAX_SPEED / BASE_MAX_SPEED,
        1.0 / CONDITIONING_SPEED_SCALE,
        CONDITIONING_SPEED_SCALE,
    ),
]

REWARD_ROW = np.array(
    [2.0 * np.clip((v - lo) / (hi - lo + 1e-8), 0.0, 1.0) - 1.0 for v, lo, hi in _REWARD],
    np.float32,
)

REWARD_BOUNDS = np.array([(lo, hi) for _, lo, hi in _REWARD], np.float64)

CLEAN_COEFS = np.array([v for v, _, _ in _REWARD], np.float64)

# Coefficients the trainer randomises per agent (indices into the 18 reward coefficients).
_RANDOM_COEFS = (0, 2, 3, 4, 5, 6, 7, 8, 10, 11, 13)


def sample_reward_coefs(rng: np.random.Generator) -> np.ndarray:
    """A traffic agent's reward coefficients: the clean-eval values with the trainer's randomised ones resampled."""
    coefs = np.array([v for v, _, _ in _REWARD], np.float64)
    for k in _RANDOM_COEFS:
        coefs[k] = rng.uniform(*REWARD_BOUNDS[k])
    for k in (14, 15, 16):
        coefs[k] = rng.uniform(REWARD_BOUNDS[k][0], REWARD_BOUNDS[k][1])
    coefs[17] = rng.uniform(0.75, 1.5)
    return coefs


def reward_row(coefs: np.ndarray) -> np.ndarray:
    lo, hi = REWARD_BOUNDS[:, 0], REWARD_BOUNDS[:, 1]
    return (2.0 * np.clip((coefs - lo) / (hi - lo + 1e-8), 0.0, 1.0) - 1.0).astype(
        np.float32,
    )


def override_kinematic(world: WorldSnapshot, agent: ExpertDriver):
    """A physics-free actor reports no velocity: its row takes the jerk model's state."""
    i = world.index.get(agent.actor_id)
    if i is None:
        return
    world.x[i], world.y[i], world.z[i], world.heading[i] = (
        agent.x,
        agent.y,
        agent.z,
        agent.heading,
    )
    world.vx[i], world.vy[i] = (
        agent.v * math.cos(agent.heading),
        agent.v * math.sin(agent.heading),
    )


# The ego's route keeps every PATH_STRIDE-th point of the dense plan.
PATH_STRIDE = 2
# Goals of a route: on its lane GOAL_BEFORE_JUNCTION_M before every junction and GOAL_PAST_JUNCTION_M past it, at most
# GOAL_MAX_GAP_M apart (filled every GOAL_FILL_M) and at least GOAL_MIN_GAP_M.
GOAL_BEFORE_JUNCTION_M, GOAL_PAST_JUNCTION_M = (100.0, 30.0), 20.0
GOAL_MAX_GAP_M, GOAL_FILL_M, GOAL_MIN_GAP_M = 200.0, 150.0, 8.0
# The ego takes the lane of a turn this far before the junction, where that lane runs straight (a lane turning less than
# STRAIGHT_LANE_RAD) within ADJACENT_LANE_M of the planned route.
EARLY_MERGE_M, STRAIGHT_LANE_RAD, ADJACENT_LANE_M = 150.0, 0.25, 5.0


def junction_goals(
    points: np.ndarray,
    junction: np.ndarray,
    end: bool,
) -> tuple[np.ndarray, float]:
    """
    Goals (x, y, z, dx, dy) along a route.

    An agent turns from the lane of its goals: with goals on the route's lane before a junction and a GOAL_RADIUS of
    3 m it merges early (median 123 m before the junction in the lane-choice test, 48 of 48 turns from the right lane;
    with goals only past the junction and 10 m: 5 of 48). No goal is closer than 30 m to a junction: a goal where
    vehicles wait at a red light is out of reach there, and the policy creeps over the stop line for it.

    Args:
        points: Route points (x, y, z).
        junction: Per point, whether it lies on a junction lane.
        end: The route ends at its last point (a goal there). Otherwise it continues: a junction the points end in
            gets no goal past it yet.

    Returns:
        The goals (N, 5) and the arc length of the last one along the points.
    """
    arc = np.concatenate(
        [[0.0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))],
    )
    marks = []
    inside = np.concatenate([[False], junction, [False]])
    for first, last in zip(
        np.flatnonzero(~inside[:-1] & inside[1:]),
        np.flatnonzero(inside[:-1] & ~inside[1:]) - 1,
        strict=True,
    ):
        marks += [arc[first] - before for before in GOAL_BEFORE_JUNCTION_M]
        if last < len(points) - 1 and (end or arc[last] + GOAL_PAST_JUNCTION_M <= arc[-1]):
            marks.append(min(arc[last] + GOAL_PAST_JUNCTION_M, arc[-1]))
    marks = sorted(mark for mark in marks if mark > GOAL_MIN_GAP_M)
    marks.append(arc[-1] if end else arc[-1] - GOAL_MAX_GAP_M + GOAL_FILL_M)
    placed, previous = [], 0.0
    for mark in marks:
        while mark - previous > GOAL_MAX_GAP_M:
            previous += GOAL_FILL_M
            placed.append(previous)
        if mark - previous >= GOAL_MIN_GAP_M and (end or mark is not marks[-1]):
            placed.append(mark)
            previous = mark
    goals = []
    for mark in placed:
        k = int(np.clip(np.searchsorted(arc, mark), 1, len(points) - 1))
        f = (mark - arc[k - 1]) / max(arc[k] - arc[k - 1], 1e-6)
        point = points[k - 1] + f * (points[k] - points[k - 1])
        direction = points[k, :2] - points[k - 1, :2]
        goals.append((*point, *direction))
    return np.array(goals, np.float64).reshape(-1, 5), float(previous)


class ExpertDriver:
    """One agent driven by the policy: route goals, the observation row, the jerk model and, for the ego, pedals."""

    def __init__(self, policy: ExpertPolicy, road: RoadMap):
        self.policy = policy
        self.road = road
        self.actor_id = -1
        self.coefs = np.array([v for v, _, _ in _REWARD], np.float64)
        self.reward_row = REWARD_ROW
        self.speed_limit_cap = None
        # a goal is reached within this distance; the same value is the first reward coefficient the policy sees
        self.goal_radius = GOAL_RADIUS
        self.route_lanes: set[int] = set()
        self.kinematic = False
        self.gear_shift_s = 0.0

    # -- route -------------------------------------------------------------------------------------------------------

    def init_route(self, route: dict):
        """route: tick_dt, ego {extent, box_z, blueprint, state}, sparse_plan, dense_plan, lights, stop_signs (CARLA frame)."""
        self.dt = float(route["tick_dt"])
        ego = route["ego"]
        self.extent = ego["extent"]
        self.box_z = ego["box_z"]
        self.length, self.width = 2.0 * self.extent[0], 2.0 * self.extent[1]
        self.wheelbase = WHEELBASE_PER_LENGTH * self.length
        gains = PEDAL_GAINS.get(ego["blueprint"])
        if gains is None:
            raise ValueError(
                f"no pedal gains for ego blueprint {ego['blueprint']}; known: {sorted(PEDAL_GAINS)}",
            )
        (
            self.gears,
            self.gear_shift_s,
            self.max_engine_braking,
            self.brake_per_mps2,
            self.curv_per_steer_rest,
            self.curv_per_steer_speed,
            self.rear_axle_to_center,
        ) = gains
        self.engaged_gear = 1

        # the dense plan as the ego's route, with the lane of every point
        dense = np.array(route["dense_plan"], np.float64)[::PATH_STRIDE]
        path = np.concatenate(
            [np.stack(to_sim_xy(dense[:, 0], dense[:, 1]), 1), dense[:, 2:3]],
            1,
        )
        step = np.gradient(path[:, :2], axis=0)
        lanes = np.array(
            [self._goal_lane(p[0], p[1], d[0], d[1]) for p, d in zip(path, step, strict=True)],
        )
        junction = np.array(
            [lane >= 0 and self.road.lanes[int(lane)].is_junction for lane in lanes],
        )
        path, lanes = self._merge_early(path, lanes, junction)
        self.route_lanes = {int(lane) for lane in lanes if lane >= 0}
        goals, _ = junction_goals(path, junction, end=True)
        sx, sy = to_sim_xy(ego["state"][0], ego["state"][1])
        first = 0
        while first + 1 < len(goals) and math.hypot(goals[first][0] - sx, goals[first][1] - sy) < GOAL_RADIUS:
            first += 1
        self._set_goals(goals[first:])
        self.controls = build_controls(route["lights"], route["stop_signs"])
        self._reset_motion()

    def init_kinematic(
        self,
        actor_id: int,
        length: float,
        width: float,
        x: float,
        y: float,
        z: float,
        heading: float,
        speed: float,
        goals: np.ndarray,
        controls: np.ndarray,
        dt: float,
        coefs: np.ndarray,
        speed_limit_cap: float | None,
    ):
        """A traffic agent whose pose is the jerk model's (no CARLA physics), in the simulator frame."""
        self.kinematic = True
        self.actor_id = actor_id
        self.dt = dt
        self.length, self.width = length, width
        self.wheelbase = WHEELBASE_PER_LENGTH * length
        self.x, self.y, self.z, self.heading, self.v = x, y, z, heading, speed
        self.coefs, self.reward_row = coefs, reward_row(coefs)
        self.speed_limit_cap = speed_limit_cap
        self.controls = controls
        self._set_goals(goals)
        self._reset_motion()

    def _merge_early(
        self,
        path: np.ndarray,
        lanes: np.ndarray,
        junction: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The route with its lane changes before junctions moved back.

        The leaderboard's plan changes to the lane of a turn in the last metres before the junction. Here the route's
        points up to EARLY_MERGE_M before every junction move onto the lane the plan enters the junction from, as far
        back as that lane runs straight beside the plan.
        """
        path, lanes = path.copy(), lanes.copy()
        predecessors = [[] for _ in self.road.lanes]
        for i, lane in enumerate(self.road.lanes):
            for j in lane.successors:
                predecessors[j].append(i)
        arc = np.concatenate(
            [[0.0], np.cumsum(np.hypot(*np.diff(path[:, :2], axis=0).T))],
        )
        for entry in np.flatnonzero(~junction[:-1] & junction[1:]):
            lane_idx = int(lanes[entry])
            if lane_idx < 0:
                continue
            # the entry lane and its straight predecessors, EARLY_MERGE_M long
            chain, length = [lane_idx], self.road.lanes[lane_idx].length
            while length < EARLY_MERGE_M:
                back = [
                    i
                    for i in predecessors[chain[-1]]
                    if abs(
                        wrap_angle(
                            self.road.lanes[i].heading[-1] - self.road.lanes[i].heading[0],
                        ),
                    )
                    < STRAIGHT_LANE_RAD
                ]
                if not back:
                    break
                chain.append(back[0])
                length += self.road.lanes[back[0]].length
            for k in range(int(entry), -1, -1):
                if junction[k] or arc[entry] - arc[k] > EARLY_MERGE_M:
                    break
                if int(lanes[k]) in chain:
                    continue
                best = None
                for i in chain:
                    lane = self.road.lanes[i]
                    ax, ay, bx, by = lane.x[:-1], lane.y[:-1], lane.x[1:], lane.y[1:]
                    dx, dy = bx - ax, by - ay
                    t = np.clip(
                        ((path[k, 0] - ax) * dx + (path[k, 1] - ay) * dy) / np.maximum(dx * dx + dy * dy, 1e-12),
                        0.0,
                        1.0,
                    )
                    px, py = ax + t * dx, ay + t * dy
                    d = np.hypot(px - path[k, 0], py - path[k, 1])
                    n = int(np.argmin(d))
                    if d[n] < ADJACENT_LANE_M and (best is None or d[n] < best[0]):
                        z = lane.z[n] + t[n] * (lane.z[n + 1] - lane.z[n])
                        best = (float(d[n]), (px[n], py[n], z), i)
                if best is None:
                    break
                path[k], lanes[k] = best[1], best[2]
        return path, lanes

    def _set_goals(self, goals: np.ndarray):
        self.goals = goals
        self.goal_lanes = [self._goal_lane(*g[[0, 1, 3, 4]]) for g in self.goals]
        seg = np.hypot(*np.diff(self.goals[:, :2], axis=0).T).astype(np.float32)
        self.goal_arc = np.concatenate([[0.0], np.cumsum(seg)]).astype(np.float64)
        self.window_start, self.goal_idx = 0, 0

    def extend_goals(self, goals: np.ndarray):
        """Appends route goals (rolling routes of traffic agents)."""
        self.goals = np.concatenate([self.goals, goals])
        self.goal_lanes += [self._goal_lane(*g[[0, 1, 3, 4]]) for g in goals]
        seg = np.hypot(*np.diff(self.goals[:, :2], axis=0).T).astype(np.float32)
        self.goal_arc = np.concatenate([[0.0], np.cumsum(seg)]).astype(np.float64)

    def goals_left(self) -> int:
        return len(self.goals) - (self.window_start + self.goal_idx)

    def _reset_motion(self):
        (
            self.stop_target,
            self.stop_completed,
            self.stop_failed,
            self.stop_standstill,
        ) = -1, False, -1, -1
        self.accel, self.steering = 0.0, 0.0
        self.held = False
        self.seconds_stopped = 0.0
        self.current_lane = -1
        self.prev_xy = None
        self.time_s = 0.0

    def _goal_lane(self, gx, gy, dx, dy) -> int:
        norm = math.hypot(dx, dy)
        best, best_d = -1, 6.0
        cx, cy = self.road.cell_of(gx, gy)
        cells = self.road.segment_cells
        near = (np.abs(cells[:, 0] - cx) <= 2) & (np.abs(cells[:, 1] - cy) <= 2) & (self.road.segments[:, 0] == 0)
        for lane_idx in np.unique(self.road.segments[near, 1]).astype(int):
            lane_idx = int(lane_idx)
            lane = self.road.lanes[lane_idx]
            ax, ay, bx, by = lane.x[:-1], lane.y[:-1], lane.x[1:], lane.y[1:]
            d = segment_distance(gx, gy, ax, ay, bx, by)
            if norm > 1e-6:
                sdx, sdy = bx - ax, by - ay
                sl = np.maximum(np.hypot(sdx, sdy), 1e-6)
                cross = (dx * sdy - dy * sdx) / (norm * sl)
                dot = (dx * sdx + dy * sdy) / (norm * sl)
                d = np.where((np.abs(cross) > 0.7071) | (dot < 0.0), np.inf, d)
            k = int(np.argmin(d))
            if d[k] < best_d:
                best, best_d = int(lane_idx), float(d[k])
        return best

    # -- per tick ----------------------------------------------------------------------------------------------------

    def ego_state(self, ego_row: list) -> tuple:
        """The physical ego's state from CARLA: x, y, z, travel heading, vx, vy, forward speed."""
        x, y = to_sim_xy(ego_row[0], ego_row[1])
        z = ego_row[2] + self.box_z - self.extent[2]
        heading = to_sim_heading(ego_row[3])
        vx, vy = ego_row[4], -ego_row[5]
        speed = vx * math.cos(heading) + vy * math.sin(heading)
        if speed < STANDSTILL_SPEED:
            if (not self.held and self.accel <= 0.0) or self.accel < 0.0:
                self.held, self.accel = True, 0.0
            if speed * self.accel <= 0.0:
                vx = vy = 0.0
        else:
            self.held = False
        heading += math.atan(
            self.rear_axle_to_center * math.tan(self.steering) / self.wheelbase,
        )
        return x, y, z, heading, vx, vy, speed

    def kinematic_state(self) -> tuple:
        c, s = math.cos(self.heading), math.sin(self.heading)
        return self.x, self.y, self.z, self.heading, self.v * c, self.v * s, self.v

    def prepare(
        self,
        state: tuple,
        time_s: float,
    ) -> tuple[tuple, np.ndarray, np.ndarray]:
        """Advances the goals and the stop-sign state -> (AGENT_FIELDS values, goals (3, 3), goal mask (3,))."""
        x, y, z, heading, vx, vy, _ = state
        self.last_state = state
        c, s = math.cos(heading), math.sin(heading)
        v_abs = math.hypot(vx, vy)
        speed_signed = math.copysign(v_abs, vx * c + vy * s)
        self._speed_signed, self._v_abs = speed_signed, v_abs
        prev = self.prev_xy if self.prev_xy is not None else (x, y)
        self.prev_xy = (x, y)
        self.time_s = time_s
        self._update_stop_sign(x, y, z, heading, c, s, v_abs, speed_signed, prev)
        self._advance_goals(x, y, z, prev)
        window = self.goals[self.window_start : self.window_start + NUM_GOALS]
        goals, mask = np.zeros((NUM_GOALS, 3)), np.zeros(NUM_GOALS)
        goals[self.goal_idx : len(window)] = window[self.goal_idx :, :3]
        mask[self.goal_idx : len(window)] = 1.0
        goal_lane = self.goal_lanes[self.window_start + self.goal_idx] if self.goal_idx < len(window) else -1
        cap = self.speed_limit_cap
        fields = (
            x,
            y,
            z,
            heading,
            vx,
            vy,
            speed_signed,
            self.length,
            self.width,
            self.wheelbase,
            float(np.clip(self.steering, -STEERING_LIMIT, STEERING_LIMIT)),
            self.accel,
            self.seconds_stopped,
            self.current_lane,
            math.inf if cap is None else cap,
            self.actor_id,
            goal_lane,
            self.stop_target,
            float(self.stop_completed),
            self.gear_shift_s,
        )
        return fields, goals, mask

    def act(self, action: np.ndarray):
        """Applies one policy action: the jerk model's acceleration and steering (and, kinematic, the new pose)."""
        self.last_action = action
        target_accel, target_steer, next_speed = self._jerk_step(
            action,
            self._speed_signed,
            self._v_abs,
        )
        self.seconds_stopped = self.seconds_stopped + self.dt if abs(next_speed) < STOPPED_SPEED else 0.0
        if self.kinematic:
            d = 0.5 * (next_speed + self._speed_signed) * self.dt
            curvature = math.tan(target_steer) / self.wheelbase
            theta = d * curvature
            if abs(curvature) < 1e-5 or abs(theta) < 1e-5:
                dx, dy = d, 0.0
            else:
                dx, dy = (
                    math.sin(theta) / curvature,
                    (1.0 - math.cos(theta)) / curvature,
                )
            c, s = math.cos(self.heading), math.sin(self.heading)
            self.x += dx * c - dy * s
            self.y += dx * s + dy * c
            self.heading = wrap_angle(self.heading + theta)
            self.v = next_speed
            if self.current_lane >= 0:
                self.z = self._lane_z(self.current_lane, self.x, self.y)
        self.accel, self.steering = target_accel, target_steer

    def pedals(self, gear: int) -> tuple[float, float, float]:
        """The ego's steer, throttle and brake for the acceleration and steering of the last act()."""
        return self._pedals(
            self.accel,
            -math.tan(self.steering) / self.wheelbase,
            self.last_state[6],
            gear,
        )

    def _lane_z(self, lane_idx: int, x: float, y: float) -> float:
        lane = self.road.lanes[lane_idx]
        d = segment_distance(x, y, lane.x[:-1], lane.y[:-1], lane.x[1:], lane.y[1:])
        k = int(np.argmin(d))
        return float(0.5 * (lane.z[k] + lane.z[k + 1]))

    def _advance_goals(self, x, y, z, prev):
        window = self.goals[self.window_start : self.window_start + NUM_GOALS]
        if self.goal_idx < len(window):
            g = window[self.goal_idx]
            if segment_distance(g[0], g[1], prev[0], prev[1], x, y) < self.goal_radius and abs(z - g[2]) < Z_BUFFER:
                self.goal_idx += 1
        if self.goal_idx >= len(window):
            start = self.window_start + len(window)
        else:
            current = self.window_start + self.goal_idx
            progress, lateral = self._route_progress(
                x,
                y,
                max(current - 1, 0),
                current + NUM_GOALS,
            )
            passed = lateral <= ROUTE_MAX_LATERAL and progress > self.goal_arc[current] + self.goal_radius
            start = int(np.searchsorted(self.goal_arc, progress, side="right")) if passed else current
        if start != self.window_start and start < len(self.goals):
            self.window_start, self.goal_idx = start, 0

    def _route_progress(self, x, y, first, last):
        last = min(last, len(self.goals) - 1)
        if last <= first:
            g = self.goals[first]
            return self.goal_arc[first], math.hypot(g[0] - x, g[1] - y)
        a, b = self.goals[first:last, :2], self.goals[first + 1 : last + 1, :2]
        d = b - a
        length_sq = np.maximum((d**2).sum(1), 1e-9)
        t = np.clip(
            ((x - a[:, 0]) * d[:, 0] + (y - a[:, 1]) * d[:, 1]) / length_sq,
            0.0,
            1.0,
        )
        dist = np.hypot(a[:, 0] + t * d[:, 0] - x, a[:, 1] + t * d[:, 1] - y)
        k = int(np.argmin(dist))
        return self.goal_arc[first + k] + t[k] * math.sqrt(length_sq[k]), float(dist[k])

    def _stop_frame(self, i):
        x0, y0, _, x1, y1, _, h = self.controls[i, 1:8]
        length = math.hypot(x1 - x0, y1 - y0)
        ax, ay = -(y1 - y0) / length, (x1 - x0) / length
        if ax * math.cos(h) + ay * math.sin(h) < 0:
            ax, ay = -ax, -ay
        return 0.5 * (x0 + x1), 0.5 * (y0 + y1), ax, ay, 0.5 * length

    def _in_stop_box(self, i, x, y, c, s):
        mx, my, ax, ay, half = self._stop_frame(i)
        box = np.array(
            [
                [mx + ax * u * 1.7 + ay * v * half, my + ay * u * 1.7 - ax * v * half]
                for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1))
            ],
        )
        local = np.array([ego_frame(px, py, x, y, c, s) for px, py in box])
        if np.any(np.all(np.abs(local) <= [self.length / 2, self.width / 2], axis=1)):
            return True
        ego = np.array(
            [
                [
                    x + c * u * self.length / 2 - s * v * self.width / 2,
                    y + s * u * self.length / 2 + c * v * self.width / 2,
                ]
                for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1))
            ],
        )
        for axis in ((c, s), (-s, c), (ax, ay), (-ay, ax)):
            pa, pb = ego @ axis, box @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
        return True

    def _update_stop_sign(self, x, y, z, heading, c, s, v_abs, v_signed, prev):
        signs = np.flatnonzero(self.controls[:, 0] == 2)

        def far(i):
            mx, my = self._stop_frame(i)[:2]
            return (x - mx) ** 2 + (y - my) ** 2 > 400.0

        for attr in ("stop_failed", "stop_standstill"):
            if getattr(self, attr) >= 0 and far(getattr(self, attr)):
                setattr(self, attr, -1)
        if self.stop_target >= 0 and far(self.stop_target):
            self.stop_target, self.stop_completed = -1, False
        if self.stop_target < 0 or not self.stop_completed:
            if v_abs < 0.1:
                for i in signs:
                    if not far(i) and abs(z - self.controls[i, 3]) <= Z_BUFFER and self._in_stop_box(i, x, y, c, s):
                        self.stop_standstill = int(i)
                        break
            target, best = -1, 400.0
            if v_signed >= -0.17:
                for i in signs:
                    if i == self.stop_failed or abs(z - self.controls[i, 3]) > Z_BUFFER:
                        continue
                    mx, my, ax, ay, half = self._stop_frame(i)
                    dx, dy = x - mx, y - my
                    if dx * dx + dy * dy >= best or abs(wrap_angle(heading - self.controls[i, 7])) > math.pi / 4:
                        continue
                    if dx * ax + dy * ay > 1.2 * 1.7 or abs(dx * ay - dy * ax) > 1.2 * half:
                        continue
                    target, best = int(i), dx * dx + dy * dy
            if target >= 0 and target != self.stop_target:
                self.stop_target, self.stop_completed = (
                    target,
                    target == self.stop_standstill,
                )
            if self.stop_target < 0:
                return
        if not self.stop_completed and v_abs < 0.1 and self._in_stop_box(self.stop_target, x, y, c, s):
            self.stop_completed = True
        if self.stop_completed:
            return
        mx, my, ax, ay, half = self._stop_frame(self.stop_target)
        sa = (prev[0] - mx) * ax + (prev[1] - my) * ay
        sb = (x - mx) * ax + (y - my) * ay
        if sa < 0 <= sb:
            f = sa / (sa - sb)
            px, py = prev[0] + f * (x - prev[0]), prev[1] + f * (y - prev[1])
            if abs((px - mx) * ay - (py - my) * ax) <= half + 17.5:
                self.stop_failed, self.stop_target = self.stop_target, -1

    def _jerk_step(self, action, speed_signed, v_abs):
        """The simulator's jerk model for one dt from the synced state -> (accel, steering angle, speed)."""
        c_throttle, c_steer, c_acc, c_speed = (
            self.coefs[14],
            self.coefs[15],
            self.coefs[16],
            self.coefs[17],
        )
        j_long = c_throttle * action[0] * (-JERK_LONG[0] if action[0] < 0 else JERK_LONG[-1])
        j_lat = c_steer * action[1] * JERK_LAT[-1]
        if v_abs < 1e-4 and abs(j_long) < STANDSTILL_JERK_DEADBAND:
            j_long = 0.0
        accel_lat = (
            speed_signed**2 * math.tan(float(np.clip(self.steering, -STEERING_LIMIT, STEERING_LIMIT))) / self.wheelbase
        )
        a_long = self.accel + j_long * self.dt
        a_long = (
            0.0
            if self.accel * a_long < 0
            else float(
                np.clip(a_long, ACCEL_LONG_LIMIT[0], ACCEL_LONG_LIMIT[1] * c_acc),
            )
        )
        a_lat = accel_lat + j_lat * self.dt
        a_lat = 0.0 if accel_lat * a_lat < 0 else float(np.clip(a_lat, *ACCEL_LAT_LIMIT))
        v_new = speed_signed + 0.5 * (a_long + self.accel) * self.dt
        if speed_signed * v_new < 0:
            v_new, a_long = 0.0, 0.0
        else:
            v_new = float(np.clip(v_new, MAX_BACKWARD_SPEED, BASE_MAX_SPEED * c_speed))
        v_eff = max(abs(v_new), 1.0)
        steer = math.atan(a_lat / (v_eff * v_eff) * self.wheelbase)
        current = float(np.clip(self.steering, -STEERING_LIMIT, STEERING_LIMIT))
        delta = float(
            np.clip(
                steer - current,
                -MAX_STEERING_RATE * self.dt,
                MAX_STEERING_RATE * self.dt,
            ),
        )
        steer = float(np.clip(current + delta, -MAX_STEERING_ANGLE, MAX_STEERING_ANGLE))
        return a_long, steer, v_new

    def _pedals(self, accel, curvature, speed, gear):
        """Target acceleration and curvature (positive right, CARLA's steer sign) -> steer, throttle, brake."""
        if gear > 0:
            self.engaged_gear = gear
        forward = max(speed, 0.0)
        steer = float(
            np.clip(
                curvature / (self.curv_per_steer_rest + self.curv_per_steer_speed * forward),
                -1.0,
                1.0,
            ),
        )
        if self.held and accel <= 0.0:
            return steer, 0.0, 1.0
        speeds, holding, per_throttle = self.gears[min(self.engaged_gear, len(self.gears)) - 1]
        k = float(np.interp(forward, speeds, per_throttle))
        hold = float(np.interp(forward, speeds, holding))
        engine = 0.0 if gear == 0 else min(hold * k, self.max_engine_braking)
        throttle = float(np.clip(hold + accel / k, 0.0, 1.0))
        brake = float(np.clip(self.brake_per_mps2 * (-accel - engine), 0.0, 1.0))
        return steer, throttle, brake
