# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""One tick of the world and the batched observation rows of all agents."""

from __future__ import annotations

import math

import numpy as np
import torch

from py123d_garage.data_generation.carla.expert.constants import (
    ACCEL_LAT_LIMIT,
    ACCEL_LONG_LIMIT,
    BOUNDARY_FEATURES,
    BOUNDARY_SLOTS,
    LANE_CURVATURE_NORM,
    LANE_DISTANCE_NORM,
    LANE_FEATURES,
    LANE_GRAPH_NORM,
    LANE_SLOTS,
    LIGHT_STATES,
    MAX_STOPPED_SECONDS,
    MIN_PARTNER_SIZE,
    OBS_NORM_GOAL,
    OBS_NORM_LENGTH,
    OBS_NORM_SEG_LENGTH,
    OBS_NORM_SEG_WIDTH,
    OBS_NORM_SPEED,
    OBS_NORM_WIDTH,
    OBS_NORM_XY,
    OBS_NORM_Z,
    PARTNER_FEATURES,
    PARTNER_SLOTS,
    PERCEIVED_SIZE_MARGIN,
    RANGE_PARTNER,
    RANGE_ROAD_BEHIND,
    RANGE_ROAD_FRONT,
    RANGE_ROAD_SIDE,
    RANGE_TRAFFIC,
    STEERING_LIMIT,
    TRAFFIC_FEATURES,
    TRAFFIC_SLOTS,
    VRU_SIZE_PAD,
    YELLOW_MAX_S,
    Z_BUFFER,
)
from py123d_garage.data_generation.carla.expert.geometry import to_sim_heading, to_sim_xy, wrap_angle
from py123d_garage.data_generation.carla.expert.road_map import GRID_CELL_M, RoadMap


def _spiral_offsets(half: int) -> np.ndarray:
    """Cell offsets of a (2 half + 1)^2 window in the simulator's spiral order (right, up, left, down)."""
    out, x, y, d, steps, taken, legs = [(0, 0)], 0, 0, 0, 1, 0, 0
    moves = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    while len(out) < (2 * half + 1) ** 2:
        x, y = x + moves[d][0], y + moves[d][1]
        if abs(x) <= half and abs(y) <= half:
            out.append((x, y))
        taken += 1
        if taken == steps:
            taken, d, legs = 0, (d + 1) % 4, legs + 1
            if legs % 2 == 0:
                steps += 1
    return np.array(out)


def build_controls(lights: list, stop_signs: list) -> np.ndarray:
    """Traffic-light stop lines (one per stop waypoint) and stop-sign lines: [type, x0, y0, z0, x1, y1, z1, heading, light id]."""
    controls = []
    for light in lights:
        for wp in light["stop_waypoints"]:
            yaw = math.radians(wp["yaw_deg"])
            ax, ay = (
                -math.sin(yaw) * wp["lane_width"] / 2,
                math.cos(yaw) * wp["lane_width"] / 2,
            )
            x0, y0 = to_sim_xy(wp["x"] - ax, wp["y"] - ay)
            x1, y1 = to_sim_xy(wp["x"] + ax, wp["y"] + ay)
            z = wp.get("z", 0.0)
            controls.append(
                [1, x0, y0, z, x1, y1, z, to_sim_heading(wp["yaw_deg"]), light["id"]],
            )
    for sign in stop_signs:
        lane_yaw, box_yaw = math.radians(sign["lane"][3]), math.radians(sign["yaw_deg"])
        half = sign["extent"][1] if abs(math.cos(box_yaw - lane_yaw)) >= math.cos(math.pi / 4) else sign["extent"][0]
        ax, ay = -math.sin(lane_yaw) * half, math.cos(lane_yaw) * half
        cx, cy = sign["center"][0], sign["center"][1]
        x0, y0 = to_sim_xy(cx - ax, cy - ay)
        x1, y1 = to_sim_xy(cx + ax, cy + ay)
        controls.append(
            [
                2,
                x0,
                y0,
                sign["lane"][2],
                x1,
                y1,
                sign["lane"][2],
                to_sim_heading(sign["lane"][3]),
                -1,
            ],
        )
    return np.array(controls, np.float64).reshape(-1, 9)


class WorldSnapshot:
    """One tick of the CARLA world in the simulator frame, shared by all agents."""

    def __init__(
        self,
        partners: list,
        light_states: list,
        light_timers: list,
        time_s: float,
        dt: float,
        static_ids: frozenset[int] = frozenset(),
    ):
        rows = np.array(partners, np.float64).reshape(-1, 17)
        self.actor_ids = rows[:, 16].astype(np.int64)
        # actors that never move (props of a construction site, cones, signs)
        self.is_static = np.isin(self.actor_ids, list(static_ids))
        self.x, self.y = to_sim_xy(rows[:, 0], rows[:, 1])
        self.z = rows[:, 2] + rows[:, 10] - rows[:, 13]
        self.heading = np.radians(-rows[:, 3])
        self.vx, self.vy = rows[:, 4], -rows[:, 5]
        vru = (rows[:, 14] > 0) | (rows[:, 15] > 0)
        self.is_walker = rows[:, 14] > 0
        self.length = np.maximum(2.0 * rows[:, 11], MIN_PARTNER_SIZE) + np.where(
            vru,
            VRU_SIZE_PAD,
            0.0,
        )
        self.width = np.maximum(2.0 * rows[:, 12], MIN_PARTNER_SIZE) + np.where(
            vru,
            VRU_SIZE_PAD,
            0.0,
        )
        self.index = {int(a): i for i, a in enumerate(self.actor_ids)}
        self.light_states = {int(i): LIGHT_STATES[name] for i, name in light_states}
        self.light_timers = light_timers
        self.time_s, self.dt = time_s, dt


# The observer keeps the map elements within FOCUS_REACH_M of the agents (the road range plus the longest segment), and
# selects FOCUS_MARGIN_M more so the selection lasts a while.
FOCUS_REACH_M, FOCUS_MARGIN_M = 240.0, 100.0

AGENT_FIELDS = (
    "x",
    "y",
    "z",
    "heading",
    "vx",
    "vy",
    "speed_signed",
    "length",
    "width",
    "wheelbase",
    "steering",
    "accel",
    "seconds_stopped",
    "current_lane",
    "limit_cap",
    "actor_id",
    "goal_lane",
    "stop_target",
    "stop_completed",
    "yellow_margin",
)

_INT_FIELDS = ("current_lane", "actor_id", "goal_lane", "stop_target")

_NONE = 1 << 60


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


def _frame(px, py, x, y, c, s):
    dx, dy = px - x, py - y
    return dx * c + dy * s, -dx * s + dy * c


class ExpertObserver:
    """The observation rows of all agents of a tick in one torch pass, on the policy's device."""

    def __init__(self, road: RoadMap, controls: np.ndarray, device: torch.device):
        self.device = dev = device

        def tensor(a, dtype=torch.float32):
            return torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)

        self.seg = tensor(road.segments.astype(np.float32))
        self.seg_kind = self.seg[:, 0].long()
        self.seg_elem = self.seg[:, 1].long()
        self.seg_cells = tensor(road.segment_cells, torch.int64)
        self.seg_order = torch.arange(self.seg.shape[0], device=dev)
        self.grid_origin = road.grid_origin
        half = math.ceil(
            max(RANGE_ROAD_FRONT, RANGE_ROAD_BEHIND, RANGE_ROAD_SIDE) / GRID_CELL_M,
        )
        rank = torch.full((2 * half + 1, 2 * half + 1), _NONE, dtype=torch.int64)
        for i, (ox, oy) in enumerate(_spiral_offsets(half)):
            rank[ox + half, oy + half] = i
        self.half, self.rank = half, rank.to(dev)

        # raw lane segments with their smoothed heading and curvature
        rows = []
        for lane_idx, lane in enumerate(road.lanes):
            n = len(lane.x) - 1
            for k in range(n):
                avg, total = 0.0, 0.0
                for j in range(max(k - 1, 0), min(k + 1, n - 1) + 1):
                    w = 2.0 if j == k else 1.0
                    avg = lane.heading[j] if total == 0 else avg + w * wrap_angle(lane.heading[j] - avg) / (total + w)
                    total += w
                curvature = 0.0
                if n >= 2:
                    nxt = k + 1 if k < n - 1 else k
                    length = math.hypot(
                        lane.x[nxt] - lane.x[nxt - 1],
                        lane.y[nxt] - lane.y[nxt - 1],
                    )
                    if length >= 1e-3:
                        curvature = wrap_angle(lane.heading[nxt] - lane.heading[nxt - 1]) / length
                rows.append(
                    (
                        lane.x[k],
                        lane.y[k],
                        lane.z[k],
                        lane.x[k + 1],
                        lane.y[k + 1],
                        lane_idx,
                        avg,
                        curvature,
                    ),
                )
        ls = tensor(np.array(rows, np.float64))
        self.ls_ax, self.ls_ay, self.ls_az, self.ls_bx, self.ls_by = ls[:, :5].unbind(1)
        self.ls_lane = ls[:, 5].long()
        self.ls_heading, self.ls_curvature = ls[:, 6], ls[:, 7]
        self.ls_index = torch.arange(ls.shape[0], device=dev)
        self.num_lanes = len(road.lanes)

        edges = [
            (edge.x[k], edge.y[k], edge.z[k], edge.x[k + 1], edge.y[k + 1])
            for edge in road.edges
            for k in range(len(edge.x) - 1)
        ]
        e = tensor(np.array(edges, np.float64).reshape(-1, 5))
        self.e_x0, self.e_y0, self.e_z0, self.e_x1, self.e_y1 = e.unbind(1)

        self.lane_limit = tensor([lane.speed_limit for lane in road.lanes])
        self.graph = tensor(road.graph.astype(np.float32))

        # the whole map; the tensors above are narrowed to the elements around the agents (_focus)
        self._map = {
            name: getattr(self, name)
            for name in (
                "seg",
                "seg_kind",
                "seg_elem",
                "seg_cells",
                "ls_ax",
                "ls_ay",
                "ls_az",
                "ls_bx",
                "ls_by",
                "ls_lane",
                "ls_heading",
                "ls_curvature",
                "e_x0",
                "e_y0",
                "e_z0",
                "e_x1",
                "e_y1",
            )
        }
        self._focus_at: tuple[float, float, float] | None = None
        self.ctrl = tensor(controls.astype(np.float32).reshape(-1, 9))
        self.ctrl_mid = 0.5 * (self.ctrl[:, [1, 2, 3]] + self.ctrl[:, [4, 5, 6]])
        self.ctrl_kind = self.ctrl[:, 0].long()
        self.ctrl_light = [int(i) for i in controls.reshape(-1, 9)[:, 8]]
        self.is_light = controls.reshape(-1, 9)[:, 0] == 1

    def _focus(self, x: torch.Tensor, y: torch.Tensor):
        """
        Narrows the map tensors to the elements within reach of the agents. On a large town the agents see a small
        part of the map; the selection is kept until an agent comes within FOCUS_MARGIN_M of its border.
        """
        cx, cy = float(x[0]), float(y[0])
        reach = float(torch.hypot(x - cx, y - cy).max()) + FOCUS_REACH_M
        if self._focus_at is not None:
            fx, fy, radius = self._focus_at
            if math.hypot(cx - fx, cy - fy) + reach <= radius:
                return
        radius = reach + FOCUS_MARGIN_M
        self._focus_at = (cx, cy, radius)
        full = self._map
        masks = {
            "seg": torch.hypot(full["seg"][:, 3] - cx, full["seg"][:, 4] - cy) <= radius,
            "ls_": torch.hypot(full["ls_ax"] - cx, full["ls_ay"] - cy) <= radius,
            "e_": torch.hypot(full["e_x0"] - cx, full["e_y0"] - cy) <= radius,
        }
        for name, value in full.items():
            setattr(
                self,
                name,
                value[masks[next(k for k in masks if name.startswith(k))]],
            )
        self.seg_order = torch.arange(self.seg.shape[0], device=self.device)
        self.ls_index = torch.arange(self.ls_ax.shape[0], device=self.device)

    def _lane_association(self, x, y, z, heading, width, length, current_lane):
        """Signed lane distance, heading error, curvature and lane index (-1 off road) of every agent."""
        dev, n = self.device, x.shape[0]
        c, s = torch.cos(heading)[:, None], torch.sin(heading)[:, None]
        px, py = x[:, None], y[:, None]

        # a road edge crossing the agent's box puts it off road (Liang-Barsky)
        hx0, hy0 = _frame(self.e_x0[None], self.e_y0[None], px, py, c, s)
        hx1, hy1 = _frame(self.e_x1[None], self.e_y1[None], px, py, c, s)
        hl, hw = (length / 2)[:, None], (width / 2)[:, None]
        dx, dy = hx1 - hx0, hy1 - hy0
        t0, t1 = torch.zeros_like(dx), torch.ones_like(dx)
        reject = torch.zeros_like(dx, dtype=torch.bool)
        for p, q in ((-dx, hx0 + hl), (dx, hl - hx0), (-dy, hy0 + hw), (dy, hw - hy0)):
            zero = p == 0
            reject |= zero & (q < 0)
            r = q / torch.where(zero, torch.ones_like(p), p)
            t0 = torch.where(~zero & (p < 0), torch.maximum(t0, r), t0)
            t1 = torch.where(~zero & (p > 0), torch.minimum(t1, r), t1)
        crossing = ~reject & (t0 <= t1) & ((self.e_z0[None] - z[:, None]).abs() <= Z_BUFFER)
        offroad = crossing.any(1)

        # nearest point of every lane
        ax, ay, bx, by = (
            self.ls_ax[None],
            self.ls_ay[None],
            self.ls_bx[None],
            self.ls_by[None],
        )
        sdx, sdy = bx - ax, by - ay
        tx, ty = px - ax, py - ay
        length_sq = sdx * sdx + sdy * sdy
        t = (tx * sdx + ty * sdy) / torch.clamp(length_sq, min=1e-12)
        d_start = tx * tx + ty * ty
        d_end = (px - bx) ** 2 + (py - by) ** 2
        d_mid = (sdx * ty - sdy * tx) ** 2 / torch.clamp(length_sq, min=1e-12)
        d2 = torch.where(
            (length_sq <= 1e-6) | (t <= 0),
            d_start,
            torch.where(t >= 1, d_end, d_mid),
        )
        dist = torch.where(
            (self.ls_az[None] - z[:, None]).abs() <= Z_BUFFER,
            torch.sqrt(d2),
            torch.full_like(d2, math.inf),
        )
        lane = self.ls_lane[None].expand(n, -1)
        lane_min = torch.full((n, self.num_lanes), math.inf, device=dev).scatter_reduce(
            1,
            lane,
            dist,
            reduce="amin",
        )
        at_min = dist == lane_min.gather(1, lane)
        best_q = torch.full((n, self.num_lanes), _NONE, dtype=torch.int64, device=dev)
        best_q = best_q.scatter_reduce(
            1,
            lane,
            torch.where(at_min, self.ls_index[None].expand(n, -1), _NONE),
            reduce="amin",
        )
        q = torch.clamp(best_q, max=self.ls_index.shape[0] - 1)

        # candidates: lanes with an observation segment in the 5x5 cells around the agent, or a point within two cells
        cx = torch.trunc((x - self.grid_origin[0]) / GRID_CELL_M).long()
        cy = torch.trunc((y - self.grid_origin[1]) / GRID_CELL_M).long()
        near = (
            ((self.seg_cells[None, :, 0] - cx[:, None]).abs() <= 2)
            & ((self.seg_cells[None, :, 1] - cy[:, None]).abs() <= 2)
            & (self.seg_kind == 0)[None]
        )
        candidate = torch.zeros((n, self.num_lanes), dtype=torch.int64, device=dev)
        candidate = candidate.scatter_add(
            1,
            torch.where(near, self.seg_elem[None], 0),
            near.long(),
        )
        candidate = (candidate > 0) | (lane_min <= 2.0 * GRID_CELL_M)
        ok = candidate & torch.isfinite(lane_min) & (lane_min <= 3.0 * width[:, None])

        err = _wrap(heading[:, None] - self.ls_heading[q])
        score = 0.7 * lane_min / LANE_DISTANCE_NORM + 0.3 * err.abs() / math.pi
        lanes = torch.arange(self.num_lanes, device=dev)[None].expand(n, -1)
        switch = (current_lane[:, None] >= 0) & (lanes != current_lane[:, None])
        score = torch.where(ok, score + 0.05 * switch.float(), 1e9)
        best_score = score.min(1).values
        best = torch.where(score == best_score[:, None], lanes, _NONE).min(1).values
        best = torch.clamp(best, max=self.num_lanes - 1)
        found = (best_score < 1e9) & ~offroad

        qb = q.gather(1, best[:, None])[:, 0]
        dmin = lane_min.gather(1, best[:, None])[:, 0]
        side = (self.ls_bx[qb] - self.ls_ax[qb]) * (y - self.ls_ay[qb]) - (self.ls_by[qb] - self.ls_ay[qb]) * (
            x - self.ls_ax[qb]
        )
        signed = torch.where(side >= 0, -dmin, dmin)
        e = err.gather(1, best[:, None])[:, 0]
        return (
            torch.where(found, signed, LANE_DISTANCE_NORM),
            torch.where(found, e, 0.0),
            torch.where(found, self.ls_curvature[qb], 0.0),
            torch.where(found, best, -1),
        )

    def observe(
        self,
        fields: np.ndarray,
        goals: np.ndarray,
        goal_mask: np.ndarray,
        reward_rows: np.ndarray,
        world: WorldSnapshot,
        partner_stopped: np.ndarray,
        yellow: dict[int, float],
    ) -> tuple[torch.Tensor, np.ndarray]:
        """
        Agents (N, AGENT_FIELDS) and the tick's world -> rows (N, 1514) and the agents' lane indices.

        Args:
            fields: Per-agent values in AGENT_FIELDS order.
            goals: Next goals (N, NUM_GOALS, 3).
            goal_mask: Valid goals (N, NUM_GOALS).
            reward_rows: Reward coefficient rows (N, 18).
            world: Partners and traffic lights of the tick.
            partner_stopped: Seconds stopped of every world row.
            yellow: Yellow seconds left per traffic light id.

        Returns:
            Observation rows (N, 1514) on the device and the lane index of every agent (-1 off road).
        """
        dev = self.device

        def tensor(a, dtype=torch.float32):
            return torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)

        f = tensor(fields)
        a = {k: f[:, i] for i, k in enumerate(AGENT_FIELDS)}
        for k in _INT_FIELDS:
            a[k] = a[k].long()
        x, y, z, heading = a["x"], a["y"], a["z"], a["heading"]
        n = x.shape[0]
        c, s = torch.cos(heading), torch.sin(heading)
        cc, ss, xx, yy, zz = c[:, None], s[:, None], x[:, None], y[:, None], z[:, None]
        rows = torch.zeros((n, 1514), device=dev)
        self._focus(x, y)

        lane_dist, lane_err, lane_curv, lane_idx = self._lane_association(
            x,
            y,
            z,
            heading,
            a["width"],
            a["length"],
            a["current_lane"],
        )
        limit = torch.where(
            lane_idx >= 0,
            torch.minimum(self.lane_limit[lane_idx.clamp(min=0)], a["limit_cap"]),
            -1.0,
        )
        v, steer = a["speed_signed"], a["steering"]
        rows[:, :11] = torch.stack(
            [
                v / OBS_NORM_SPEED,
                (a["width"] + 2 * PERCEIVED_SIZE_MARGIN) / OBS_NORM_WIDTH,
                (a["length"] + 2 * PERCEIVED_SIZE_MARGIN) / OBS_NORM_LENGTH,
                steer / STEERING_LIMIT,
                a["accel"] / abs(ACCEL_LONG_LIMIT[0]),
                v * v * torch.tan(steer) / a["wheelbase"] / ACCEL_LAT_LIMIT[1],
                torch.clamp(lane_dist / LANE_DISTANCE_NORM, -1.0, 1.0),
                lane_err / math.pi,
                limit / OBS_NORM_SPEED,
                torch.clamp(a["seconds_stopped"] / MAX_STOPPED_SECONDS, max=1.0),
                torch.clamp(lane_curv / LANE_CURVATURE_NORM, -1.0, 1.0),
            ],
            1,
        )
        rows[:, 11:29] = tensor(reward_rows)
        g = tensor(goals)
        gx, gy = _frame(g[..., 0], g[..., 1], xx, yy, cc, ss)
        norm = torch.clamp(torch.hypot(gx, gy), min=OBS_NORM_GOAL)
        goal_rows = torch.stack(
            [gx / norm, gy / norm, (g[..., 2] - zz) / OBS_NORM_Z],
            -1,
        )
        rows[:, 29:38] = (goal_rows * tensor(goal_mask)[..., None]).reshape(n, -1)

        # partners: nearest PARTNER_SLOTS world rows in range
        wx, wy, wz, wh = (
            tensor(world.x),
            tensor(world.y),
            tensor(world.z),
            tensor(world.heading),
        )
        wvx, wvy = tensor(world.vx), tensor(world.vy)
        d2 = (wx[None] - xx) ** 2 + (wy[None] - yy) ** 2 + (wz[None] - zz) ** 2
        own = tensor(world.actor_ids, torch.int64)[None] == a["actor_id"][:, None]
        d2 = torch.where(own | (d2 > RANGE_PARTNER**2), math.inf, d2)
        k = min(PARTNER_SLOTS, d2.shape[1])
        n_partners = torch.zeros(n, dtype=torch.long, device=dev)
        if k > 0:
            vals, idx = torch.topk(d2, k, dim=1, largest=False, sorted=True)
            valid = torch.isfinite(vals)
            n_partners = valid.sum(1)
            pvx, pvy, ph = wvx[idx], wvy[idx], wh[idx]
            rx, ry = _frame(wx[idx], wy[idx], xx, yy, cc, ss)
            hc, hs = torch.cos(ph), torch.sin(ph)
            dvx, dvy = pvx - a["vx"][:, None], pvy - a["vy"][:, None]
            feat = torch.stack(
                [
                    rx / OBS_NORM_XY,
                    ry / OBS_NORM_XY,
                    (wz[idx] - zz) / OBS_NORM_Z,
                    tensor(world.length)[idx] / OBS_NORM_LENGTH,
                    tensor(world.width)[idx] / OBS_NORM_WIDTH,
                    hc * cc + hs * ss,
                    -hc * ss + hs * cc,
                    torch.copysign(torch.hypot(pvx, pvy), pvx * hc + pvy * hs) / OBS_NORM_SPEED,
                    torch.clamp(
                        tensor(partner_stopped)[idx] / MAX_STOPPED_SECONDS,
                        max=1.0,
                    ),
                    (dvx * cc + dvy * ss) / OBS_NORM_SPEED,
                    (-dvx * ss + dvy * cc) / OBS_NORM_SPEED,
                ],
                -1,
            )
            rows[:, 38 : 38 + PARTNER_FEATURES * k] = (feat * valid[..., None]).reshape(
                n,
                -1,
            )

        # lanes and road edges in the simulator's spiral cell order
        cx = torch.floor((x - self.grid_origin[0]) / GRID_CELL_M).long()
        cy = torch.floor((y - self.grid_origin[1]) / GRID_CELL_M).long()
        ox = self.seg_cells[None, :, 0] - cx[:, None]
        oy = self.seg_cells[None, :, 1] - cy[:, None]
        inside = (ox.abs() <= self.half) & (oy.abs() <= self.half)
        rank = self.rank[
            (ox + self.half).clamp(0, 2 * self.half),
            (oy + self.half).clamp(0, 2 * self.half),
        ]
        srx, sry = _frame(self.seg[None, :, 3], self.seg[None, :, 4], xx, yy, cc, ss)
        keep = inside & (srx >= -RANGE_ROAD_BEHIND) & (srx <= RANGE_ROAD_FRONT) & (sry.abs() <= RANGE_ROAD_SIDE)
        key = rank * self.seg.shape[0] + self.seg_order[None]
        counts = []
        for kind, slots, offset, width in (
            (0, LANE_SLOTS, 478, LANE_FEATURES),
            (1, BOUNDARY_SLOTS, 1178, BOUNDARY_FEATURES),
        ):
            kkey = torch.where(keep & (self.seg_kind[None] == kind), key, _NONE)
            kk = min(slots, kkey.shape[1])
            vals, idx = torch.topk(kkey, kk, dim=1, largest=False, sorted=True)
            valid = vals < _NONE
            counts.append(valid.sum(1))
            sel = self.seg[idx]
            feat = [
                srx.gather(1, idx) / OBS_NORM_XY,
                sry.gather(1, idx) / OBS_NORM_XY,
                (sel[..., 5] - zz) / OBS_NORM_Z,
                sel[..., 6] / OBS_NORM_SEG_LENGTH,
                sel[..., 7] * cc + sel[..., 8] * ss,
                -sel[..., 7] * ss + sel[..., 8] * cc,
            ]
            if kind == 0:
                # an empty slot may hold any segment: keep its index inside the lane tables
                lane_sel = sel[..., 1].long().clamp(max=self.num_lanes - 1)
                goal_lane = a["goal_lane"]
                has_goal = (goal_lane >= 0)[:, None]
                d = self.graph[goal_lane.clamp(min=0)[:, None], lane_sel]
                reach = torch.isfinite(d)
                ego_d = self.graph[goal_lane.clamp(min=0), lane_idx.clamp(min=0)][
                    :,
                    None,
                ]
                ego_reach = torch.isfinite(ego_d)
                rel = torch.clamp((d - ego_d) / LANE_GRAPH_NORM, -1.0, 1.0)
                to_goal = torch.where(
                    reach,
                    torch.clamp(d / LANE_GRAPH_NORM, max=1.0),
                    1.0,
                )
                relative = torch.where(
                    reach & ego_reach,
                    rel,
                    torch.where(reach, -1.0, torch.where(ego_reach, 1.0, 0.0)),
                )
                feat += [
                    sel[..., 9] / OBS_NORM_SEG_WIDTH,
                    torch.where(has_goal, to_goal, 0.0),
                    torch.where(has_goal & (lane_idx >= 0)[:, None], relative, 0.0),
                    torch.minimum(self.lane_limit[lane_sel], a["limit_cap"][:, None]) / OBS_NORM_SPEED,
                ]
            feat = torch.stack(feat, -1) * valid[..., None]
            rows[:, offset : offset + width * kk] = feat.reshape(n, -1)

        # traffic lights and stop signs
        n_ctrl = torch.zeros(n, dtype=torch.long, device=dev)
        if self.ctrl.shape[0]:
            light_state = tensor(
                [
                    world.light_states.get(lid, 4) if light else 0
                    for lid, light in zip(self.ctrl_light, self.is_light, strict=True)
                ],
                torch.int64,
            )
            light_yellow = tensor(
                [
                    yellow.get(lid, 0.0) if light else 0.0
                    for lid, light in zip(self.ctrl_light, self.is_light, strict=True)
                ],
            )
            cd2 = ((self.ctrl_mid[None] - torch.stack([x, y, z], 1)[:, None]) ** 2).sum(
                -1,
            )
            cd2 = torch.where(cd2 <= RANGE_TRAFFIC**2, cd2, math.inf)
            kc = min(TRAFFIC_SLOTS, cd2.shape[1])
            vals, idx = torch.topk(cd2, kc, dim=1, largest=False, sorted=True)
            valid = torch.isfinite(vals)
            n_ctrl = valid.sum(1)
            sel, kind = self.ctrl[idx], self.ctrl_kind[idx]
            stop_state = torch.where(
                idx == a["stop_target"][:, None],
                torch.where(a["stop_completed"][:, None] > 0, 3, 1),
                0,
            )
            state = torch.where(kind == 1, light_state[idx], stop_state)
            remaining = torch.clamp(
                light_yellow[idx] - a["yellow_margin"][:, None],
                min=0.0,
            )
            remaining = torch.where((kind == 1) & (state == 2), remaining, 0.0)
            remaining = torch.clamp(
                torch.ceil(remaining / world.dt - 1e-9) * world.dt,
                max=YELLOW_MAX_S,
            )
            ax_, ay_ = _frame(sel[..., 1], sel[..., 2], xx, yy, cc, ss)
            bx_, by_ = _frame(sel[..., 4], sel[..., 5], xx, yy, cc, ss)
            feat = torch.stack(
                [
                    ax_ / OBS_NORM_XY,
                    ay_ / OBS_NORM_XY,
                    bx_ / OBS_NORM_XY,
                    by_ / OBS_NORM_XY,
                    (0.5 * (sel[..., 3] + sel[..., 6]) - zz) / OBS_NORM_Z,
                    remaining / YELLOW_MAX_S,
                    kind.float(),
                    state.float(),
                ],
                -1,
            )
            rows[:, 1478 : 1478 + TRAFFIC_FEATURES * kc] = (feat * valid[..., None]).reshape(n, -1)
        rows[:, 1510:] = torch.stack(
            [counts[0], counts[1], n_partners, n_ctrl],
            1,
        ).float()
        return rows, lane_idx.cpu().numpy()
