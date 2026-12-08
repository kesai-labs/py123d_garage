# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Lanes, road edges, speed limits and the lane graph of a CARLA map, as in the policy's training maps."""

from __future__ import annotations

import hashlib
import heapq
import io
import logging
import math
import os
import pathlib
import pickle
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from py123d.datatypes import (
    RoadEdge,
    RoadLine,
    RoadLineType,
)
from py123d.parser.opendrive.opendrive_map_parser import iter_xodr_map_objects
from scipy.spatial import cKDTree

from py123d_garage.data_generation.carla.expert.geometry import (
    SIMPLIFY_TOLERANCE_M,
    Polyline,
    polyline_headings,
    resample,
    simplify,
    to_sim_xy,
    wrap_angle,
)

# Road map in the simulator frame: x right, y = -CARLA y, heading = -CARLA yaw (counter-clockwise positive).
LOG = logging.getLogger(__name__)

# Raise when a change to this module changes the built map (cached maps of older versions are ignored).
ROAD_MAP_VERSION = 5
PLAN_VIEW_SLACK_M = 0.05
PARAM_POLY3_PIECE_M = 0.5
# The speed limit of a junction lane turning more than TURN_MIN_RAD is at most the speed of this lateral acceleration
# on its radius: the policy took 10 m turns at 5.3 m/s and swung 1.1 m (median) outside its path; at 3.4 m/s 0.2 m.
TURN_LATERAL_ACCEL_MPS2, TURN_MIN_RAD = 1.5, 0.5
DENSE_STEP_M = 0.5

LINE_SIDE_PROBE_M, LINE_SIDE_REACH_M = 1.75, 1.2

SOLID_LINES = (
    RoadLineType.SOLID_WHITE,
    RoadLineType.SOLID_YELLOW,
    RoadLineType.DOUBLE_SOLID_WHITE,
    RoadLineType.DOUBLE_SOLID_YELLOW,
)

DEFAULT_SPEED_LIMIT_MPS = 30.0 / 3.6

GRID_CELL_M = 5.0

LANE_STRIDE = 2

STRIDE_HEADING_THRESHOLD_RAD = 0.2618


def _lane_pieces(carla_map):
    """
    Per topology piece of a driving lane: start and end waypoints, the dense centreline [(x, y, z, yaw_deg, width),
    ...] in CARLA's frame and the s range the piece covers on its start road.
    """
    pieces, seen = [], set()
    for start, end in carla_map.get_topology():
        if str(start.lane_type) != "Driving":
            continue
        # CARLA 1.0 lists a lane once per successor
        lane_key = (start.road_id, start.section_id, start.lane_id)
        if lane_key in seen:
            continue
        seen.add(lane_key)
        key = (end.road_id, end.section_id, end.lane_id)
        wp, rows, s_on_road = start, [], []
        for _ in range(20000):
            loc, rot = wp.transform.location, wp.transform.rotation
            rows.append((loc.x, loc.y, loc.z, rot.yaw, wp.lane_width))
            if (wp.road_id, wp.lane_id) == (start.road_id, start.lane_id):
                s_on_road.append(wp.s)
            if wp.transform.location.distance(end.transform.location) < DENSE_STEP_M:
                break
            nxt = [w for w in wp.next(DENSE_STEP_M) if (w.road_id, w.section_id, w.lane_id) == key]
            nxt = nxt or wp.next(DENSE_STEP_M)
            if not nxt:
                break
            wp = min(
                nxt,
                key=lambda w: w.transform.location.distance(end.transform.location),
            )
        loc, rot = end.transform.location, end.transform.rotation
        if np.hypot(rows[-1][0] - loc.x, rows[-1][1] - loc.y) > 1e-3:
            rows.append((loc.x, loc.y, loc.z, rot.yaw, end.lane_width))
        if len(rows) >= 2:
            s_range = (min(s_on_road), max(s_on_road))
            pieces.append((start, end, np.array(rows, dtype=np.float64), s_range))
    return pieces


def _speed_signs(carla_map, pieces) -> list[list[tuple[float, float]]]:
    """Per piece: the speed signs on it as (fraction of the piece in its direction of travel, limit m/s), in order."""
    signs = {}
    for landmark in carla_map.get_all_landmarks():
        if landmark.type == "274":
            signs.setdefault(landmark.road_id, []).append(landmark)
    events = []
    for start, _, _, (s_lo, s_hi) in pieces:
        forward = start.lane_id < 0  # OpenDRIVE: right lanes travel along increasing s
        span = max(s_hi - s_lo, 1e-3)
        on_piece = []
        for sign in signs.get(start.road_id, []):
            if not any(lo <= start.lane_id <= hi for lo, hi in sign.get_lane_validities()):
                continue
            if s_lo - 0.5 <= sign.s <= s_hi + 0.5:
                f = (sign.s - s_lo) / span if forward else (s_hi - sign.s) / span
                on_piece.append((float(np.clip(f, 0.0, 1.0)), sign.value / 3.6))
        events.append(sorted(on_piece))
    return events


def _road_type_speeds(carla_map) -> dict[int, float]:
    """Per road id: the first speed of its OpenDRIVE road types in m/s."""
    root = ET.fromstring(carla_map.to_opendrive())
    to_mps = {"mph": 0.44704, "km/h": 1 / 3.6, "m/s": 1.0}
    speeds = {}
    for road in root.iter("road"):
        speed = road.find("type/speed")
        if speed is not None and speed.get("max") not in (
            None,
            "no limit",
            "undefined",
        ):
            speeds[int(road.get("id"))] = float(speed.get("max")) * to_mps.get(
                speed.get("unit", "m/s"),
                1.0,
            )
    return speeds


def load_road_map(carla_map, cache_dir: str) -> RoadMap:
    """
    The RoadMap of a CARLA map, from the cache directory when it holds one of the same OpenDRIVE (building the map
    of a large town takes minutes). An empty cache_dir builds it every time.
    """
    if not cache_dir:
        return RoadMap(carla_map)
    digest = hashlib.sha1(carla_map.to_opendrive().encode()).hexdigest()[:16]
    path = pathlib.Path(cache_dir) / f"road_map_v{ROAD_MAP_VERSION}_{digest}.pkl"
    if path.exists():
        with path.open("rb") as file:
            return pickle.load(file)
    road = RoadMap(carla_map)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.tmp")
    with partial.open("wb") as file:
        pickle.dump(road, file, protocol=pickle.HIGHEST_PROTOCOL)
    partial.replace(path)
    return road


class RoadMap:
    """Driving lanes, road edges, the lane graph and the observation segments of one CARLA map."""

    def __init__(self, carla_map, simplify_tolerance: float = SIMPLIFY_TOLERANCE_M):
        pieces = _lane_pieces(carla_map)
        signs = _speed_signs(carla_map, pieces)
        self.lanes: list[Polyline] = []
        for start, _, rows, _ in pieces:
            sx, sy = to_sim_xy(rows[:, 0], rows[:, 1])
            pts = np.stack([sx, sy, rows[:, 2]], axis=1)
            idx = simplify(pts, simplify_tolerance)
            x, y, z = (pts[idx, k].astype(np.float32) for k in range(3))
            lane = Polyline(
                x,
                y,
                z,
                polyline_headings(x, y),
                rows[idx, 4].astype(np.float32),
            )
            lane.length = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
            lane.is_junction = bool(start.is_junction)
            self.lanes.append(lane)

        ends = np.array([[lane.x[-1], lane.y[-1]] for lane in self.lanes])
        starts = np.array([[lane.x[0], lane.y[0]] for lane in self.lanes])
        for i, lane in enumerate(self.lanes):
            d = np.hypot(*(starts - ends[i]).T)
            lane.successors = [
                int(j)
                for j in np.flatnonzero(d < 0.3)
                if j != i and abs(wrap_angle(self.lanes[j].heading[0] - lane.heading[-1])) < np.pi / 2
            ]
        road_speeds = _road_type_speeds(carla_map)
        self._resolve_speed_limits(
            signs,
            [road_speeds.get(p[0].road_id) for p in pieces],
        )
        self.graph = self._lane_graph()

        try:
            self.edges = _road_edges(carla_map, self.lanes, simplify_tolerance)
        except Exception as error:
            LOG.warning(
                "py123d cannot parse the OpenDRIVE of %s (%s: %s): road edges are the outline of the driving lanes",
                carla_map.name,
                type(error).__name__,
                str(error)[:120],
            )
            self.edges = _lane_outline_edges(self.lanes, simplify_tolerance)
        self._build_segments()

    def _resolve_speed_limits(
        self,
        signs: list[list[tuple[float, float]]],
        road_speeds: list[float | None],
    ):
        """
        A sign holds from its position to the next sign, across lane ends. Each lane takes the limit that holds over
        most of its length; a lane entered with no sign behind it takes the lowest exit limit of its predecessors, a lane
        with no sign upstream its road type's speed, and a lane without either the lowest limit of the lanes it connects.
        """
        predecessors = [[] for _ in self.lanes]
        for i, lane in enumerate(self.lanes):
            for j in lane.successors:
                predecessors[j].append(i)
        exit_limit = [events[-1][1] if events else None for events in signs]
        for _ in range(len(self.lanes)):
            changed = False
            for i in range(len(self.lanes)):
                if signs[i]:
                    continue
                entries = [exit_limit[p] for p in predecessors[i] if exit_limit[p] is not None]
                limit = min(entries) if entries else None
                if limit != exit_limit[i]:
                    exit_limit[i], changed = limit, True
            if not changed:
                break
        for i, lane in enumerate(self.lanes):
            entries = [exit_limit[p] for p in predecessors[i] if exit_limit[p] is not None]
            held = {}
            start, value = 0.0, min(entries) if entries else None
            for f, limit in signs[i] + [(1.0, None)]:
                if value is not None:
                    held[value] = held.get(value, 0.0) + f - start
                start, value = f, limit if limit is not None else value
            limit = max(held, key=held.get) if held else road_speeds[i]
            lane.speed_limit = -1.0 if limit is None else limit
        # lanes still without a limit (junction connectors): the lowest limit of the lanes they connect
        for _ in range(len(self.lanes)):
            changed = False
            for i, lane in enumerate(self.lanes):
                if lane.speed_limit > 0:
                    continue
                around = [
                    self.lanes[j].speed_limit
                    for j in predecessors[i] + lane.successors
                    if self.lanes[j].speed_limit > 0
                ]
                if around:
                    lane.speed_limit, changed = min(around), True
            if not changed:
                break
        for lane in self.lanes:
            if lane.speed_limit <= 0:
                lane.speed_limit = DEFAULT_SPEED_LIMIT_MPS
        # a turn in a junction is driven at the speed its radius allows; the turn is all the turning along the lane, so
        # that an S-shaped path into a roundabout counts both of its bends
        for lane in self.lanes:
            turn = sum(abs(wrap_angle(b - a)) for a, b in zip(lane.heading[:-1], lane.heading[1:], strict=True))
            if lane.is_junction and turn > TURN_MIN_RAD:
                comfortable = math.sqrt(TURN_LATERAL_ACCEL_MPS2 * lane.length / turn)
                lane.speed_limit = min(lane.speed_limit, comfortable)

    def _lane_graph(self) -> np.ndarray:
        """graph[to, from]: shortest successor path from the start of `from` to the start of `to`, inf if none."""
        n = len(self.lanes)
        dist = np.full((n, n), np.inf, np.float32)
        for s in range(n):
            d = [math.inf] * n
            d[s] = 0.0
            queue = [(0.0, s)]
            while queue:
                du, u = heapq.heappop(queue)
                if du > d[u]:
                    continue
                for v in self.lanes[u].successors:
                    dv = du + self.lanes[u].length
                    if dv < d[v]:
                        d[v] = dv
                        heapq.heappush(queue, (dv, v))
            dist[:, s] = d
        return dist

    def _build_segments(self):
        """Observation segments (lanes merged in runs of LANE_STRIDE near-collinear segments) bucketed on a 5 m grid."""
        rows = []  # kind, element, segment, mid x y z, half length, dir x y, width, bucket x y
        for kind, elements in ((0, self.lanes), (1, self.edges)):
            for e, line in enumerate(elements):
                n = len(line.x) - 1
                carriers = {}
                if kind == 0:
                    run = 0
                    for s in range(n):
                        if (
                            s > run
                            and abs(wrap_angle(line.heading[s] - line.heading[run])) > STRIDE_HEADING_THRESHOLD_RAD
                        ):
                            carriers[(run + s - 1) // 2] = (run, s)
                            run = s
                        if s - run + 1 < LANE_STRIDE and s < n - 1:
                            continue
                        carriers[(run + s) // 2] = (run, s + 1)
                        run = s + 1
                else:
                    carriers = {s: (s, s + 1) for s in range(n)}
                for s in range(n):
                    bx = 0.5 * (line.x[s] + line.x[s + 1])
                    by = 0.5 * (line.y[s] + line.y[s + 1])
                    if s not in carriers:
                        continue
                    a, b = carriers[s]
                    mx, my, mz = (0.5 * (v[a] + v[b]) for v in (line.x, line.y, line.z))
                    hx, hy = line.x[b] - mx, line.y[b] - my
                    half = math.hypot(hx, hy)
                    dx, dy = (hx / half, hy / half) if half > 0 else (hx, hy)
                    width = 0.5 * (line.width[a] + line.width[b]) if kind == 0 else 0.0
                    rows.append((kind, e, s, mx, my, mz, half, dx, dy, width, bx, by))
        seg = np.array(rows, dtype=np.float64)
        all_x = np.concatenate([line.x for line in self.lanes + self.edges])
        all_y = np.concatenate([line.y for line in self.lanes + self.edges])
        self.grid_origin = (float(all_x.min()), float(all_y.min()))
        self.grid_cols = int((all_x.max() - all_x.min()) / GRID_CELL_M) + 1
        cell_x = ((seg[:, 10] - self.grid_origin[0]) / GRID_CELL_M).astype(int)
        cell_y = ((seg[:, 11] - self.grid_origin[1]) / GRID_CELL_M).astype(int)
        lane_order = np.where(seg[:, 0] == 0, seg[:, 1], len(self.lanes) + seg[:, 1])
        order = np.lexsort((seg[:, 2], lane_order, cell_y * self.grid_cols + cell_x))
        self.segments = seg[order].astype(np.float32)
        self.segment_cells = np.stack([cell_x, cell_y], 1)[order]

    def cell_of(self, x, y):
        return int((x - self.grid_origin[0]) / GRID_CELL_M), int(
            (y - self.grid_origin[1]) / GRID_CELL_M,
        )


def _lane_outline_edges(lanes: list[Polyline], tolerance: float) -> list[Polyline]:
    """
    Road edges of a map py123d cannot parse: the outline of the union of the driving lanes, with the lanes on its
    left. It misses shoulders, medians and parking lanes (26 to 87% of the training maps' edge length).
    """
    strips = []
    for lane in lanes:
        points = np.stack([lane.x, lane.y], 1).astype(np.float64)
        tangent = np.gradient(points, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1) * (lane.width[:, None] / 2.0)
        strip = shapely.Polygon(
            np.concatenate([points + normal, (points - normal)[::-1]]),
        )
        strips.append(strip.buffer(0.05))
    area = shapely.unary_union(strips)
    lane_points = np.concatenate(
        [np.stack([lane.x, lane.y, lane.z], 1) for lane in lanes],
    )
    tree = cKDTree(lane_points[:, :2])
    edges = []
    for polygon in getattr(area, "geoms", [area]):
        for ring in [polygon.exterior, *polygon.interiors]:
            dense = resample(np.asarray(ring.coords)[::-1, :2], DENSE_STEP_M)
            z = lane_points[tree.query(dense)[1], 2]
            points = np.concatenate([dense, z[:, None]], 1)
            idx = simplify(points, tolerance)
            x, y, z = (points[idx, k].astype(np.float32) for k in range(3))
            edges.append(Polyline(x, y, z, polyline_headings(x, y)))
    return edges


def _param_poly3_lines(geometry: ET.Element) -> list[ET.Element]:
    """Straight pieces of at most PARAM_POLY3_PIECE_M that follow a paramPoly3 geometry, with its total length."""
    s0, x0, y0, heading, length = (float(geometry.get(key)) for key in ("s", "x", "y", "hdg", "length"))
    poly = geometry.find("paramPoly3")
    u, v = ([float(poly.get(f"{k}{axis}")) for k in "abcd"][::-1] for axis in ("U", "V"))
    pieces = max(2, math.ceil(length / PARAM_POLY3_PIECE_M))
    p = np.linspace(
        0.0,
        1.0 if poly.get("pRange") == "normalized" else length,
        pieces + 1,
    )
    local_x, local_y = np.polyval(u, p), np.polyval(v, p)
    x = x0 + local_x * math.cos(heading) - local_y * math.sin(heading)
    y = y0 + local_x * math.sin(heading) + local_y * math.cos(heading)
    lines = []
    for k in range(pieces):
        line = ET.Element(
            "geometry",
            {
                "s": repr(s0 + k * length / pieces),
                "x": repr(float(x[k])),
                "y": repr(float(y[k])),
                "hdg": repr(math.atan2(y[k + 1] - y[k], x[k + 1] - x[k])),
                "length": repr(length / pieces),
            },
        )
        ET.SubElement(line, "line")
        lines.append(line)
    return lines


def _road_edges(carla_map, lanes: list[Polyline], tolerance: float) -> list[Polyline]:
    """
    Road edges as in the OpenGigaFlow training maps: py123d's road edges of the OpenDRIVE map (parking lanes
    drivable) and the solid lines on the outer side of the driving lanes, with the nearest lane on their left.
    """
    # py123d has no paramPoly3 geometry (Town_C, Eixample): such a geometry becomes straight pieces. It also refuses
    # objects with an outline of fewer than three corners (CARLA 1.0's Town15 has one), roads that are
    # more than 1 mm longer than their plan view (Town_C; the last geometry is stretched to the road's length) and
    # controllers with a name as id (Eixample)
    root = ET.fromstring(carla_map.to_opendrive())
    for road in root.iter("road"):
        plan_view = road.find("planView")
        if plan_view is None:
            continue
        for geometry in list(plan_view):
            if geometry.find("paramPoly3") is not None:
                position = list(plan_view).index(geometry)
                plan_view.remove(geometry)
                for line in reversed(_param_poly3_lines(geometry)):
                    plan_view.insert(position, line)
        geometries = plan_view.findall("geometry")
        if not geometries:
            continue
        last = geometries[-1]
        end = sum(float(geometry.get("length")) for geometry in geometries)
        excess = float(road.get("length")) - end
        if 0.0 < excess < PLAN_VIEW_SLACK_M:
            last.set("length", repr(float(last.get("length")) + excess))
    for parent in list(root.iter()):
        for controller in parent.findall("controller"):
            parent.remove(controller)
    for parent in root.iter("objects"):
        for item in list(parent):
            corners = [c for outline in item.iter("outline") for c in outline]
            if 0 < len(corners) < 4:
                parent.remove(item)
    objects = list(
        iter_xodr_map_objects(
            io.BytesIO(ET.tostring(root)),
            internal_only=False,
            drivable_parking_lanes=True,
        ),
    )
    lane_tree = cKDTree(
        np.concatenate([resample(np.stack([lane.x, lane.y], 1)) for lane in lanes]),
    )
    polylines = []
    for map_object in objects:
        if isinstance(map_object, RoadEdge):
            polylines.append(np.asarray(map_object.polyline_3d.array)[:, :3])
        elif isinstance(map_object, RoadLine) and map_object.road_line_type in SOLID_LINES:
            points = np.asarray(map_object.polyline_3d.array)[:, :3]
            if len(points) < 2:
                continue
            # an outer line has a lane centre within reach on one side only
            tangent = np.gradient(points[:, :2], axis=0)
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
            normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1) * LINE_SIDE_PROBE_M
            left = lane_tree.query(points[:, :2] + normal)[0] < LINE_SIDE_REACH_M
            right = lane_tree.query(points[:, :2] - normal)[0] < LINE_SIDE_REACH_M
            outer = ~(left & right)
            start = None
            for k in range(len(points) + 1):
                if k < len(points) and outer[k]:
                    start = k if start is None else start
                elif start is not None:
                    if k - start >= 2:
                        polylines.append(points[start:k])
                    start = None
    edges = []
    for points in polylines:
        if len(points) < 2:
            continue
        mid = 0.5 * (points[:-1, :2] + points[1:, :2])
        step = np.diff(points[:, :2], axis=0)
        to_lane = lane_tree.data[lane_tree.query(mid)[1]] - mid
        side = step[:, 0] * to_lane[:, 1] - step[:, 1] * to_lane[:, 0]
        if np.sum(np.sign(side) * np.hypot(step[:, 0], step[:, 1])) < 0:
            points = points[::-1]
        idx = simplify(points, tolerance)
        x, y, z = (points[idx, k].astype(np.float32) for k in range(3))
        edges.append(Polyline(x, y, z, polyline_headings(x, y)))
    return edges
