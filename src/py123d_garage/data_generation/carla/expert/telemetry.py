# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Counts, shares and timings of the expert and its traffic: a log line per period, a summary and an optional trace."""

from __future__ import annotations

import json
import logging
import math
import pathlib
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import contextmanager

import numpy as np

from py123d_garage.data_generation.carla.expert.constants import (
    MAX_STOPPED_SECONDS,
    OBS_NORM_LENGTH,
    OBS_NORM_SPEED,
    OBS_NORM_XY,
    PARTNER_FEATURES,
    PARTNER_SLOTS,
    TRAFFIC_FEATURES,
    TRAFFIC_SLOTS,
)

LOG = logging.getLogger(__name__)

STANDING_SPEED_MPS = 0.3
# An agent heading more than this off its lane's direction counts as driving against the lane.
WRONG_WAY_RAD = math.radians(120.0)
TRACE_PERIOD_S = 1.0
# Observation row columns of the agent's own lane: signed distance (normalised) and heading error over pi.
ROW_LANE_DISTANCE, ROW_LANE_ERROR = 6, 7
# The trace lists what the ego observes within this distance.
EGO_VIEW_M = 25.0


def ego_view(row: np.ndarray) -> dict:
    """
    What the ego's observation row holds near it: partners within EGO_VIEW_M (ahead and left in metres, speed,
    stopped seconds) and its traffic controls (ahead and left of the stop line's centre, type, state).
    """
    partners = row[38:478].reshape(PARTNER_SLOTS, PARTNER_FEATURES)[: int(row[1512])]
    near = [
        {
            "ahead": round(float(p[0] * OBS_NORM_XY), 1),
            "left": round(float(p[1] * OBS_NORM_XY), 1),
            "length": round(float(p[3] * OBS_NORM_LENGTH), 1),
            "speed": round(float(p[7] * OBS_NORM_SPEED), 1),
            "stopped_s": round(float(p[8] * MAX_STOPPED_SECONDS), 1),
        }
        for p in partners
        if math.hypot(p[0], p[1]) * OBS_NORM_XY <= EGO_VIEW_M
    ]
    controls = row[1478:1510].reshape(TRAFFIC_SLOTS, TRAFFIC_FEATURES)[: int(row[1513])]
    return {
        "partners": near,
        "controls": [
            {
                "ahead": round(float(c[0] + c[2]) / 2 * OBS_NORM_XY, 1),
                "left": round(float(c[1] + c[3]) / 2 * OBS_NORM_XY, 1),
                "type": int(c[6]),
                "state": int(c[7]),
            }
            for c in controls
        ],
        "lanes": int(row[1510]),
        "edges": int(row[1511]),
    }


class ExpertTelemetry:
    """
    What the expert's world does, measured every tick.

    Every `period_s` of simulated time it logs one line: traffic agents and their shares of time standing, against
    the lane direction and off road, pedestrians, the ego, spawns and despawns by reason, and the wall time of every
    section of a tick. `close()` returns the same numbers over the whole route. With a trace directory it also writes
    one JSON line per second with every agent's state (`trace.jsonl`) and the summary (`summary.json`).
    """

    def __init__(self, period_s: float, trace_dir: str):
        self.period_s = period_s
        self.events: Counter = Counter()
        self.seconds: defaultdict = defaultdict(float)
        self.totals: Counter = Counter()
        self.by_behavior: defaultdict = defaultdict(Counter)
        # per actor: the last lane outside a junction (None inside one)
        self.approach: dict[int, int | None] = {}
        self.ticks = 0
        self.next_log_s = period_s
        self.next_trace_s = 0.0
        self.window = (Counter(), Counter(), defaultdict(float), 0)
        self.trace = None
        self.trace_dir = pathlib.Path(trace_dir) if trace_dir else None
        if self.trace_dir is not None:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            self.trace = (self.trace_dir / "trace.jsonl").open("w")

    def count(self, event: str, number: int = 1):
        """One more occurrence of an event (a spawn, a despawn by reason, a refused crossing)."""
        self.events[event] += number

    @contextmanager
    def timed(self, section: str):
        """Wall time of one section of a tick."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[section] += time.perf_counter() - start

    def tick(
        self,
        time_s: float,
        drivers: list,
        behaviors: list[str],
        rows: np.ndarray,
        ego_row: np.ndarray,
        walker_speeds: np.ndarray,
        walker_states: Callable[[], list[dict]] | None = None,
    ):
        """
        Adds one tick: the ego (drivers[0]), the traffic agents with their behaviour names and observation rows, the
        ego's full observation row, and the pedestrians (their speeds, and a call that lists their states for the
        trace).
        """
        self.ticks += 1
        speed = np.array(
            [abs(d.v) if d.kinematic else abs(d.last_state[6]) for d in drivers],
        )
        lane = np.array([d.current_lane for d in drivers])
        error = rows[:, ROW_LANE_ERROR] * math.pi
        standing = speed < STANDING_SPEED_MPS
        wrong_way = (lane >= 0) & (np.abs(error) > WRONG_WAY_RAD)
        off_road = lane < 0
        traffic = slice(1, None)
        self.totals.update(
            agent_ticks=len(drivers) - 1,
            agent_standing=int(standing[traffic].sum()),
            agent_wrong_way=int(wrong_way[traffic].sum()),
            agent_off_road=int(off_road[traffic].sum()),
            agent_speed=float(speed[traffic].sum()),
            ego_ticks=1,
            ego_standing=int(standing[0]),
            ego_speed=float(speed[0]),
            walker_ticks=len(walker_speeds),
            walker_moving=int((walker_speeds >= STANDING_SPEED_MPS).sum()),
        )
        for i, driver in enumerate(drivers):
            if lane[i] < 0 or not driver.route_lanes:
                continue
            who = "ego" if i == 0 else "agent"
            on_route = int(lane[i]) in driver.route_lanes
            self.totals[f"{who}_route_ticks"] += 1
            self.totals[f"{who}_on_route"] += on_route
            in_junction = driver.road.lanes[int(lane[i])].is_junction
            if in_junction:
                self.totals[f"{who}_junction_ticks"] += 1
                self.totals[f"{who}_junction_on_route"] += on_route
            # entering a junction: was the lane the agent came from on its route?
            approach = self.approach.get(driver.actor_id)
            if in_junction and approach is not None:
                self.totals[f"{who}_junction_entries"] += 1
                self.totals[f"{who}_entries_from_route_lane"] += approach in driver.route_lanes
            self.approach[driver.actor_id] = None if in_junction else int(lane[i])
        for i, name in enumerate(behaviors, start=1):
            self.by_behavior[name].update(
                ticks=1,
                standing=int(standing[i]),
                wrong_way=int(wrong_way[i]),
                speed=float(speed[i]),
            )
        if self.trace is not None and time_s >= self.next_trace_s:
            self.next_trace_s = time_s + TRACE_PERIOD_S
            self._trace(time_s, drivers, behaviors, rows, ego_row, speed, walker_states() if walker_states else [])
        if time_s >= self.next_log_s:
            self.next_log_s = time_s + self.period_s
            self._log(time_s, drivers[0])

    def _trace(self, time_s, drivers, behaviors, rows, ego_row, speed, walkers):
        agents = [
            {
                "id": int(d.actor_id),
                "behavior": name,
                "x": round(float(d.last_state[0]), 2),
                "y": round(float(d.last_state[1]), 2),
                "heading": round(float(d.last_state[3]), 3),
                "speed": round(float(v), 2),
                "lane": int(d.current_lane),
                "lane_distance": round(float(row[ROW_LANE_DISTANCE]), 3),
                "lane_error": round(float(row[ROW_LANE_ERROR]) * math.pi, 3),
                "stopped_s": round(float(d.seconds_stopped), 1),
                "goals_left": d.goals_left(),
                "action": [round(float(a), 3) for a in d.last_action],
            }
            for d, name, row, v in zip(
                drivers,
                ["ego", *behaviors],
                rows,
                speed,
                strict=True,
            )
        ]
        self.trace.write(
            json.dumps(
                {
                    "t": round(time_s, 2),
                    "events": dict(self.events),
                    "ego_view": ego_view(ego_row),
                    "agents": agents,
                    "walkers": walkers,
                },
            )
            + "\n",
        )

    def _shares(
        self,
        totals: Counter,
        events: Counter,
        seconds: dict,
        ticks: int,
    ) -> dict:
        agents, walkers, ego = (max(totals[k], 1) for k in ("agent_ticks", "walker_ticks", "ego_ticks"))
        return {
            "agents": totals["agent_ticks"] / max(ticks, 1),
            "agents_standing": totals["agent_standing"] / agents,
            "agents_wrong_way": totals["agent_wrong_way"] / agents,
            "agents_off_road": totals["agent_off_road"] / agents,
            "agents_speed_mps": totals["agent_speed"] / agents,
            "walkers": totals["walker_ticks"] / max(ticks, 1),
            "walkers_moving": totals["walker_moving"] / walkers,
            "ego_standing": totals["ego_standing"] / ego,
            "ego_speed_mps": totals["ego_speed"] / ego,
            "agents_on_route": totals["agent_on_route"] / max(totals["agent_route_ticks"], 1),
            "agents_junction_on_route": totals["agent_junction_on_route"] / max(totals["agent_junction_ticks"], 1),
            "agents_entries_from_route_lane": totals["agent_entries_from_route_lane"]
            / max(totals["agent_junction_entries"], 1),
            "agents_junction_entries": totals["agent_junction_entries"],
            "ego_entries_from_route_lane": totals["ego_entries_from_route_lane"]
            / max(totals["ego_junction_entries"], 1),
            "ego_junction_entries": totals["ego_junction_entries"],
            "ego_on_route": totals["ego_on_route"] / max(totals["ego_route_ticks"], 1),
            "ego_junction_on_route": totals["ego_junction_on_route"] / max(totals["ego_junction_ticks"], 1),
            "events": dict(events),
            "tick_ms": {k: 1e3 * v / max(ticks, 1) for k, v in seconds.items()},
        }

    def _log(self, time_s: float, ego):
        totals, events, seconds, ticks = self.window
        now = self._shares(
            self.totals - totals,
            self.events - events,
            {k: v - seconds[k] for k, v in self.seconds.items()},
            self.ticks - ticks,
        )
        self.window = (
            Counter(self.totals),
            Counter(self.events),
            defaultdict(float, self.seconds),
            self.ticks,
        )
        tick_ms = now["tick_ms"]
        LOG.info(
            "t=%.0f s | agents %.0f (standing %.0f%%, wrong-way %.1f%%, off-road %.1f%%, %.1f m/s) | "
            "walkers %.0f (moving %.0f%%) | ego %.1f m/s, standing %.0f%%, lane %d, %d goals left | events %s | "
            "tick %.1f ms (%s)",
            time_s,
            now["agents"],
            100 * now["agents_standing"],
            100 * now["agents_wrong_way"],
            100 * now["agents_off_road"],
            now["agents_speed_mps"],
            now["walkers"],
            100 * now["walkers_moving"],
            now["ego_speed_mps"],
            100 * now["ego_standing"],
            ego.current_lane,
            ego.goals_left(),
            now["events"] or "none",
            sum(tick_ms.values()),
            ", ".join(f"{k} {v:.1f}" for k, v in tick_ms.items()),
        )

    def close(self) -> dict:
        """The numbers over the whole route; written to `summary.json` with a trace directory."""
        summary = self._shares(self.totals, self.events, self.seconds, self.ticks)
        summary["ticks"] = self.ticks
        summary["behaviors"] = {
            name: {
                "share_of_agents": c["ticks"] / max(self.totals["agent_ticks"], 1),
                "standing": c["standing"] / max(c["ticks"], 1),
                "wrong_way": c["wrong_way"] / max(c["ticks"], 1),
                "speed_mps": c["speed"] / max(c["ticks"], 1),
            }
            for name, c in self.by_behavior.items()
        }
        LOG.info(f"Route summary: {json.dumps(summary)}")
        if self.trace is not None:
            self.trace.close()
            self.trace = None
            (self.trace_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
