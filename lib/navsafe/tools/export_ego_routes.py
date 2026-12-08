# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Writes ego_routes.npz: for every NavSafe scenario, the route its full nuPlan log drove from the scenario's start on."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pyarrow as pa
from py123d.api.scene.arrow.utils.route_utils import read_route_position

# A scenario ends where its 20 s of log end; the route goes on this far, for the target points of the last plans.
ROUTE_PAST_SCENARIO_END_M = 150.0


def main() -> None:
    navsafe_data_root = Path(sys.argv[1])
    nuplan_test_logs_dir = Path(sys.argv[2])
    routes_xy: dict[str, jt.Float64[npt.NDArray[np.float64], "num_vertices 2"]] = {}
    for bundle_dir in sorted(path for path in (navsafe_data_root / "full_test").iterdir() if path.is_dir()):
        token = bundle_dir.name
        log_dir = nuplan_test_logs_dir / json.loads((bundle_dir / "manifest.json").read_text())["log"]
        scenario_ego_file = bundle_dir / "arrow" / "logs" / "nuplan_test" / token / "ego_state_se3.arrow"
        scenario_times_us = (
            pa.ipc.open_file(pa.memory_map(str(scenario_ego_file))).read_all()["ego_state_se3.timestamp_us"].to_numpy()
        )
        log_times_us = (
            pa.ipc.open_file(pa.memory_map(str(log_dir / "ego_state_se3.arrow")))
            .read_all()["ego_state_se3.timestamp_us"]
            .to_numpy()
        )
        first_row, last_row = np.searchsorted(log_times_us, scenario_times_us[[0, -1]])
        assert log_times_us[first_row] == scenario_times_us[0], f"{token} does not start on a frame of {log_dir.name}"
        assert log_times_us[last_row] == scenario_times_us[-1], f"{token} does not end on a frame of {log_dir.name}"

        route = read_route_position(log_dir)
        assert route is not None, f"{log_dir} has no route_position.arrow"
        route_metadata, progress_m, _ = route
        # The log's last vertex lies less than one resolution step after the one before it, so it is left out.
        first_vertex = int(progress_m[first_row] // route_metadata.resolution_m)
        last_vertex = min(
            int((progress_m[last_row] + ROUTE_PAST_SCENARIO_END_M) // route_metadata.resolution_m),
            len(route_metadata.polyline_x) - 2,
        )
        assert route_metadata.resolution_m == 1.0, f"{log_dir.name} has its route every {route_metadata.resolution_m} m"
        routes_xy[token] = route_metadata.polyline_xyz[first_vertex : last_vertex + 1, :2]
    np.savez_compressed("lib/navsafe/tools/ego_routes.npz", **routes_xy)


if __name__ == "__main__":
    main()
