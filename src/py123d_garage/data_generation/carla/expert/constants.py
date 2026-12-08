# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Constants of the OpenGigaFlow simulator the policy was trained in: observation layout, norms and limits."""

from __future__ import annotations

EGO_FEATURES = 11

CONTEXT_FEATURES = 18 + 3 * 3  # reward coefficients, then three goals of (x, y, z)

PARTNER_FEATURES = 11

LANE_FEATURES = 10

BOUNDARY_FEATURES = 6

TRAFFIC_FEATURES = 8  # 6 continuous columns, then the type and the state as class indices

TRAFFIC_TYPES = 4

TRAFFIC_STATES = 5

PARTNER_SLOTS = 40

LANE_SLOTS = 70

BOUNDARY_SLOTS = 50

TRAFFIC_SLOTS = 4

JERK_LONG = (-15.0, -4.0, 0.0, 4.0)

JERK_LAT = (-4.0, 0.0, 4.0)

# Driver: CARLA state -> observation row -> policy -> jerk model -> pedals.
OBS_NORM_SPEED = 60.0

OBS_NORM_GOAL = 600.0

OBS_NORM_XY = 200.0

OBS_NORM_LENGTH = 10.0

OBS_NORM_WIDTH = 5.0

OBS_NORM_SEG_LENGTH = 10.0

OBS_NORM_SEG_WIDTH = 5.0

OBS_NORM_Z = 10.0

RANGE_ROAD_FRONT, RANGE_ROAD_BEHIND, RANGE_ROAD_SIDE = 200.0, 60.0, 50.0

RANGE_PARTNER = RANGE_TRAFFIC = 200.0

PERCEIVED_SIZE_MARGIN = 0.2

STEERING_LIMIT = 0.667

MAX_STEERING_ANGLE, MAX_STEERING_RATE = 0.55, 0.6

ACCEL_LONG_LIMIT, ACCEL_LAT_LIMIT = (-5.0, 2.5), (-4.0, 4.0)

MAX_BACKWARD_SPEED = -2.0

LANE_DISTANCE_NORM, LANE_CURVATURE_NORM, LANE_GRAPH_NORM = 4.0, 0.2, 500.0

MAX_STOPPED_SECONDS, STOPPED_SPEED = 60.0, 0.2

STANDSTILL_JERK_DEADBAND, STANDSTILL_SPEED = 1.5, 0.1

WHEELBASE_PER_LENGTH = 0.6

Z_BUFFER = 4.0

# A goal is reached within GOAL_RADIUS (the policy sees it as its first reward coefficient; training: 2 to 12 m).
# 3 m with goals before every junction makes an agent take the lane of its turn early.
GOAL_RADIUS, NUM_GOALS, ROUTE_MAX_LATERAL = 3.0, 3, 8.0

YELLOW_MIN_S, YELLOW_MAX_S = 2.0, 3.0

BASE_MAX_SPEED, MAX_SPEED, CONDITIONING_SPEED_SCALE = 20.0, 30.0, 2.0

VRU_SIZE_PAD, MIN_PARTNER_SIZE, PARTNER_MAX_ABS_DZ = 0.8, 0.1, 20.0

LIGHT_STATES = {"Red": 1, "Yellow": 2, "Green": 3, "Off": 4, "Unknown": 0}
