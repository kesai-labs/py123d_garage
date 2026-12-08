# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Tracks a policy's trajectory with model predictive control, on the measured pedal and steering gains of the ego."""

from __future__ import annotations

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
from numba import njit

from py123d_garage.carla_help.vehicle_gains import PEDAL_GAINS

MODEL_STEP_S = 0.1
HORIZON_S = 2.0
ACCELERATION_LIMITS_MPS2 = (-6.0, 2.5)
# Cost weights: distance to the trajectory's path and speed error against lateral acceleration and the size and the
# change of the controls.
PATH_WEIGHT = 4.0
SPEED_WEIGHT = 0.5
LATERAL_ACCELERATION_WEIGHT = 0.01
CURVATURE_WEIGHT, CURVATURE_CHANGE_WEIGHT = 1.0, 40.0
ACCELERATION_WEIGHT, ACCELERATION_CHANGE_WEIGHT = 0.02, 0.2
SOLVER_ITERATIONS = 4
# A trajectory that ends this close to the ego asks to stand.
STANDING_TRAJECTORY_M = 0.5
STANDING_SPEED_MPS = 0.5
# How fast the gap between the planned and the driven acceleration is learned, and how large it may get.
ACCELERATION_BIAS_RATE = 0.05
ACCELERATION_BIAS_LIMIT_MPS2 = 2.0
# The shortest distance ahead that steering by lookahead aims at.
MIN_LOOKAHEAD_M = 4.0

_PATH_SCALE, _SPEED_SCALE = np.sqrt(PATH_WEIGHT), np.sqrt(SPEED_WEIGHT)
_LATERAL_ACCELERATION_SCALE = np.sqrt(LATERAL_ACCELERATION_WEIGHT)
_CURVATURE_SCALE, _CURVATURE_CHANGE_SCALE = np.sqrt(CURVATURE_WEIGHT), np.sqrt(CURVATURE_CHANGE_WEIGHT)
_ACCELERATION_SCALE, _ACCELERATION_CHANGE_SCALE = np.sqrt(ACCELERATION_WEIGHT), np.sqrt(ACCELERATION_CHANGE_WEIGHT)
_JACOBIAN_STEP = 1e-4


@njit(cache=True)
def _residuals(
    controls: npt.NDArray[np.float64],
    speed: float,
    path: npt.NDArray[np.float64],
    reference_speeds: npt.NDArray[np.float64],
    applied: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Rolls the kinematic bicycle out over the horizon and lists what the plan costs.

    Args:
        controls: curvature and acceleration of every model step, shape (steps, 2).
        speed: current forward speed in m/s.
        path: the trajectory's path in the current rear-axle frame, shape (points, 2); its last piece runs on.
        reference_speeds: the speed to hold at every model step.
        applied: the curvature and acceleration of the last tick.

    Returns:
        the weighted residuals: per step the signed distance to the path, the speed error, the lateral acceleration,
        and the size and the change of both controls.
    """
    num_steps = len(controls)
    residuals = np.empty(7 * num_steps)
    x, y, heading = 0.0, 0.0, 0.0
    last_curvature, last_acceleration = applied[0], applied[1]
    for step in range(num_steps):
        curvature, acceleration = controls[step, 0], controls[step, 1]
        lateral_acceleration = speed * speed * curvature
        x += speed * np.cos(heading) * MODEL_STEP_S
        y += speed * np.sin(heading) * MODEL_STEP_S
        heading += speed * curvature * MODEL_STEP_S
        speed = max(speed + acceleration * MODEL_STEP_S, 0.0)

        # signed distance to the nearest piece of the path
        nearest_squared, path_error = np.inf, 0.0
        for piece in range(len(path) - 1):
            direction_x, direction_y = path[piece + 1, 0] - path[piece, 0], path[piece + 1, 1] - path[piece, 1]
            offset_x, offset_y = x - path[piece, 0], y - path[piece, 1]
            along = (offset_x * direction_x + offset_y * direction_y) / (direction_x**2 + direction_y**2)
            along = max(along, 0.0)
            if piece < len(path) - 2:
                along = min(along, 1.0)
            to_piece_x, to_piece_y = offset_x - along * direction_x, offset_y - along * direction_y
            squared = to_piece_x**2 + to_piece_y**2
            if squared < nearest_squared:
                nearest_squared = squared
                side = direction_x * to_piece_y - direction_y * to_piece_x
                path_error = np.sqrt(squared) if side >= 0.0 else -np.sqrt(squared)

        residuals[step] = _PATH_SCALE * path_error
        residuals[num_steps + step] = _SPEED_SCALE * (speed - reference_speeds[step])
        residuals[2 * num_steps + step] = _LATERAL_ACCELERATION_SCALE * lateral_acceleration
        residuals[3 * num_steps + step] = _CURVATURE_SCALE * curvature
        residuals[4 * num_steps + step] = _CURVATURE_CHANGE_SCALE * (curvature - last_curvature)
        residuals[5 * num_steps + step] = _ACCELERATION_SCALE * acceleration
        residuals[6 * num_steps + step] = _ACCELERATION_CHANGE_SCALE * (acceleration - last_acceleration)
        last_curvature, last_acceleration = curvature, acceleration
    return residuals


@njit(cache=True)
def _solve(
    controls: npt.NDArray[np.float64],
    lower: npt.NDArray[np.float64],
    upper: npt.NDArray[np.float64],
    speed: float,
    path: npt.NDArray[np.float64],
    reference_speeds: npt.NDArray[np.float64],
    applied: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Minimizes the squared residuals within the control limits, by damped Gauss-Newton steps that are clipped to the
    limits and kept only when they lower the cost.

    Args:
        controls: the plan to start from, shape (steps, 2).
        lower: lowest curvature and acceleration.
        upper: highest curvature and acceleration.
        speed: current forward speed in m/s.
        path: the trajectory's path, shape (points, 2).
        reference_speeds: the speed to hold at every model step.
        applied: the curvature and acceleration of the last tick.

    Returns:
        the plan, shape (steps, 2).
    """
    num_steps = len(controls)
    num_variables = 2 * num_steps
    variables = np.empty(num_variables)
    lower_bounds, upper_bounds = np.empty(num_variables), np.empty(num_variables)
    for step in range(num_steps):
        for control in range(2):
            lower_bounds[2 * step + control], upper_bounds[2 * step + control] = lower[control], upper[control]
            variables[2 * step + control] = min(max(controls[step, control], lower[control]), upper[control])
    residuals = _residuals(variables.reshape(num_steps, 2), speed, path, reference_speeds, applied)
    cost = residuals @ residuals
    jacobian = np.empty((len(residuals), num_variables))
    damping = 1e-3
    for _ in range(SOLVER_ITERATIONS):
        for variable in range(num_variables):
            nudged = variables.copy()
            nudged[variable] += _JACOBIAN_STEP
            jacobian[:, variable] = (
                _residuals(nudged.reshape(num_steps, 2), speed, path, reference_speeds, applied) - residuals
            ) / _JACOBIAN_STEP
        gradient = jacobian.T @ residuals
        normal_matrix = jacobian.T @ jacobian
        # A control at its limit that the cost pushes further out stays there.
        for variable in range(num_variables):
            at_lower = variables[variable] <= lower_bounds[variable] and gradient[variable] > 0.0
            at_upper = variables[variable] >= upper_bounds[variable] and gradient[variable] < 0.0
            if at_lower or at_upper:
                normal_matrix[variable, :] = 0.0
                normal_matrix[:, variable] = 0.0
                normal_matrix[variable, variable] = 1.0
                gradient[variable] = 0.0
        improved = False
        for _ in range(6):
            damped = normal_matrix.copy()
            for variable in range(num_variables):
                damped[variable, variable] += damping * (normal_matrix[variable, variable] + 1e-9)
            candidate = np.minimum(
                np.maximum(variables - np.linalg.solve(damped, gradient), lower_bounds),
                upper_bounds,
            )
            candidate_residuals = _residuals(candidate.reshape(num_steps, 2), speed, path, reference_speeds, applied)
            candidate_cost = candidate_residuals @ candidate_residuals
            if candidate_cost < cost:
                improved = cost - candidate_cost > 1e-8 * cost
                variables, residuals, cost = candidate, candidate_residuals, candidate_cost
                damping = max(damping / 3.0, 1e-6)
                break
            damping *= 4.0
        if not improved:
            break
    return variables.reshape(num_steps, 2)


class TrajectoryMpc:
    """
    Model predictive control of one vehicle. The model is a kinematic bicycle driven by curvature and acceleration.
    It follows the path through the trajectory's poses sideways, and along the path the speed their spacing implies,
    so a pose that lies a little ahead or behind does not turn into throttle. The vehicle's measured gains turn the
    first planned curvature and acceleration into steer, throttle and brake.
    """

    def __init__(
        self,
        ego_blueprint: str,
        trajectory_offsets_us: list[int],
        tick_s: float,
        steering_lookahead_s: float = 0.0,
    ) -> None:
        """
        Looks up the vehicle's gains and lays out the horizon.

        Args:
            ego_blueprint: blueprint of the ego vehicle.
            trajectory_offsets_us: times of the policy's trajectory poses after the current tick.
            tick_s: time between two calls of step.
            steering_lookahead_s: steers at the trajectory's point this many seconds of the current speed ahead, by
                pure pursuit, instead of by the planned curvature; 0 steers by the planned curvature.
        """
        if ego_blueprint not in PEDAL_GAINS:
            raise ValueError(f"no pedal gains for ego blueprint {ego_blueprint}; known: {sorted(PEDAL_GAINS)}")
        (
            self._gears,
            _,
            self._max_engine_braking,
            self._brake_per_mps2,
            self._curvature_per_steer_rest,
            self._curvature_per_steer_speed,
            _,
        ) = PEDAL_GAINS[ego_blueprint]
        self._tick_s = tick_s
        self._steering_lookahead_s = steering_lookahead_s
        self._trajectory_times_s = np.concatenate([[0.0], np.array(trajectory_offsets_us) / 1e6])
        num_steps = round(min(HORIZON_S, self._trajectory_times_s[-1]) / MODEL_STEP_S)
        self._model_times_s = MODEL_STEP_S * np.arange(1, num_steps + 1)
        self._controls = np.zeros((num_steps, 2))
        self._engaged_gear = 1
        self._acceleration_bias = 0.0
        self._last_speed: float | None = None
        self._last_acceleration = 0.0

    def step(
        self,
        trajectory_xy: jt.Float64[npt.NDArray[np.float64], "num_poses 2"],
        speed: float,
        gear: int,
    ) -> tuple[float, float, float]:
        """
        Plans over the horizon and returns the controls of this tick.

        Args:
            trajectory_xy: the policy's future rear-axle positions in the current rear-axle frame (x ahead, y left).
            speed: current forward speed in m/s.
            gear: the gear the vehicle reports.

        Returns:
            (steer, throttle, brake) in their CARLA ranges.
        """
        speed = max(speed, 0.0)
        if self._last_speed is not None:
            # The vehicle answers the pedals a little off the measured gains, and roads slope.
            driven_acceleration = (speed - self._last_speed) / self._tick_s
            self._acceleration_bias = float(
                np.clip(
                    self._acceleration_bias
                    + ACCELERATION_BIAS_RATE
                    * (driven_acceleration - self._last_acceleration - self._acceleration_bias),
                    -ACCELERATION_BIAS_LIMIT_MPS2,
                    ACCELERATION_BIAS_LIMIT_MPS2,
                ),
            )
        self._last_speed = speed
        if np.linalg.norm(trajectory_xy[-1]) < STANDING_TRAJECTORY_M and speed < STANDING_SPEED_MPS:
            self._controls[:] = 0.0
            self._last_speed = None
            return 0.0, 0.0, 1.0

        points = np.concatenate([[[0.0, 0.0]], trajectory_xy])
        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        reference_speeds = np.interp(
            self._model_times_s,
            0.5 * (self._trajectory_times_s[1:] + self._trajectory_times_s[:-1]),
            segment_lengths / np.diff(self._trajectory_times_s),
        )
        # A pose that stays where the pose before it is adds no piece to the path.
        path = points[np.concatenate([[True], segment_lengths > 1e-3])]
        if len(path) == 1:
            path = np.array([[0.0, 0.0], [1.0, 0.0]])
        # The path ends where the vehicle cannot get within the horizon; its last piece runs on anyway.
        horizon_s = self._model_times_s[-1]
        reach_m = speed * horizon_s + 0.5 * ACCELERATION_LIMITS_MPS2[1] * horizon_s**2
        arc_m = np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))
        path = path[: int(np.searchsorted(arc_m, reach_m)) + 2]

        curvature_per_steer = self._curvature_per_steer_rest + self._curvature_per_steer_speed * speed
        lower = np.array([-curvature_per_steer, ACCELERATION_LIMITS_MPS2[0]])
        upper = np.array([curvature_per_steer, ACCELERATION_LIMITS_MPS2[1]])
        self._controls = _solve(
            self._controls,
            lower,
            upper,
            speed,
            np.ascontiguousarray(path),
            reference_speeds,
            self._controls[0].copy(),
        )
        curvature, acceleration = self._controls[0]
        if self._steering_lookahead_s > 0.0:
            curvature = self._pursuit_curvature(trajectory_xy, speed, float(curvature))
            curvature = float(np.clip(curvature, lower[0], upper[0]))
        self._last_acceleration = float(acceleration)
        acceleration -= self._acceleration_bias

        # The model's curvature is positive to the left; CARLA steers right for positive values.
        steer = float(np.clip(-curvature / curvature_per_steer, -1.0, 1.0))
        if gear > 0:
            self._engaged_gear = gear
        gear_speeds, holding_throttles, accelerations_per_throttle = self._gears[
            min(self._engaged_gear, len(self._gears)) - 1
        ]
        acceleration_per_throttle = float(np.interp(speed, gear_speeds, accelerations_per_throttle))
        holding_throttle = float(np.interp(speed, gear_speeds, holding_throttles))
        engine_braking = min(holding_throttle * acceleration_per_throttle, self._max_engine_braking)
        throttle = float(np.clip(holding_throttle + acceleration / acceleration_per_throttle, 0.0, 1.0))
        brake = float(np.clip(self._brake_per_mps2 * (-acceleration - engine_braking), 0.0, 1.0))
        if brake > 0.0:
            throttle = 0.0
        return steer, throttle, brake

    def _pursuit_curvature(
        self,
        trajectory_xy: jt.Float64[npt.NDArray[np.float64], "num_poses 2"],
        speed: float,
        planned_curvature: float,
    ) -> float:
        """
        The curvature of the circle from the rear axle through the trajectory's point at the lookahead distance.

        Args:
            trajectory_xy: the policy's future rear-axle positions in the current rear-axle frame.
            speed: current forward speed in m/s.
            planned_curvature: the model predictive control's curvature, kept when the trajectory is shorter than the
                lookahead distance.

        Returns:
            the curvature in 1/m, positive to the left.
        """
        points = np.concatenate([[[0.0, 0.0]], trajectory_xy])
        arc_m = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        lookahead_m = max(speed * self._steering_lookahead_s, MIN_LOOKAHEAD_M)
        if arc_m[-1] < lookahead_m:
            return planned_curvature
        x = float(np.interp(lookahead_m, arc_m, points[:, 0]))
        y = float(np.interp(lookahead_m, arc_m, points[:, 1]))
        return 2.0 * y / (x * x + y * y)
