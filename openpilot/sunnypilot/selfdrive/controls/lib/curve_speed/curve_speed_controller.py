"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math
import numpy as np

from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.realtime import DT_MDL

MAX_LAT_ACCEL = 2.8  # m/s^2 target lateral acceleration limit to ride at
RIDE_LAT_ACCEL_MIN = 1.2  # m/s^2 minimum predicted lat accel to engage active limit-riding
LOOKAHEAD_TIME = 6.0  # s lookahead window for the predicted trajectory
MIN_SPEED = 1.0  # m/s minimum speed for curvature computation
MIN_RIDE_SPEED = 5.0  # m/s minimum current speed to allow positive curve-riding offset
STOP_SPEED_THRESHOLD = 3.0  # m/s if model predicts slowing below this, never boost
E2E_BRAKE_OVERRIDE_THRESHOLD = -0.8  # m/s^2 if e2e brakes harder than this, never boost
MIN_CURVATURE = 1e-5  # 1/m below this is treated as straight
TRACKING_TAU = 1.0  # s proportional tracking time constant at/near the curve
MAX_DECEL = -1.5  # m/s^2 maximum deceleration commanded for curves
MAX_RIDE_ACCEL = 0.5  # m/s^2 maximum acceleration allowed when riding back up to the limit
MAX_JERK = 1.0  # m/s^3 slew limit on the curve acceleration target


def _median_filter_3(values: list[float]) -> list[float]:
  n = len(values)
  if n < 3:
    return values
  out = [values[0]]
  for i in range(1, n - 1):
    a, b, c = values[i - 1], values[i], values[i + 1]
    if a > b:
      a, b = b, a
    if b > c:
      b = c if a <= c else a
    out.append(b)
  out.append(values[-1])
  return out


class CurveSpeedSP:
  """
  Curve speed controller that rides curves at MAX_LAT_ACCEL (2.8 m/s^2,
  roll-compensated) instead of applying a fixed forced deceleration.

  For each lookahead point in the model's predicted trajectory, path curvature
  is kappa = yaw_rate / v (median-filtered across 3 points to reject far-horizon
  noise) and the speed that produces MAX_LAT_ACCEL is:
    v_limit = sqrt(max(0, MAX_LAT_ACCEL + sign(kappa) * g * roll) / |kappa|)

  Using cumulative path arc length s along (x, y), the required longitudinal
  acceleration to arrive at each point at v_limit is:
    a_req = (v_limit^2 - v_0^2) / (2 * max(s, v_0 * TRACKING_TAU))

  When actively cornering and e2e is not stopping or braking hard, CurveSpeedSP
  can lift a timid e2e desiredAcceleration up to a_curve (capped by MAX_RIDE_ACCEL,
  and still bounded by cruise and MPC lead-car safety in LongitudinalPlanner) so
  the car holds 2.8 m/s^2 through sustained curves instead of bleeding speed.
  """

  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.accel_offset = 0.0
    self.v_target = math.inf
    self.a_curve = math.inf
    self._a_curve_filtered: float | None = None

  def reset(self) -> None:
    self.accel_offset = 0.0
    self.v_target = math.inf
    self.a_curve = math.inf
    self._a_curve_filtered = None

  def _compute_curve_accel_limit(self, model, roll: float) -> tuple[float, float, float, float]:
    times = model.position.t
    velocities = model.velocity.x
    yaw_rates = model.orientationRate.z
    if len(times) == 0 or len(velocities) == 0 or len(yaw_rates) == 0:
      return math.inf, math.inf, 0.0, 0.0

    v_now = float(velocities[0])
    if v_now < MIN_SPEED:
      return math.inf, math.inf, 0.0, v_now

    positions_x = getattr(model.position, "x", ())
    positions_y = getattr(model.position, "y", ())
    has_xy = len(positions_x) == len(times) and len(positions_y) == len(times)
    has_x = len(positions_x) == len(times)

    # Collect lookahead points and cumulative arc length along the predicted path
    pts_s: list[float] = []
    pts_kappa: list[float] = []
    min_pred_v = v_now
    cum_s = 0.0
    prev_t = float(times[0])
    prev_x = float(positions_x[0]) if has_x else 0.0
    prev_y = float(positions_y[0]) if has_xy else 0.0

    for i, (t, v, yaw_rate) in enumerate(zip(times, velocities, yaw_rates, strict=False)):
      t_f = float(t)
      if t_f >= LOOKAHEAD_TIME:
        break
      v_f = float(v)
      if v_f < min_pred_v:
        min_pred_v = v_f

      if i > 0:
        if has_xy:
          x_f, y_f = float(positions_x[i]), float(positions_y[i])
          cum_s += math.hypot(x_f - prev_x, y_f - prev_y)
          prev_x, prev_y = x_f, y_f
        elif has_x:
          x_f = float(positions_x[i])
          cum_s += abs(x_f - prev_x)
          prev_x = x_f
        else:
          cum_s += max(0.0, t_f - prev_t) * max(v_f, 0.0)
        prev_t = t_f

      if v_f < MIN_SPEED:
        continue

      pts_s.append(cum_s)
      pts_kappa.append(float(yaw_rate) / v_f)

    if not pts_kappa:
      return math.inf, math.inf, 0.0, min_pred_v

    # 3-point median filter rejects single-point far-horizon curvature spikes without lag
    filtered_kappas = _median_filter_3(pts_kappa)

    roll_lat_accel = ACCELERATION_DUE_TO_GRAVITY * roll
    min_dist = v_now * TRACKING_TAU

    a_curve = math.inf
    v_limit_min = math.inf
    max_pred_lat_accel = 0.0

    for s, kappa in zip(pts_s, filtered_kappas, strict=True):
      abs_kappa = abs(kappa)
      if abs_kappa < MIN_CURVATURE:
        continue

      # Roll-compensated lateral acceleration felt at current speed
      felt_lat_accel = abs(v_now * v_now * kappa - roll_lat_accel)
      if felt_lat_accel > max_pred_lat_accel:
        max_pred_lat_accel = felt_lat_accel

      # Roll-compensated lateral acceleration budget in the direction of the turn
      lat_accel_budget = MAX_LAT_ACCEL + (roll_lat_accel if kappa > 0.0 else -roll_lat_accel)
      v_limit = math.sqrt(max(0.0, lat_accel_budget) / abs_kappa)
      if v_limit < v_limit_min:
        v_limit_min = v_limit

      d_eff = max(s, min_dist)
      a_req = (v_limit * v_limit - v_now * v_now) / (2.0 * d_eff)
      if a_req < a_curve:
        a_curve = a_req

    return v_limit_min, a_curve, max_pred_lat_accel, min_pred_v

  def update(self, model, roll: float) -> float:
    if model is None:
      self.reset()
      return 0.0

    v_target, a_curve, max_pred_lat_accel, min_pred_v = self._compute_curve_accel_limit(model, roll)
    self.v_target = v_target
    self.a_curve = a_curve

    desired_accel = float(model.action.desiredAcceleration)
    should_stop = bool(getattr(model.action, "shouldStop", False))
    v_now = float(model.velocity.x[0]) if len(model.velocity.x) > 0 else 0.0

    can_ride = (
      math.isfinite(a_curve)
      and max_pred_lat_accel >= RIDE_LAT_ACCEL_MIN
      and not should_stop
      and v_now >= MIN_RIDE_SPEED
      and min_pred_v >= STOP_SPEED_THRESHOLD
      and desired_accel >= E2E_BRAKE_OVERRIDE_THRESHOLD
    )

    if can_ride:
      a_target = float(np.clip(a_curve, MAX_DECEL, MAX_RIDE_ACCEL))
      active = True
    elif math.isfinite(a_curve) and a_curve < desired_accel:
      a_target = max(a_curve, MAX_DECEL)
      active = True
    else:
      a_target = desired_accel
      active = False

    max_step = MAX_JERK * self.dt
    if active:
      if self._a_curve_filtered is None:
        self._a_curve_filtered = desired_accel
      self._a_curve_filtered = float(np.clip(a_target, self._a_curve_filtered - max_step, self._a_curve_filtered + max_step))
      self.accel_offset = self._a_curve_filtered - desired_accel
    elif self._a_curve_filtered is not None:
      # Smoothly release back to e2e desired_accel when exiting the curve
      self._a_curve_filtered = float(np.clip(desired_accel, self._a_curve_filtered - max_step, self._a_curve_filtered + max_step))
      self.accel_offset = self._a_curve_filtered - desired_accel
      if abs(self.accel_offset) < 1e-4:
        self._a_curve_filtered = None
        self.accel_offset = 0.0
    else:
      self.accel_offset = 0.0

    return self.accel_offset
