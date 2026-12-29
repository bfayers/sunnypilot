"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math
from types import SimpleNamespace

from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase

from openpilot.sunnypilot.selfdrive.controls.lib.curve_speed.curve_speed_controller import (
  CurveSpeedSP,
  MAX_DECEL,
  MAX_JERK,
  MAX_LAT_ACCEL,
  MAX_RIDE_ACCEL,
)


def _make_model(times, velocities, yaw_rates, desired_accel=0.0, positions_x=None, positions_y=None, should_stop=False):
  if positions_x is None:
    positions_x = [v * t for v, t in zip(velocities, times, strict=True)]
  if positions_y is None:
    positions_y = [0.0] * len(times)
  return SimpleNamespace(
    position=SimpleNamespace(t=times, x=positions_x, y=positions_y),
    velocity=SimpleNamespace(x=velocities),
    orientationRate=SimpleNamespace(z=yaw_rates),
    action=SimpleNamespace(desiredAcceleration=desired_accel, shouldStop=should_stop),
  )


class TestCurveSpeedSP(OpenpilotTestCase):
  def test_straight_road_returns_zero(self):
    cs = CurveSpeedSP(DT_MDL)
    times = [0.0, 1.0, 2.0, 4.0]
    model = _make_model(times, [20.0] * 4, [0.0] * 4, desired_accel=0.5)
    self.assertEqual(cs.update(model, 0.0), 0.0)

  def test_empty_or_standstill_returns_zero(self):
    cs = CurveSpeedSP(DT_MDL)
    self.assertEqual(cs.update(None, 0.0), 0.0)
    empty = _make_model([], [], [], desired_accel=0.0)
    self.assertEqual(cs.update(empty, 0.0), 0.0)
    standstill = _make_model([0.0, 1.0], [0.0, 0.0], [0.1, 0.1], desired_accel=0.5)
    self.assertEqual(cs.update(standstill, 0.0), 0.0)

  def test_rides_at_limit_holding_against_timid_e2e(self):
    # Constant curve where v = 20 m/s produces exactly MAX_LAT_ACCEL (2.8 m/s^2)
    cs = CurveSpeedSP(dt=1.0)
    v = 20.0
    kappa = MAX_LAT_ACCEL / (v * v)
    yaw_rate = v * kappa
    times = [0.0, 1.0, 2.0, 4.0]

    # When e2e wants to accelerate (+0.4), CurveSpeedSP caps net accel to 0.0 (offset = -0.4)
    model_accel = _make_model(times, [v] * 4, [yaw_rate] * 4, desired_accel=0.4)
    offset = cs.update(model_accel, 0.0)
    self.assertAlmostEqual(offset, -0.4, places=5)
    self.assertAlmostEqual(0.4 + offset, 0.0, places=5)

    # When e2e already holds speed (0.0), offset is 0.0
    cs.reset()
    model_hold = _make_model(times, [v] * 4, [yaw_rate] * 4, desired_accel=0.0)
    self.assertAlmostEqual(cs.update(model_hold, 0.0), 0.0, places=5)

    # When e2e is timid (-0.3) in a sustained curve, CurveSpeedSP lifts net accel to 0.0 (offset = +0.3)
    cs.reset()
    model_timid = _make_model(times, [v] * 4, [yaw_rate] * 4, desired_accel=-0.3)
    offset = cs.update(model_timid, 0.0)
    self.assertAlmostEqual(offset, 0.3, places=5)
    self.assertAlmostEqual(-0.3 + offset, 0.0, places=5)

  def test_no_phantom_braking_when_desired_accel_dips(self):
    # Even with small dt (DT_MDL), once riding at a_curve_filtered == 0.0,
    # a sudden dip in desired_accel must NOT inject laggy braking.
    cs = CurveSpeedSP(dt=DT_MDL)
    v = 20.0
    kappa = MAX_LAT_ACCEL / (v * v)
    yaw_rate = v * kappa
    times = [0.0, 1.0, 2.0, 4.0]

    # Settle at a_curve_filtered == 0.0 while e2e wants +0.5
    for _ in range(20):
      model_pos = _make_model(times, [v] * 4, [yaw_rate] * 4, desired_accel=0.5)
      offset = cs.update(model_pos, 0.0)
    self.assertAlmostEqual(0.5 + offset, 0.0, places=5)

    # Sudden dip in e2e desired_accel to -0.2: net accel must stay 0.0 immediately
    model_dip = _make_model(times, [v] * 4, [yaw_rate] * 4, desired_accel=-0.2)
    offset_after_dip = cs.update(model_dip, 0.0)
    self.assertAlmostEqual(-0.2 + offset_after_dip, 0.0, places=5)

  def test_rides_back_up_to_limit_when_below(self):
    # Curve limit is 20 m/s, car is at 18.5 m/s (~2.40 m/s^2 lat accel), e2e wants -0.2
    cs = CurveSpeedSP(dt=2.0)
    v_limit = 20.0
    v_now = 18.5
    kappa = MAX_LAT_ACCEL / (v_limit * v_limit)
    yaw_rate = v_now * kappa
    model = _make_model([0.0, 1.0, 2.0, 4.0], [v_now] * 4, [yaw_rate] * 4, desired_accel=-0.2)
    offset = cs.update(model, 0.0)
    # Net accel should be positive and capped at MAX_RIDE_ACCEL
    net_accel = -0.2 + offset
    self.assertGreater(net_accel, 0.0)
    self.assertLessEqual(net_accel, MAX_RIDE_ACCEL + 1e-6)

  def test_safety_guards_never_boost_for_stops_or_hard_braking(self):
    v = 20.0
    kappa = MAX_LAT_ACCEL / (v * v)
    yaw_rate = v * kappa
    times = [0.0, 1.0, 2.0, 4.0]

    # 1. shouldStop=True -> never boost
    cs = CurveSpeedSP(dt=1.0)
    model_stop = _make_model(times, [v] * 4, [yaw_rate] * 4, desired_accel=-0.3, should_stop=True)
    self.assertLessEqual(cs.update(model_stop, 0.0), 0.0)

    # 2. Hard e2e braking (-1.2 m/s^2) -> never boost
    cs.reset()
    model_hard_brake = _make_model(times, [v] * 4, [yaw_rate] * 4, desired_accel=-1.2)
    self.assertLessEqual(cs.update(model_hard_brake, 0.0), 0.0)

    # 3. Model predicts slowing to near-stop ahead -> never boost
    cs.reset()
    model_stopping = _make_model(times, [v, 14.0, 8.0, 2.0], [yaw_rate, 14.0 * kappa, 8.0 * kappa, 2.0 * kappa], desired_accel=-0.3)
    self.assertLessEqual(cs.update(model_stopping, 0.0), 0.0)

    # 4. Gentle curve below RIDE_LAT_ACCEL_MIN (0.5 m/s^2) -> never boost
    cs.reset()
    gentle_kappa = 0.5 / (v * v)
    model_gentle = _make_model(times, [v] * 4, [v * gentle_kappa] * 4, desired_accel=-0.3)
    self.assertEqual(cs.update(model_gentle, 0.0), 0.0)

  def test_approaching_tighter_curve_computes_kinematic_decel(self):
    # Straight now, then tight curve at x = 100 m (t = 4 s) with v_limit = 20 m/s while v_now = 25 m/s
    # Required decel: (20^2 - 25^2) / (2 * 100) = -225 / 200 = -1.125 m/s^2
    cs = CurveSpeedSP(dt=2.0)  # large dt so jerk limit doesn't clamp in a single step
    v_now = 25.0
    v_limit = 20.0
    kappa_apex = MAX_LAT_ACCEL / (v_limit * v_limit)
    model = _make_model(
      times=[0.0, 2.0, 4.0, 5.0],
      velocities=[v_now] * 4,
      yaw_rates=[0.0, 0.0, v_now * kappa_apex, v_now * kappa_apex],
      desired_accel=0.0,
      positions_x=[0.0, 50.0, 100.0, 125.0],
    )
    offset = cs.update(model, 0.0)
    self.assertAlmostEqual(offset, -1.125, places=4)

  def test_uses_arc_length_along_xy_curve(self):
    # Quarter-circle arc of radius R = 80 m: x = R*sin(theta), y = R*(1-cos(theta))
    # At theta = pi/2, straight-line x = 80 m, but true arc length s = R * pi/2 ~= 125.66 m
    cs = CurveSpeedSP(dt=5.0)
    v_now = 25.0
    v_limit = 20.0
    kappa_apex = MAX_LAT_ACCEL / (v_limit * v_limit)
    R = 80.0
    thetas = [0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4]
    xs = [R * math.sin(th) for th in thetas]
    ys = [R * (1.0 - math.cos(th)) for th in thetas]
    # Tight curve starts at index 2 (theta = pi/2), where straight-line x = 80 m < arc_len_2
    arc_len_2 = sum(math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]) for i in range(1, 3))
    expected_decel = (v_limit**2 - v_now**2) / (2.0 * arc_len_2)
    straight_x_decel = (v_limit**2 - v_now**2) / (2.0 * xs[2])

    model = _make_model(
      times=[0.0, 1.5, 3.0, 4.5],
      velocities=[v_now] * 4,
      yaw_rates=[0.0, 0.0, v_now * kappa_apex, v_now * kappa_apex],
      desired_accel=0.0,
      positions_x=xs,
      positions_y=ys,
    )
    offset = cs.update(model, 0.0)
    self.assertAlmostEqual(offset, expected_decel, places=3)
    # Must be gentler (less negative) than if straight-line x had been used
    self.assertGreater(offset, straight_x_decel)

  def test_median_filter_rejects_single_point_curvature_spike(self):
    # Constant curve at v = 20 m/s (2.8 m/s^2), with a single noisy spike at index 2
    cs = CurveSpeedSP(dt=2.0)
    v = 20.0
    kappa = MAX_LAT_ACCEL / (v * v)
    yaw_rate = v * kappa
    model = _make_model(
      times=[0.0, 1.0, 2.0, 3.0, 4.0],
      velocities=[v] * 5,
      yaw_rates=[yaw_rate, yaw_rate, yaw_rate * 3.0, yaw_rate, yaw_rate],
      desired_accel=0.0,
    )
    offset = cs.update(model, 0.0)
    self.assertAlmostEqual(offset, 0.0, places=5)

  def test_decel_clamped_to_max_decel(self):
    cs = CurveSpeedSP(dt=10.0)
    v_now = 30.0
    kappa_tight = MAX_LAT_ACCEL / (10.0 * 10.0)
    model = _make_model(
      times=[0.0, 1.0],
      velocities=[v_now, v_now],
      yaw_rates=[v_now * kappa_tight, v_now * kappa_tight],
      desired_accel=0.0,
    )
    offset = cs.update(model, 0.0)
    self.assertAlmostEqual(offset, MAX_DECEL, places=5)

  def test_roll_compensation_banked_vs_off_camber(self):
    v = 20.0
    kappa = MAX_LAT_ACCEL / (v * v)  # positive = left turn
    roll = 0.05  # positive roll = banked inward for left turn, off-camber for right turn

    # Banked left turn: v_limit > 20 m/s
    cs_banked = CurveSpeedSP(dt=1.0)
    model_left = _make_model([0.0, 2.0], [v, v], [v * kappa, v * kappa], desired_accel=0.0)
    cs_banked.update(model_left, roll)
    expected_banked = math.sqrt((MAX_LAT_ACCEL + ACCELERATION_DUE_TO_GRAVITY * roll) / kappa)
    self.assertAlmostEqual(cs_banked.v_target, expected_banked, places=4)
    self.assertGreater(cs_banked.v_target, v)

    # Off-camber left turn (negative roll): v_limit < 20 m/s
    cs_off_camber_left = CurveSpeedSP(dt=1.0)
    cs_off_camber_left.update(model_left, -roll)
    expected_off_camber = math.sqrt((MAX_LAT_ACCEL - ACCELERATION_DUE_TO_GRAVITY * roll) / kappa)
    self.assertAlmostEqual(cs_off_camber_left.v_target, expected_off_camber, places=4)
    self.assertLess(cs_off_camber_left.v_target, v)

    # Banked right turn (negative kappa, negative roll): v_limit > 20 m/s
    cs_banked_right = CurveSpeedSP(dt=1.0)
    model_right = _make_model([0.0, 2.0], [v, v], [-v * kappa, -v * kappa], desired_accel=0.0)
    cs_banked_right.update(model_right, -roll)
    self.assertAlmostEqual(cs_banked_right.v_target, expected_banked, places=4)

    # Off-camber right turn (negative kappa, positive roll): v_limit < 20 m/s
    cs_off_camber_right = CurveSpeedSP(dt=1.0)
    cs_off_camber_right.update(model_right, roll)
    self.assertAlmostEqual(cs_off_camber_right.v_target, expected_off_camber, places=4)

  def test_jerk_slew_limit_smooth_release_and_reset(self):
    cs = CurveSpeedSP(dt=DT_MDL)
    v_now = 25.0
    kappa = MAX_LAT_ACCEL / (15.0 * 15.0)
    model = _make_model([0.0, 2.0], [v_now, v_now], [v_now * kappa, v_now * kappa], desired_accel=0.0)
    first_offset = cs.update(model, 0.0)
    self.assertAlmostEqual(first_offset, -MAX_JERK * DT_MDL, places=6)

    # Exiting onto straight road smoothly ramps offset back to 0.0
    straight = _make_model([0.0, 2.0], [v_now, v_now], [0.0, 0.0], desired_accel=0.0)
    released = cs.update(straight, 0.0)
    self.assertAlmostEqual(released, 0.0, places=6)

    cs.reset()
    self.assertEqual(cs.accel_offset, 0.0)
    self.assertEqual(cs.v_target, math.inf)
