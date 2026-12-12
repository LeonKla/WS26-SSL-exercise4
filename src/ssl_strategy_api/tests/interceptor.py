"""Interceptor (Yellow 1) episode test scenarios: direct, moving, vs_blue.

Works seamlessly for both the rule-based InterceptorStrategy and a PPO policy
(pass --interceptor-strategy module:ClassName to run_tests.py).
"""

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ssl_strategy_api.helpers.exercise4_rules import (
    GOALKEEPER_START,
    STRIKER_AREA,
    inside_area,
    sample_layout,
)
from ssl_strategy_api.models import RobotIntent, TeamConfig, WorldState
from ssl_strategy_api.tests.harness import (
    EpisodeSetup,
    IdleController,
    Scenario,
    StrategyFactories,
    ball_in_front,
    launch_ball_in_grsim,
    wrap_pi,
)

# --- 1. direct: Passer & Striker face each other across heights/angles and pass immediately ---
DIRECT_PASSER_X_RANGE = (-2.60, -1.70)
DIRECT_PASSER_Y_RANGE = (-2.35, 2.35)
DIRECT_STRIKER_X_RANGE = (1.85, 3.00)
DIRECT_STRIKER_Y_RANGE = (-2.35, 2.35)
DIRECT_INT_X_RANGE = (-1.00, 1.00)
DIRECT_INT_Y_RANGE = (-2.00, 2.00)
DIRECT_HOLD_S = 0.25                   # shoots right after spawn before Interceptor can close in
DIRECT_PASS_SPEED = 4.3
DIRECT_TIMEOUT_S = 4.0

# --- 2. moving: Passer drives from deep to border + shifts y; Striker moves to target & waits ---
MOVING_PASSER_START_X = (-3.32, -2.95)
MOVING_PASSER_START_Y = (-1.80, 1.80)
MOVING_RELEASE_X = (-1.85, -1.68)
MOVING_SHIFT_Y = (-1.25, 1.25)
MOVING_TARGET_X = (2.00, 2.95)
MOVING_TARGET_Y = (-2.20, 2.20)
MOVING_DRIVE_SPEED = 1.40
MOVING_PASS_SPEED = 4.3
MOVING_TIMEOUT_S = 5.8

# --- 3. vs_blue: single episode against own PasserStrategy + StrikerStrategy ---
VS_BLUE_TIMEOUT_S = 7.0


class _DummyDirectPasser:
    """Faces the dummy striker at spawn and fires a fast pass shortly after start."""

    def __init__(self, connection: Any, target: Tuple[float, float],
                 kick_speed: float, hold_s: float, meta: Dict[str, Any]) -> None:
        self.connection = connection
        self.tx, self.ty = target
        self.kick_speed = kick_speed
        self.hold_s = hold_s
        self.meta = meta
        self._kick_started_at: Optional[float] = None
        self._fallback_used = False

    def reset(self, seed: Optional[int] = None) -> None:
        self._kick_started_at = None
        self._fallback_used = False

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        rid = config.controlled_robot_ids[0]
        robot = state.robots_blue.get(rid)
        ball = state.ball
        if robot is None or ball is None or self.meta.get("pass_fired"):
            return {rid: RobotIntent()}

        now = state.timestamp_seconds or 0.0
        elapsed = max(0.0, now - self.meta.get("start_time", now))
        heading = math.atan2(self.ty - robot.y_m, self.tx - robot.x_m)
        err = wrap_pi(heading - (robot.heading_rad or 0.0))
        omega = max(-3.0, min(3.0, 6.0 * err))

        ball_speed = math.hypot(ball.vx_mps or 0.0, ball.vy_mps or 0.0)
        if ball_speed > 1.6 and (ball.vx_mps or 0.0) > 0.5:
            self.meta["pass_fired"] = True
            return {rid: RobotIntent()}

        if elapsed < self.hold_s:
            return {
                rid: RobotIntent(
                    vx_mps=0.08 * math.cos(heading),
                    vy_mps=0.08 * math.sin(heading),
                    angular_velocity_rad_s=omega,
                    dribbler=True,
                )
            }

        if self._kick_started_at is None:
            self._kick_started_at = elapsed

        if not self._fallback_used and (elapsed - self._kick_started_at) > 0.35:
            self._fallback_used = True
            bx, by = ball_in_front(robot.x_m, robot.y_m, heading)
            launch_ball_in_grsim(
                self.connection,
                bx,
                by,
                self.kick_speed * math.cos(heading),
                self.kick_speed * math.sin(heading),
            )
            self.meta["pass_fired"] = True
            return {rid: RobotIntent()}

        push = 0.45 if robot.x_m < -1.58 else 0.0
        return {
            rid: RobotIntent(
                vx_mps=push * math.cos(heading),
                vy_mps=push * math.sin(heading),
                angular_velocity_rad_s=omega,
                kick_speed_mps=self.kick_speed,
                dribbler=False,
            )
        }


class _DummyMovingPasser:
    """Dribbles from deep in Passer area to the right border, shifts y, aims, and passes."""

    def __init__(self, connection: Any, release_spot: Tuple[float, float],
                 target: Tuple[float, float], drive_speed: float,
                 kick_speed: float, meta: Dict[str, Any]) -> None:
        self.connection = connection
        self.rx, self.ry = release_spot
        self.tx, self.ty = target
        self.drive_speed = drive_speed
        self.kick_speed = kick_speed
        self.meta = meta
        self._phase = "DRIVE"
        self._aim_started_at: Optional[float] = None
        self._kick_started_at: Optional[float] = None
        self._fallback_used = False

    def reset(self, seed: Optional[int] = None) -> None:
        self._phase = "DRIVE"
        self._aim_started_at = None
        self._kick_started_at = None
        self._fallback_used = False

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        rid = config.controlled_robot_ids[0]
        robot = state.robots_blue.get(rid)
        ball = state.ball
        if robot is None or ball is None or self.meta.get("pass_fired"):
            return {rid: RobotIntent()}

        now = state.timestamp_seconds or 0.0
        elapsed = max(0.0, now - self.meta.get("start_time", now))
        ball_speed = math.hypot(ball.vx_mps or 0.0, ball.vy_mps or 0.0)
        if self._phase in ("AIM", "KICK") and ball_speed > 1.7 and (ball.vx_mps or 0.0) > 0.5:
            self.meta["pass_fired"] = True
            return {rid: RobotIntent()}

        dist_ball = math.hypot(ball.x_m - robot.x_m, ball.y_m - robot.y_m)
        dist_release = math.hypot(self.rx - robot.x_m, self.ry - robot.y_m)

        if self._phase == "DRIVE":
            if dist_release < 0.14 or robot.x_m >= self.rx:
                self._phase = "AIM"
                self._aim_started_at = elapsed
            else:
                wp_x, wp_y = (ball.x_m, ball.y_m) if (dist_ball > 0.18 and ball.x_m > -3.45) else (self.rx, self.ry)
                dx, dy = wp_x - robot.x_m, wp_y - robot.y_m
                d = max(math.hypot(dx, dy), 1e-6)
                ramp = min(1.0, 0.35 + elapsed / 0.35)
                spd = min(self.drive_speed * ramp, 3.2 * d)
                face = math.atan2(ball.y_m - robot.y_m, ball.x_m - robot.x_m) if dist_ball > 0.18 else math.atan2(dy, dx)
                omega = max(-3.0, min(3.0, 6.0 * wrap_pi(face - (robot.heading_rad or 0.0))))
                return {
                    rid: RobotIntent(
                        vx_mps=spd * dx / d,
                        vy_mps=spd * dy / d,
                        angular_velocity_rad_s=omega,
                        dribbler=True,
                    )
                }

        heading = math.atan2(self.ty - robot.y_m, self.tx - robot.x_m)
        err = wrap_pi(heading - (robot.heading_rad or 0.0))
        omega = max(-3.0, min(3.0, 6.5 * err))

        if self._phase == "AIM":
            if abs(err) < 0.065 or (elapsed - (self._aim_started_at or elapsed)) > 0.65:
                self._phase = "KICK"
                self._kick_started_at = elapsed
            else:
                return {rid: RobotIntent(angular_velocity_rad_s=omega, dribbler=True)}

        if not self._fallback_used and (elapsed - (self._kick_started_at or elapsed)) > 0.35:
            self._fallback_used = True
            bx, by = ball_in_front(robot.x_m, robot.y_m, heading)
            launch_ball_in_grsim(
                self.connection,
                bx,
                by,
                self.kick_speed * math.cos(heading),
                self.kick_speed * math.sin(heading),
            )
            self.meta["pass_fired"] = True
            return {rid: RobotIntent()}

        push = 0.45 if robot.x_m < -1.58 else 0.0
        return {
            rid: RobotIntent(
                vx_mps=push * math.cos(heading),
                vy_mps=push * math.sin(heading),
                angular_velocity_rad_s=omega,
                kick_speed_mps=self.kick_speed,
                dribbler=False,
            )
        }


class _DummyWaitingStriker:
    """Moves to the planned reception point (tx, ty) and catches incoming passes."""

    def __init__(self, target: Tuple[float, float], move_speed: float = 1.65) -> None:
        self.tx, self.ty = target
        self.move_speed = move_speed

    def reset(self, seed: Optional[int] = None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        rid = config.controlled_robot_ids[0]
        robot = state.robots_blue.get(rid)
        ball = state.ball
        if robot is None:
            return {rid: RobotIntent()}

        gx, gy = self.tx, self.ty
        # Once pass is flying toward striker zone, step onto exact ray crossing at gx
        if ball is not None and ball.vx_mps is not None and ball.vx_mps > 0.6 and ball.x_m < gx:
            t_hit = (gx - ball.x_m) / ball.vx_mps
            if 0.0 < t_hit < 1.8:
                gy = max(-2.75, min(2.75, ball.y_m + (ball.vy_mps or 0.0) * t_hit))

        dx, dy = gx - robot.x_m, gy - robot.y_m
        dist = math.hypot(dx, dy)
        if dist < 0.025:
            vx, vy = 0.0, 0.0
        else:
            spd = min(self.move_speed, 3.5 * dist)
            vx, vy = spd * dx / dist, spd * dy / dist

        face_x = ball.x_m if ball is not None else -2.0
        face_y = ball.y_m if ball is not None else robot.y_m
        face = math.atan2(face_y - robot.y_m, face_x - robot.x_m)
        omega = max(-3.0, min(3.0, 6.0 * wrap_pi(face - (robot.heading_rad or 0.0))))
        return {rid: RobotIntent(vx_mps=vx, vy_mps=vy, angular_velocity_rad_s=omega, dribbler=True)}


def _interceptor_on_step(state: WorldState, elapsed: float, ref_reason: Optional[str],
                         meta: Dict[str, Any]) -> Optional[Tuple[bool, str]]:
    ball = state.ball
    interceptor = state.robots_yellow.get(1)
    striker = state.robots_blue.get(1)
    clean = meta.get("yellow_ooa", 0) == 0 and meta.get("yellow_fouls", 0) == 0

    if ball is not None and interceptor is not None:
        if math.hypot(ball.x_m - interceptor.x_m, ball.y_m - interceptor.y_m) <= 0.20:
            meta["touched"] = True

    if ref_reason == "interception":
        meta["sub_metric"] = 1
        return (True, "interception") if clean else (False, "yellow_foul_or_ooa")

    if ref_reason == "goal":
        return False, "goal_conceded"
    if ref_reason == "own_goal":
        return False, "own_goal"

    if ref_reason == "out_of_bounds":
        if not clean:
            return False, "yellow_foul_or_ooa"
        return True, ("deflected_out" if meta.get("touched") else "blue_missed_out")

    if ball is None or ball.vx_mps is None:
        return None

    # Striker cleanly received the ball inside STRIKER_AREA -> pass succeeded, Interceptor failed
    if striker is not None and inside_area(ball.x_m, ball.y_m, STRIKER_AREA):
        if math.hypot(ball.x_m - striker.x_m, ball.y_m - striker.y_m) <= 0.22:
            return False, "pass_received"

    # Ball came to rest after pass was attempted
    ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
    if elapsed > 1.0 and ball_speed < 0.08 and ball.x_m > -1.45:
        still_since = meta.get("still_since")
        if still_since is None:
            meta["still_since"] = elapsed
        elif elapsed - still_since >= 0.75:
            if inside_area(ball.x_m, ball.y_m, STRIKER_AREA) and not meta.get("touched"):
                return False, "pass_entered_striker_area"
            return (True, "blocked_short") if clean else (False, "yellow_foul_or_ooa")
    else:
        meta["still_since"] = None

    return None


def _interceptor_on_timeout(state: WorldState, meta: Dict[str, Any]) -> Tuple[bool, str]:
    clean = meta.get("yellow_ooa", 0) == 0 and meta.get("yellow_fouls", 0) == 0
    if not clean:
        return False, "yellow_foul_or_ooa"
    ball = state.ball
    if ball is not None and inside_area(ball.x_m, ball.y_m, STRIKER_AREA) and not meta.get("touched"):
        return False, "pass_entered_striker_area"
    return True, "prevented_timeout"


def _build_direct(rng: random.Random, factories: StrategyFactories, connection: Any) -> EpisodeSetup:
    px = rng.uniform(*DIRECT_PASSER_X_RANGE)
    py = rng.uniform(*DIRECT_PASSER_Y_RANGE)
    sx = rng.uniform(*DIRECT_STRIKER_X_RANGE)
    sy = rng.uniform(*DIRECT_STRIKER_Y_RANGE)
    ix = rng.uniform(*DIRECT_INT_X_RANGE)
    iy = rng.uniform(*DIRECT_INT_Y_RANGE)

    p_heading = math.atan2(sy - py, sx - px)
    s_heading = math.atan2(py - sy, px - sx)
    ball_pos = ball_in_front(px, py, p_heading)

    meta: Dict[str, Any] = {"pass_fired": False, "on_timeout": _interceptor_on_timeout}
    passer = _DummyDirectPasser(connection, (sx, sy), DIRECT_PASS_SPEED, DIRECT_HOLD_S, meta)
    striker = _DummyWaitingStriker((sx, sy))
    interceptor = factories.interceptor()

    robots: List[Tuple[bool, int, float, float, float]] = [
        (False, 0, px, py, math.degrees(p_heading)),
        (False, 1, sx, sy, math.degrees(s_heading)),
        (True, 1, ix, iy, 180.0),
    ]
    return EpisodeSetup(
        robots=robots,
        ball=ball_pos,
        controllers={(False, 0): passer, (False, 1): striker, (True, 1): interceptor},
        noisy_slots=((True, 1),),
        timeout_s=DIRECT_TIMEOUT_S,
        on_step=_interceptor_on_step,
        meta=meta,
    )


def _build_moving(rng: random.Random, factories: StrategyFactories, connection: Any) -> EpisodeSetup:
    px0 = rng.uniform(*MOVING_PASSER_START_X)
    py0 = rng.uniform(*MOVING_PASSER_START_Y)
    rx = rng.uniform(*MOVING_RELEASE_X)
    ry = max(-2.35, min(2.35, py0 + rng.uniform(*MOVING_SHIFT_Y)))

    tx = rng.uniform(*MOVING_TARGET_X)
    ty = rng.uniform(*MOVING_TARGET_Y)

    # Pick Striker initial spawn noticeably displaced from (tx, ty) so it moves across zone
    sx0 = rng.uniform(1.80, 3.10)
    sy0 = -ty * rng.uniform(0.3, 0.9) + rng.uniform(-0.4, 0.4)
    sy0 = max(-2.50, min(2.50, sy0))

    ix = rng.uniform(*DIRECT_INT_X_RANGE)
    iy = rng.uniform(*DIRECT_INT_Y_RANGE)

    p_heading = math.atan2(ry - py0, rx - px0)
    s_heading = math.atan2(ty - sy0, tx - sx0)
    ball_pos = ball_in_front(px0, py0, p_heading)

    meta: Dict[str, Any] = {"pass_fired": False, "on_timeout": _interceptor_on_timeout}
    passer = _DummyMovingPasser(
        connection, (rx, ry), (tx, ty), MOVING_DRIVE_SPEED, MOVING_PASS_SPEED, meta
    )
    striker = _DummyWaitingStriker((tx, ty))
    interceptor = factories.interceptor()

    robots = [
        (False, 0, px0, py0, math.degrees(p_heading)),
        (False, 1, sx0, sy0, math.degrees(s_heading)),
        (True, 1, ix, iy, 180.0),
    ]
    return EpisodeSetup(
        robots=robots,
        ball=ball_pos,
        controllers={(False, 0): passer, (False, 1): striker, (True, 1): interceptor},
        noisy_slots=((True, 1),),
        timeout_s=MOVING_TIMEOUT_S,
        on_step=_interceptor_on_step,
        meta=meta,
    )


def _build_vs_blue(rng: random.Random, factories: StrategyFactories, connection: Any) -> EpisodeSetup:
    layout = sample_layout(rng)
    meta: Dict[str, Any] = {"on_timeout": _interceptor_on_timeout}

    robots = [
        (False, 0, layout.passer[0], layout.passer[1], layout.PASSER_HEADING),
        (False, 1, layout.striker[0], layout.striker[1], layout.STRIKER_HEADING),
        (True, 0, GOALKEEPER_START[0], GOALKEEPER_START[1], layout.GOALKEEPER_HEADING),
        (True, 1, layout.interceptor[0], layout.interceptor[1], layout.INTERCEPTOR_HEADING),
    ]
    controllers = {
        (False, 0): factories.passer(),
        (False, 1): factories.striker(),
        (True, 0): IdleController(),
        (True, 1): factories.interceptor(),
    }
    return EpisodeSetup(
        robots=robots,
        ball=layout.ball,
        controllers=controllers,
        noisy_slots=((True, 1),),
        timeout_s=VS_BLUE_TIMEOUT_S,
        on_step=_interceptor_on_step,
        meta=meta,
    )


INTERCEPTOR_SCENARIOS: List[Scenario] = [
    Scenario("interceptor", "direct", "Dummy Passer & Striker face each other across heights/angles and pass immediately.", _build_direct),
    Scenario("interceptor", "moving", "Dummy Passer drives from deep to border & passes; Dummy Striker moves to target & waits.", _build_moving),
    Scenario("interceptor", "vs_blue", "Single episode against own PasserStrategy + StrikerStrategy.", _build_vs_blue),
]
