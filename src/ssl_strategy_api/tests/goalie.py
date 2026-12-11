"""Goalie (Yellow 0) episode test scenarios: direct, charge, vs_striker.

Tune the range constants below to adjust spawn bands, angles, or shot speeds.
"""

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ssl_strategy_api.helpers.exercise4_rules import GOALKEEPER_START
from ssl_strategy_api.models import RobotIntent, TeamConfig, WorldState
from ssl_strategy_api.tests.harness import (
    EpisodeSetup,
    Scenario,
    StrategyFactories,
    ball_in_front,
    launch_ball_in_grsim,
    wrap_pi,
)

GOAL_X = 4.50
GOALIE_SPAWN = (GOALKEEPER_START[0], GOALKEEPER_START[1], 180.0)  # (4.3, 0.0, 180 deg)

# --- 1. direct: 20 cm spawn band in front of the x = 3.50 goalkeeper border ---
DIRECT_X_RANGE = (3.15, 3.35)          # 20 cm range, 15-35 cm outside the goalie area
DIRECT_Y_RANGE = (-1.25, 1.25)         # central and steep flank angles
DIRECT_AIM_Y_RANGE = (-0.42, 0.42)     # target y inside goal posts (+/-0.50)
DIRECT_HOLD_S = 0.25                   # short settle hold before firing
DIRECT_KICK_SPEED = 5.0
DIRECT_TIMEOUT_S = 2.8

# --- 2. charge: dribble charge from all angles + randomized shot distance ---
CHARGE_START_X_RANGE = (1.65, 2.15)
CHARGE_START_Y_RANGE = (-1.85, 1.85)
CHARGE_SHOOT_X_RANGE = (2.45, 3.30)    # randomized shooting distance per seed
CHARGE_AIM_Y_RANGE = (-0.42, 0.42)
CHARGE_DRIVE_SPEED = 1.40
CHARGE_KICK_SPEED = 5.0
CHARGE_TIMEOUT_S = 5.0

# --- 3. vs_striker: single episode against own StrikerStrategy ---
VS_STRIKER_X_RANGE = (1.75, 2.85)
VS_STRIKER_Y_RANGE = (-1.80, 1.80)
VS_STRIKER_TIMEOUT_S = 6.5


class _DirectShooterDummy:
    """Holds aim briefly at spawn, then fires straight at the goal target."""

    def __init__(self, connection: Any, aim_y: float, kick_speed: float,
                 hold_s: float, meta: Dict[str, Any]) -> None:
        self.connection = connection
        self.aim_y = aim_y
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
        if robot is None or ball is None:
            return {rid: RobotIntent()}

        if self.meta.get("shot_fired"):
            return {rid: RobotIntent()}

        now = state.timestamp_seconds or 0.0
        elapsed = max(0.0, now - self.meta.get("start_time", now))
        target_heading = math.atan2(self.aim_y - robot.y_m, GOAL_X - robot.x_m)
        err = wrap_pi(target_heading - (robot.heading_rad or 0.0))
        omega = max(-3.0, min(3.0, 6.0 * err))

        ball_speed = math.hypot(ball.vx_mps or 0.0, ball.vy_mps or 0.0)
        if ball_speed > 1.8 and (ball.vx_mps or 0.0) > 0.8:
            self.meta["shot_fired"] = True
            return {rid: RobotIntent()}

        if elapsed < self.hold_s:
            # Gentle hold with dribbler so the ball rests squarely on the kicker
            vx = 0.08 * math.cos(target_heading)
            vy = 0.08 * math.sin(target_heading)
            return {rid: RobotIntent(vx_mps=vx, vy_mps=vy, angular_velocity_rad_s=omega, dribbler=True)}

        if self._kick_started_at is None:
            self._kick_started_at = elapsed

        # Fallback if grSim's flat kicker bar missed physical contact by a millimeter
        if not self._fallback_used and (elapsed - self._kick_started_at) > 0.35:
            self._fallback_used = True
            bx, by = ball_in_front(robot.x_m, robot.y_m, target_heading)
            launch_ball_in_grsim(
                self.connection,
                bx,
                by,
                self.kick_speed * math.cos(target_heading),
                self.kick_speed * math.sin(target_heading),
            )
            self.meta["shot_fired"] = True
            return {rid: RobotIntent()}

        # Step forward onto ball with kicker armed (stay safely < 3.45 inside striker zone)
        push = 0.45 if robot.x_m < 3.42 else 0.0
        return {
            rid: RobotIntent(
                vx_mps=push * math.cos(target_heading),
                vy_mps=push * math.sin(target_heading),
                angular_velocity_rad_s=omega,
                kick_speed_mps=self.kick_speed,
                dribbler=False,
            )
        }


class _ChargeShooterDummy:
    """Dribbles toward the goal from a seeded angle and shoots at a seeded distance."""

    def __init__(self, connection: Any, shoot_spot: Tuple[float, float],
                 aim_y: float, drive_speed: float, kick_speed: float,
                 meta: Dict[str, Any]) -> None:
        self.connection = connection
        self.shoot_x, self.shoot_y = shoot_spot
        self.aim_y = aim_y
        self.drive_speed = drive_speed
        self.kick_speed = kick_speed
        self.meta = meta
        self._phase = "DRIBBLE"
        self._aim_started_at: Optional[float] = None
        self._kick_started_at: Optional[float] = None
        self._fallback_used = False

    def reset(self, seed: Optional[int] = None) -> None:
        self._phase = "DRIBBLE"
        self._aim_started_at = None
        self._kick_started_at = None
        self._fallback_used = False

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        rid = config.controlled_robot_ids[0]
        robot = state.robots_blue.get(rid)
        ball = state.ball
        if robot is None or ball is None:
            return {rid: RobotIntent()}

        if self.meta.get("shot_fired"):
            return {rid: RobotIntent()}

        now = state.timestamp_seconds or 0.0
        elapsed = max(0.0, now - self.meta.get("start_time", now))
        ball_speed = math.hypot(ball.vx_mps or 0.0, ball.vy_mps or 0.0)
        if self._phase in ("AIM", "KICK") and ball_speed > 2.0 and (ball.vx_mps or 0.0) > 0.8:
            self.meta["shot_fired"] = True
            return {rid: RobotIntent()}

        dist_ball = math.hypot(ball.x_m - robot.x_m, ball.y_m - robot.y_m)
        dist_spot = math.hypot(self.shoot_x - robot.x_m, self.shoot_y - robot.y_m)

        if self._phase == "DRIBBLE":
            if robot.x_m >= self.shoot_x or dist_spot < 0.14:
                self._phase = "AIM"
                self._aim_started_at = elapsed
            else:
                # Re-collect ball if it slipped slightly off the dribbler
                if dist_ball > 0.18:
                    tx, ty = ball.x_m, ball.y_m
                else:
                    tx, ty = self.shoot_x, self.shoot_y
                dx, dy = tx - robot.x_m, ty - robot.y_m
                d = max(math.hypot(dx, dy), 1e-6)
                # Soft acceleration ramp over first 0.3s so ball stays glued to dribbler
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

        target_heading = math.atan2(self.aim_y - robot.y_m, GOAL_X - robot.x_m)
        err = wrap_pi(target_heading - (robot.heading_rad or 0.0))
        omega = max(-3.0, min(3.0, 6.5 * err))

        if self._phase == "AIM":
            aim_elapsed = elapsed - (self._aim_started_at or elapsed)
            if abs(err) < 0.065 or aim_elapsed > 0.65:
                self._phase = "KICK"
                self._kick_started_at = elapsed
            else:
                return {rid: RobotIntent(angular_velocity_rad_s=omega, dribbler=True)}

        # KICK phase
        kick_elapsed = elapsed - (self._kick_started_at or elapsed)
        if not self._fallback_used and kick_elapsed > 0.35:
            self._fallback_used = True
            bx, by = ball_in_front(robot.x_m, robot.y_m, target_heading)
            launch_ball_in_grsim(
                self.connection,
                bx,
                by,
                self.kick_speed * math.cos(target_heading),
                self.kick_speed * math.sin(target_heading),
            )
            self.meta["shot_fired"] = True
            return {rid: RobotIntent()}

        push = 0.45 if robot.x_m < 3.42 else 0.0
        return {
            rid: RobotIntent(
                vx_mps=push * math.cos(target_heading),
                vy_mps=push * math.sin(target_heading),
                angular_velocity_rad_s=omega,
                kick_speed_mps=self.kick_speed,
                dribbler=False,
            )
        }


def _make_goalie_step_hook(require_shot_flag: bool):
    """Evaluate Goalie success/failure and early termination on each frame."""

    def on_step(state: WorldState, elapsed: float, ref_reason: Optional[str],
                meta: Dict[str, Any]) -> Optional[Tuple[bool, str]]:
        ball = state.ball
        goalie = state.robots_yellow.get(0)
        if ball is not None and goalie is not None:
            if math.hypot(ball.x_m - goalie.x_m, ball.y_m - goalie.y_m) <= 0.17:
                meta["sub_metric"] = 1  # Goalie actively touched / blocked the ball

        if ref_reason == "goal":
            return False, "goal_conceded"
        if ref_reason == "own_goal":
            return False, "own_goal"

        clean = meta.get("yellow_ooa", 0) == 0 and meta.get("yellow_fouls", 0) == 0

        if ref_reason == "out_of_bounds":
            if not clean:
                return False, "yellow_foul_or_ooa"
            return True, ("saved_out" if meta.get("sub_metric") else "shot_wide")

        if ball is None or ball.vx_mps is None:
            return None

        ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
        shot_active = meta.get("shot_fired", not require_shot_flag)

        # Ball punched/rebounded well back out of danger
        if shot_active and ball.x_m < (1.45 if not require_shot_flag else 2.40) and ball.vx_mps < -0.10:
            return (True, "cleared") if clean else (False, "yellow_foul_or_ooa")

        # Ball came to rest after the shot without crossing the goal line
        if shot_active and elapsed > 0.6:
            if ball_speed < 0.08:
                still_since = meta.get("still_since")
                if still_since is None:
                    meta["still_since"] = elapsed
                elif elapsed - still_since >= (1.5 if not require_shot_flag else 0.55):
                    return (True, "stopped_safe") if clean else (False, "yellow_foul_or_ooa")
            else:
                meta["still_since"] = None

        return None

    return on_step


def _goalie_on_timeout(state: WorldState, meta: Dict[str, Any]) -> Tuple[bool, str]:
    clean = meta.get("yellow_ooa", 0) == 0 and meta.get("yellow_fouls", 0) == 0
    if not clean:
        return False, "yellow_foul_or_ooa"
    return True, "held_clean"


def _build_direct(rng: random.Random, factories: StrategyFactories, connection: Any) -> EpisodeSetup:
    sx = rng.uniform(*DIRECT_X_RANGE)
    sy = rng.uniform(*DIRECT_Y_RANGE)
    aim_y = rng.uniform(*DIRECT_AIM_Y_RANGE)
    heading_rad = math.atan2(aim_y - sy, GOAL_X - sx)
    ball_pos = ball_in_front(sx, sy, heading_rad)

    meta: Dict[str, Any] = {"shot_fired": False, "on_timeout": _goalie_on_timeout}
    shooter = _DirectShooterDummy(connection, aim_y, DIRECT_KICK_SPEED, DIRECT_HOLD_S, meta)
    goalie = factories.goalkeeper()

    robots: List[Tuple[bool, int, float, float, float]] = [
        (True, 0, *GOALIE_SPAWN),
        (False, 1, sx, sy, math.degrees(heading_rad)),
    ]
    return EpisodeSetup(
        robots=robots,
        ball=ball_pos,
        controllers={(True, 0): goalie, (False, 1): shooter},
        noisy_slots=((True, 0),),
        timeout_s=DIRECT_TIMEOUT_S,
        on_step=_make_goalie_step_hook(require_shot_flag=True),
        meta=meta,
    )


def _build_charge(rng: random.Random, factories: StrategyFactories, connection: Any) -> EpisodeSetup:
    sx = rng.uniform(*CHARGE_START_X_RANGE)
    sy = rng.uniform(*CHARGE_START_Y_RANGE)
    shoot_x = rng.uniform(*CHARGE_SHOOT_X_RANGE)
    shoot_y = max(-1.10, min(1.10, sy * 0.40 + rng.uniform(-0.25, 0.25)))
    aim_y = rng.uniform(*CHARGE_AIM_Y_RANGE)

    heading_rad = math.atan2(shoot_y - sy, shoot_x - sx)
    ball_pos = ball_in_front(sx, sy, heading_rad)

    meta: Dict[str, Any] = {"shot_fired": False, "on_timeout": _goalie_on_timeout}
    charger = _ChargeShooterDummy(
        connection, (shoot_x, shoot_y), aim_y, CHARGE_DRIVE_SPEED, CHARGE_KICK_SPEED, meta
    )
    goalie = factories.goalkeeper()

    robots = [
        (True, 0, *GOALIE_SPAWN),
        (False, 1, sx, sy, math.degrees(heading_rad)),
    ]
    return EpisodeSetup(
        robots=robots,
        ball=ball_pos,
        controllers={(True, 0): goalie, (False, 1): charger},
        noisy_slots=((True, 0),),
        timeout_s=CHARGE_TIMEOUT_S,
        on_step=_make_goalie_step_hook(require_shot_flag=True),
        meta=meta,
    )


def _build_vs_striker(rng: random.Random, factories: StrategyFactories, connection: Any) -> EpisodeSetup:
    sx = rng.uniform(*VS_STRIKER_X_RANGE)
    sy = rng.uniform(*VS_STRIKER_Y_RANGE)
    heading_rad = math.atan2(0.0 - sy, GOAL_X - sx)
    # Place ball slightly ahead of Striker inside STRIKER_AREA (1.5 < x < 3.5)
    bx, by = ball_in_front(sx, sy, heading_rad, offset_m=0.15)
    bx = max(1.62, min(3.38, bx))
    by = max(-2.75, min(2.75, by))

    meta: Dict[str, Any] = {"on_timeout": _goalie_on_timeout}
    goalie = factories.goalkeeper()
    striker = factories.striker()

    robots = [
        (True, 0, *GOALIE_SPAWN),
        (False, 1, sx, sy, math.degrees(heading_rad)),
    ]
    return EpisodeSetup(
        robots=robots,
        ball=(bx, by),
        controllers={(True, 0): goalie, (False, 1): striker},
        noisy_slots=((True, 0),),
        timeout_s=VS_STRIKER_TIMEOUT_S,
        on_step=_make_goalie_step_hook(require_shot_flag=False),
        meta=meta,
    )


GOALIE_SCENARIOS: List[Scenario] = [
    Scenario("goalie", "direct", "Direct shot from a 20cm band in front of the goalie border across angles.", _build_direct),
    Scenario("goalie", "charge", "Dribble charge from all angles with seed-randomized shot distance.", _build_charge),
    Scenario("goalie", "vs_striker", "Single episode against own StrikerStrategy starting with the ball.", _build_vs_striker),
]
