"""Striker (Blue 1) episode test scenarios: free, dummy, vs_goalie."""

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ssl_strategy_api.helpers.exercise4_rules import (
    GOALKEEPER_START,
    STRIKER_AREA,
    inside_area,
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

FEEDER_X_RANGE = (-2.25, -1.70)
FEEDER_Y_RANGE = (-2.00, 2.00)
TARGET_X_RANGE = (2.05, 2.65)
TARGET_Y_RANGE = (-1.85, 1.85)
STRIKER_START_X_RANGE = (1.80, 3.05)
STRIKER_START_Y_RANGE = (-2.10, 2.10)

FEEDER_HOLD_S = 0.35
FEEDER_PASS_SPEED = 4.0

DUMMY_GK_LINE_X = 4.30
DUMMY_GK_MAX_Y = 0.44
DUMMY_GK_SPEED = 1.35

FREE_TIMEOUT_S = 6.0
DUMMY_TIMEOUT_S = 6.5
VS_GOALIE_TIMEOUT_S = 6.5


class _DummyFeederPasser:
    """Delivers a consistent incoming pass toward PASS_PLAN['target'] in STRIKER_AREA."""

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
        if robot is None or ball is None or self.meta.get("feed_fired"):
            return {rid: RobotIntent()}

        now = state.timestamp_seconds or 0.0
        elapsed = max(0.0, now - self.meta.get("start_time", now))
        heading = math.atan2(self.ty - robot.y_m, self.tx - robot.x_m)
        err = wrap_pi(heading - (robot.heading_rad or 0.0))
        omega = max(-3.0, min(3.0, 6.0 * err))

        ball_speed = math.hypot(ball.vx_mps or 0.0, ball.vy_mps or 0.0)
        if ball_speed > 1.6 and (ball.vx_mps or 0.0) > 0.5:
            self.meta["feed_fired"] = True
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
            self.meta["feed_fired"] = True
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


class _DummyVerticalGoalie:
    """Follows ball.y_m strictly up and down along the goal line."""

    def __init__(self, line_x: float = DUMMY_GK_LINE_X, max_y: float = DUMMY_GK_MAX_Y,
                 max_speed: float = DUMMY_GK_SPEED) -> None:
        self.line_x = line_x
        self.max_y = max_y
        self.max_speed = max_speed

    def reset(self, seed: Optional[int] = None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        rid = config.controlled_robot_ids[0]
        robot = state.robots_yellow.get(rid)
        ball = state.ball
        if robot is None or ball is None:
            return {rid: RobotIntent()}

        target_y = max(-self.max_y, min(self.max_y, ball.y_m))
        dx = self.line_x - robot.x_m
        dy = target_y - robot.y_m
        vx = max(-0.8, min(0.8, 3.0 * dx))
        vy = 0.0 if abs(dy) < 0.015 else max(-self.max_speed, min(self.max_speed, 3.5 * dy))
        omega = max(-3.0, min(3.0, 4.0 * wrap_pi(math.pi - (robot.heading_rad or math.pi))))
        return {rid: RobotIntent(vx_mps=vx, vy_mps=vy, angular_velocity_rad_s=omega)}


def _sample_striker_feed(
    rng: random.Random,
) -> Tuple[Tuple[float, float], float, Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    px = rng.uniform(*FEEDER_X_RANGE)
    py = rng.uniform(*FEEDER_Y_RANGE)
    tx = rng.uniform(*TARGET_X_RANGE)
    ty = rng.uniform(*TARGET_Y_RANGE)

    # Spawn Striker away from (tx, ty) so it moves to catch the incoming pass
    for _ in range(100):
        sx = rng.uniform(*STRIKER_START_X_RANGE)
        sy = rng.uniform(*STRIKER_START_Y_RANGE)
        if 0.55 <= math.hypot(sx - tx, sy - ty) <= 2.30:
            break

    p_heading = math.atan2(ty - py, tx - px)
    ball_pos = ball_in_front(px, py, p_heading)
    return (px, py), p_heading, ball_pos, (tx, ty), (sx, sy)


def _striker_on_step(state: WorldState, elapsed: float, ref_reason: Optional[str],
                     meta: Dict[str, Any]) -> Optional[Tuple[bool, str]]:
    ball = state.ball
    striker = state.robots_blue.get(1)
    clean = meta.get("blue_ooa", 0) == 0 and meta.get("blue_fouls", 0) == 0

    if ball is not None and striker is not None and inside_area(ball.x_m, ball.y_m, STRIKER_AREA):
        if math.hypot(ball.x_m - striker.x_m, ball.y_m - striker.y_m) <= 0.22:
            meta["sub_metric"] = 1  # Striker successfully caught/touched the pass

    if ref_reason == "goal":
        return (True, "goal") if clean else (False, "blue_foul_or_ooa")

    if ref_reason in ("out_of_bounds", "own_goal", "interception"):
        return False, ref_reason

    if ball is None or ball.vx_mps is None:
        return None

    ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
    # Ball stopped outside Striker's reach (e.g. inside Goalie box > 3.63 or back in midfield < 1.35)
    if elapsed > 1.2 and (ball.x_m > 3.63 or ball.x_m < 1.35) and ball_speed < 0.08:
        still_since = meta.get("still_since")
        if still_since is None:
            meta["still_since"] = elapsed
        elif elapsed - still_since >= 0.80:
            return False, "ball_unreachable"
    else:
        meta["still_since"] = None

    return None


def _build_free(rng: random.Random, factories: StrategyFactories, connection: Any) -> EpisodeSetup:
    (px, py), p_heading, ball_pos, target, (sx, sy) = _sample_striker_feed(rng)
    meta: Dict[str, Any] = {"feed_fired": False}
    feeder = _DummyFeederPasser(connection, target, FEEDER_PASS_SPEED, FEEDER_HOLD_S, meta)

    # Park an inactive Yellow 0 far in the corner of GOALKEEPER_AREA so the goal mouth
    # (-0.50 .. +0.50) is 100% open while StrikerStrategy still sees robots_yellow[0] != None.
    parked_y = 2.55 if target[1] <= 0.0 else -2.55
    robots: List[Tuple[bool, int, float, float, float]] = [
        (False, 0, px, py, math.degrees(p_heading)),
        (False, 1, sx, sy, 180.0),
        (True, 0, 4.40, parked_y, 180.0),
    ]
    controllers = {
        (False, 0): feeder,
        (False, 1): factories.striker(),
        (True, 0): IdleController(),
    }
    return EpisodeSetup(
        robots=robots,
        ball=ball_pos,
        controllers=controllers,
        noisy_slots=((False, 1),),
        timeout_s=FREE_TIMEOUT_S,
        pass_plan_target=target,
        on_step=_striker_on_step,
        meta=meta,
    )


def _build_dummy(rng: random.Random, factories: StrategyFactories, connection: Any) -> EpisodeSetup:
    (px, py), p_heading, ball_pos, target, (sx, sy) = _sample_striker_feed(rng)
    meta: Dict[str, Any] = {"feed_fired": False}
    feeder = _DummyFeederPasser(connection, target, FEEDER_PASS_SPEED, FEEDER_HOLD_S, meta)

    robots = [
        (False, 0, px, py, math.degrees(p_heading)),
        (False, 1, sx, sy, 180.0),
        (True, 0, DUMMY_GK_LINE_X, 0.0, 180.0),
    ]
    controllers = {
        (False, 0): feeder,
        (False, 1): factories.striker(),
        (True, 0): _DummyVerticalGoalie(),
    }
    return EpisodeSetup(
        robots=robots,
        ball=ball_pos,
        controllers=controllers,
        noisy_slots=((False, 1),),
        timeout_s=DUMMY_TIMEOUT_S,
        pass_plan_target=target,
        on_step=_striker_on_step,
        meta=meta,
    )


def _build_vs_goalie(rng: random.Random, factories: StrategyFactories, connection: Any) -> EpisodeSetup:
    (px, py), p_heading, ball_pos, target, (sx, sy) = _sample_striker_feed(rng)
    meta: Dict[str, Any] = {"feed_fired": False}
    feeder = _DummyFeederPasser(connection, target, FEEDER_PASS_SPEED, FEEDER_HOLD_S, meta)

    robots = [
        (False, 0, px, py, math.degrees(p_heading)),
        (False, 1, sx, sy, 180.0),
        (True, 0, GOALKEEPER_START[0], GOALKEEPER_START[1], 180.0),
    ]
    controllers = {
        (False, 0): feeder,
        (False, 1): factories.striker(),
        (True, 0): factories.goalkeeper(),
    }
    return EpisodeSetup(
        robots=robots,
        ball=ball_pos,
        controllers=controllers,
        noisy_slots=((False, 1),),
        timeout_s=VS_GOALIE_TIMEOUT_S,
        pass_plan_target=target,
        on_step=_striker_on_step,
        meta=meta,
    )


STRIKER_SCENARIOS: List[Scenario] = [
    Scenario("striker", "free", "Incoming pass reception and shot into an open goal.", _build_free),
    Scenario("striker", "dummy", "Incoming pass reception and shot against a dummy Goalie following ball y.", _build_dummy),
    Scenario("striker", "vs_goalie", "Single episode against own GoalkeeperStrategy.", _build_vs_goalie),
]
