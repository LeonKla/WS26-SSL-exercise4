"""Passer (Blue 0) episode test scenarios: free, dummy, vs_interceptor."""

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ssl_strategy_api.helpers.exercise4_rules import (
    GOALKEEPER_START,
    Layout,
    ROBOT_RADIUS_M,
    STRIKER_AREA,
    inside_area,
    sample_ball_near_passer,
    sample_layout,
)
from ssl_strategy_api.models import RobotIntent, TeamConfig, WorldState
from ssl_strategy_api.strategies import exercise4_blue
from ssl_strategy_api.tests.harness import (
    EpisodeSetup,
    IdleController,
    Scenario,
    StrategyFactories,
    wrap_pi,
)

PASSER_X_RANGE = (-3.20, -1.80)
PASSER_Y_RANGE = (-2.45, 2.45)
# Inner ball margin for free/dummy so the ball never spawns 2 cm from the outer wall
PASSER_BALL_SPAWN_AREA = (-3.30, -1.65, -2.70, 2.70)
RECEIVER_X_RANGE = (1.85, 3.05)
RECEIVER_Y_RANGE = (-2.35, 2.35)

DUMMY_INT_X_RANGE = (-0.40, 0.60)
DUMMY_INT_Y_RANGE = (-1.80, 1.80)
DUMMY_INT_SPEED = 1.40

FREE_TIMEOUT_S = 6.0
DUMMY_TIMEOUT_S = 6.5
VS_INT_TIMEOUT_S = 7.0


class _DummyPassPlanReceiver:
    """Follows PASS_PLAN['target'] inside STRIKER_AREA and steps onto incoming passes."""

    def __init__(self, fallback_spot: Tuple[float, float], max_speed: float = 1.75) -> None:
        self.fallback_x, self.fallback_y = fallback_spot
        self.max_speed = max_speed

    def reset(self, seed: Optional[int] = None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        rid = config.controlled_robot_ids[0]
        robot = state.robots_blue.get(rid)
        ball = state.ball
        if robot is None:
            return {rid: RobotIntent()}

        pass_plan = getattr(exercise4_blue, "PASS_PLAN", None)
        planned = pass_plan.get("target") if isinstance(pass_plan, dict) else None
        gx, gy = planned if planned is not None else (self.fallback_x, self.fallback_y)
        gx = max(1.75, min(3.25, gx))
        gy = max(-2.65, min(2.65, gy))

        if ball is not None and ball.vx_mps is not None and ball.vx_mps > 0.65 and ball.x_m < gx:
            t_hit = (gx - ball.x_m) / ball.vx_mps
            if 0.0 < t_hit < 1.8:
                gy = max(-2.70, min(2.70, ball.y_m + (ball.vy_mps or 0.0) * t_hit))

        dx, dy = gx - robot.x_m, gy - robot.y_m
        dist = math.hypot(dx, dy)
        if dist < 0.03:
            vx, vy = 0.0, 0.0
        else:
            spd = min(self.max_speed, 3.5 * dist)
            vx, vy = spd * dx / dist, spd * dy / dist

        face_x = ball.x_m if ball is not None else -2.0
        face_y = ball.y_m if ball is not None else robot.y_m
        omega = max(-3.0, min(3.0, 6.0 * wrap_pi(math.atan2(face_y - robot.y_m, face_x - robot.x_m) - (robot.heading_rad or 0.0))))
        return {rid: RobotIntent(vx_mps=vx, vy_mps=vy, angular_velocity_rad_s=omega, dribbler=True)}


class _DummyVerticalInterceptor:
    """Moves strictly up and down along its spawn x-line following ball.y_m."""

    def __init__(self, line_x: float, max_speed: float = DUMMY_INT_SPEED) -> None:
        self.line_x = line_x
        self.max_speed = max_speed

    def reset(self, seed: Optional[int] = None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        rid = config.controlled_robot_ids[0]
        robot = state.robots_yellow.get(rid)
        ball = state.ball
        if robot is None or ball is None:
            return {rid: RobotIntent()}

        target_y = max(-2.70, min(2.70, ball.y_m))
        dx = self.line_x - robot.x_m
        dy = target_y - robot.y_m
        vx = max(-0.8, min(0.8, 3.0 * dx))
        vy = 0.0 if abs(dy) < 0.02 else max(-self.max_speed, min(self.max_speed, 3.5 * dy))

        face = math.atan2(ball.y_m - robot.y_m, ball.x_m - robot.x_m)
        omega = max(-3.0, min(3.0, 5.0 * wrap_pi(face - (robot.heading_rad or 0.0))))
        return {rid: RobotIntent(vx_mps=vx, vy_mps=vy, angular_velocity_rad_s=omega, dribbler=True)}


def _sample_passer_and_ball(
    rng: random.Random, others: List[Tuple[float, float]]
) -> Tuple[Tuple[float, float], float, Tuple[float, float]]:
    for _ in range(500):
        px = rng.uniform(*PASSER_X_RANGE)
        py = rng.uniform(*PASSER_Y_RANGE)
        if any(math.hypot(px - ox, py - oy) <= 2.2 * ROBOT_RADIUS_M for ox, oy in others):
            continue
        ball = sample_ball_near_passer(rng, (px, py), [(px, py)] + others, inside=PASSER_BALL_SPAWN_AREA)
        if ball is not None:
            # Match official Exercise 3 & 4 start heading (0.0 deg facing +x)
            return (px, py), Layout.PASSER_HEADING, ball
    raise RuntimeError("Could not sample valid Passer + ball layout")


def _passer_on_step(state: WorldState, elapsed: float, ref_reason: Optional[str],
                    meta: Dict[str, Any]) -> Optional[Tuple[bool, str]]:
    ball = state.ball
    striker = state.robots_blue.get(1)
    clean = meta.get("blue_ooa", 0) == 0 and meta.get("blue_fouls", 0) == 0

    if ref_reason in ("interception", "out_of_bounds", "own_goal"):
        return False, ref_reason
    if ref_reason == "stationary":
        return False, "ball_stuck_outside_zone"
    if ref_reason == "goal":
        meta["sub_metric"] = 1
        return (True, "goal") if clean else (False, "blue_foul_or_ooa")

    if ball is None:
        return None

    if inside_area(ball.x_m, ball.y_m, STRIKER_AREA):
        if meta.get("entered_zone_at") is None:
            meta["entered_zone_at"] = elapsed

        if striker is not None and math.hypot(ball.x_m - striker.x_m, ball.y_m - striker.y_m) <= 0.24:
            meta["sub_metric"] = 1
            return (True, "pass_received") if clean else (False, "blue_foul_or_ooa")

        # Give receiver up to 0.55s to touch the ball for sub_metric=1; still inside zone = completed pass
        if elapsed - meta["entered_zone_at"] >= 0.55:
            return (True, "entered_striker_area") if clean else (False, "blue_foul_or_ooa")
    elif ball.vx_mps is not None and -1.38 < ball.x_m < 1.50:
        # Ball stopped dead in midfield out of Passer's reach (and no Interceptor picked it up)
        if math.hypot(ball.vx_mps, ball.vy_mps) < 0.06:
            mid_still = meta.get("mid_still_since")
            if mid_still is None:
                meta["mid_still_since"] = elapsed
            elif elapsed - mid_still >= 1.20:
                return False, "pass_short_stopped"
        else:
            meta["mid_still_since"] = None

    return None


def _passer_on_timeout(state: WorldState, meta: Dict[str, Any]) -> Tuple[bool, str]:
    clean = meta.get("blue_ooa", 0) == 0 and meta.get("blue_fouls", 0) == 0
    ball = state.ball
    if ball is not None and inside_area(ball.x_m, ball.y_m, STRIKER_AREA):
        return (True, "entered_striker_area") if clean else (False, "blue_foul_or_ooa")
    return False, "timeout"


def _build_free(rng: random.Random, factories: StrategyFactories, connection: Any) -> EpisodeSetup:
    rx = rng.uniform(*RECEIVER_X_RANGE)
    ry = rng.uniform(*RECEIVER_Y_RANGE)
    (px, py), p_deg, ball_pos = _sample_passer_and_ball(rng, [(rx, ry)])

    meta: Dict[str, Any] = {"on_timeout": _passer_on_timeout}
    robots: List[Tuple[bool, int, float, float, float]] = [
        (False, 0, px, py, p_deg),
        (False, 1, rx, ry, 180.0),
    ]
    controllers = {
        (False, 0): factories.passer(),
        (False, 1): _DummyPassPlanReceiver((rx, ry)),
    }
    return EpisodeSetup(
        robots=robots,
        ball=ball_pos,
        controllers=controllers,
        noisy_slots=((False, 0),),
        timeout_s=FREE_TIMEOUT_S,
        on_step=_passer_on_step,
        meta=meta,
    )


def _build_dummy(rng: random.Random, factories: StrategyFactories, connection: Any) -> EpisodeSetup:
    rx = rng.uniform(*RECEIVER_X_RANGE)
    ry = rng.uniform(*RECEIVER_Y_RANGE)
    ix = rng.uniform(*DUMMY_INT_X_RANGE)
    iy = rng.uniform(*DUMMY_INT_Y_RANGE)
    (px, py), p_deg, ball_pos = _sample_passer_and_ball(rng, [(rx, ry), (ix, iy)])

    meta: Dict[str, Any] = {"on_timeout": _passer_on_timeout}
    robots = [
        (False, 0, px, py, p_deg),
        (False, 1, rx, ry, 180.0),
        (True, 1, ix, iy, 180.0),
    ]
    controllers = {
        (False, 0): factories.passer(),
        (False, 1): _DummyPassPlanReceiver((rx, ry)),
        (True, 1): _DummyVerticalInterceptor(ix),
    }
    return EpisodeSetup(
        robots=robots,
        ball=ball_pos,
        controllers=controllers,
        noisy_slots=((False, 0),),
        timeout_s=DUMMY_TIMEOUT_S,
        on_step=_passer_on_step,
        meta=meta,
    )


def _build_vs_interceptor(rng: random.Random, factories: StrategyFactories, connection: Any) -> EpisodeSetup:
    layout = sample_layout(rng)
    meta: Dict[str, Any] = {"on_timeout": _passer_on_timeout}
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
        noisy_slots=((False, 0),),
        timeout_s=VS_INT_TIMEOUT_S,
        on_step=_passer_on_step,
        meta=meta,
    )


PASSER_SCENARIOS: List[Scenario] = [
    Scenario("passer", "free", "Passer pickup and pass into Striker area without an Interceptor.", _build_free),
    Scenario("passer", "dummy", "Passer against a dummy Interceptor following ball y up and down.", _build_dummy),
    Scenario("passer", "vs_interceptor", "Single episode against own InterceptorStrategy + StrikerStrategy.", _build_vs_interceptor),
]
