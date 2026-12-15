from dataclasses import dataclass, replace
from typing import Mapping
import math

from ssl_strategy_api import RobotIntent, TeamConfig, VelocitySource, WorldState
from ssl_strategy_api.helpers import ROBOT_RADIUS_M
from ssl_strategy_api.helpers.state_filter import WorldStateFilter

TEAM_NAME = "Gradient Defenders"
PASSER_ID = 0
STRIKER_ID = 1
GOALIE_ID = 0
INTERCEPTOR_ID = 1

PASSER_AREA = (-3.5, -1.5, -3.0, 3.0)
INTERCEPTOR_AREA = (-1.5, 3.5, -3.0, 3.0)
STRIKER_AREA = (1.5, 3.5, -3.0, 3.0)
FIELD_HALF_WIDTH = 3.0

MAX_MOVE_SPEED = 5.0
MAX_TURN_SPEED = 3.8
MAX_PASS_ANGLE = 0.48
TARGET_Y_MARGIN = 1.05
POS_Y_MARGIN = 0.90
MIN_PASS_SPEED = 3.8
MAX_PASS_SPEED = 4.6
SIDE_SWITCH_MARGIN = 0.20
CATCH_STANDOFF = 0.11

MIN_ALIGNED_STEPS = 6
MIN_HOLD_STEPS_AIMED = 35
MIN_HOLD_STEPS_FORCED = 200
STRIKER_MIN_SHOT_SCORE = 1.25       # Initial required t_goalie / t_ball margin
STRIKER_FORCED_HOLD_STEPS = 200      # Steps before relaxing shot threshold to avoid stalling

BALL_REACH_BEHIND_LINE = 0.12
AIM_POST_Y = 0.42
MAX_STRIKER_SPEED = 5.0
MAX_STRIKER_TURN = 7.5
GOAL_X = 4.5
STRIKER_KICK_SPEED = 5.0

AREA_BRAKE_MARGIN = 0.06
AREA_BRAKE_DECELERATION = 2.5
ROBOT_MAX_SPEED = 2.0
ROBOT_ACCELERATION = 4.0
BALL_DECELERATION = 0.7

def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Closest distance from point P to line segment AB."""
    abx, aby = bx - ax, by - ay
    ab_sq = abx * abx + aby * aby
    if ab_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = clamp(((px - ax) * abx + (py - ay) * aby) / ab_sq, 0.0, 1.0)
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def check_has_ball(robot, ball, max_dist: float = 0.16, max_angle_rad: float = 0.45) -> bool:
    """Geometric fallback for ball possession when infrared is unavailable."""
    if robot is None or ball is None:
        return False
    dx = ball.x_m - robot.x_m
    dy = ball.y_m - robot.y_m
    if math.hypot(dx, dy) > max_dist:
        return False
    return abs(wrap_angle(math.atan2(dy, dx) - robot.heading_rad)) <= max_angle_rad


def guard_area(
    x: float,
    y: float,
    vx: float,
    vy: float,
    area: tuple[float, float, float, float],
    margin: float = 0.25,
    push: float = 1.2,
) -> tuple[float, float]:
    """Keep (x, y) inside `area` using a single inner margin and recovery push."""
    x0, x1, y0, y1 = area
    if x < x0:
        vx = max(vx, push)
    elif x < x0 + margin and vx < 0.0:
        vx = 0.0

    if x > x1:
        vx = min(vx, -push)
    elif x > x1 - margin and vx > 0.0:
        vx = 0.0

    if y < y0:
        vy = max(vy, push)
    elif y < y0 + margin and vy < 0.0:
        vy = 0.0

    if y > y1:
        vy = min(vy, -push)
    elif y > y1 - margin and vy > 0.0:
        vy = 0.0

    return vx, vy


def _limit_axis_velocity(
    pos: float,
    measured_vel: float | None,
    cmd_vel: float,
    low: float,
    high: float,
) -> float:
    room_high = high - pos
    room_low = pos - low
    if room_high <= 0.0:
        return min(cmd_vel, -0.5)
    if room_low <= 0.0:
        return max(cmd_vel, 0.5)

    max_to_high = math.sqrt(2.0 * AREA_BRAKE_DECELERATION * room_high)
    max_to_low = math.sqrt(2.0 * AREA_BRAKE_DECELERATION * room_low)
    cmd_vel = clamp(cmd_vel, -max_to_low, max_to_high)

    if measured_vel is not None:
        if measured_vel > max_to_high:
            return -ROBOT_MAX_SPEED
        if measured_vel < -max_to_low:
            return ROBOT_MAX_SPEED
    return cmd_vel



def pass_catch_score(
    passer,
    catcher,
    kick_speed: float,
    catcher_area: tuple[float, float, float, float] = (1.5, 3.5, -3.0, 3.0),
    catch_radius: float = 0.14,
    area_margin: float = 0.12,
    latency_s: float = 0.03,
) -> float:
    """Return max(t_ball / t_striker) along the kick trajectory inside striker_area.

    Score semantics:
      - > 1.0 : Striker arrives early (e.g. 1.5 = 50% spare time margin)
      - == 1.0: Barely catchable (arrives at exact same instant as ball)
      - < 1.0 : Not enough time to reach any point in striker_area (0.0 if out of bounds / unreachable)
    """
    if passer is None or catcher is None or kick_speed <= 0.0:
        return 0.0

    vx0 = (passer.vx_mps or 0.0) + kick_speed * math.cos(passer.heading_rad)
    vy0 = (passer.vy_mps or 0.0) + kick_speed * math.sin(passer.heading_rad)
    v0 = math.hypot(vx0, vy0)
    if v0 <= 0.2 or vx0 <= 0.1:
        return 0.0

    ux, uy = vx0 / v0, vy0 / v0
    x0, x1, y0, y1 = catcher_area
    ix_min, ix_max = x0 + area_margin, x1 - area_margin
    iy_min, iy_max = y0 + area_margin, y1 - area_margin

    t_stop = v0 / BALL_DECELERATION
    d_stop = (v0 * v0) / (2.0 * BALL_DECELERATION)

    d_enter = max(0.0, (ix_min - passer.x_m) / ux)
    d_exit = min(d_stop, (ix_max - passer.x_m) / ux)
    if d_exit <= d_enter:
        return 0.0

    t_ramp = ROBOT_MAX_SPEED / ROBOT_ACCELERATION
    d_ramp = 0.5 * ROBOT_ACCELERATION * t_ramp * t_ramp

    def catcher_time_to(px: float, py: float) -> float:
        dist = max(0.0, math.hypot(px - catcher.x_m, py - catcher.y_m) - catch_radius)
        if dist <= d_ramp:
            return latency_s + math.sqrt(2.0 * dist / ROBOT_ACCELERATION)
        return latency_s + t_ramp + (dist - d_ramp) / ROBOT_MAX_SPEED

    best_score = 0.0
    samples = 20
    for i in range(samples + 1):
        d = d_enter + (d_exit - d_enter) * (i / samples)
        bx = passer.x_m + ux * d
        by = passer.y_m + uy * d

        if not (iy_min <= by <= iy_max):
            continue

        disc = max(0.0, v0 * v0 - 2.0 * BALL_DECELERATION * d)
        t_ball = (v0 - math.sqrt(disc)) / BALL_DECELERATION
        if t_ball <= 0.0 or t_ball > t_stop:
            continue

        t_catcher = catcher_time_to(bx, by)
        score = t_ball / max(t_catcher, 1e-6)
        if score > best_score:
            best_score = score

    return best_score

def goal_shot_score(
    striker,
    goalie,
    kick_speed: float,
    cand_heading = None,
    latency_s: float = 0.03,
) -> float:
    """Return max(t_goalie / t_ball) along the kick trajectory.

    Score semantics (mirrors pass_catch_score from the shooter's perspective):
      - > 1.0 : Ball crosses the goal line BEFORE the goalie can reach the block point
                (e.g. 1.5 = goalie needs 50% more time than the ball takes)
      - == 1.0: Goalie arrives at the exact instant the ball crosses the goal line (50/50)
      - < 1.0 : Goalie arrives early enough to block the shot (0.0 if shot misses goal / stops short)
    """
    if striker is None or goalie is None or kick_speed <= 0.0:
        return 0.0

    heading = cand_heading if cand_heading is not None else striker.heading_rad
    vx0 = (striker.vx_mps or 0.0) + kick_speed * math.cos(heading)
    vy0 = (striker.vy_mps or 0.0) + kick_speed * math.sin(heading)
    v0 = math.hypot(vx0, vy0)
    if v0 <= 0.2 or vx0 <= 0.1:
        return 0.0

    ux, uy = vx0 / v0, vy0 / v0
    d_goal = (4.5 - striker.x_m) / ux

    # Check if shot stays inside the goal posts (with small safety margin for ball radius)
    y_goal = striker.y_m + uy * d_goal
    if abs(y_goal) >= 0.45:
        return 0.0

    # Exact ball travel time to goal line under constant deceleration: d = v0*t - 0.5*a*t^2
    disc = max(0.0, v0 * v0 - 2.0 * BALL_DECELERATION * d_goal)
    t_ball = (v0 - math.sqrt(disc)) / BALL_DECELERATION
    if t_ball <= 0.0:
        return 0.0

    if goalie is None:
        return 3.0  # Open goal

    # 2. Closest point on the shot ray inside the field where the goalie can intercept
    # Project goalie onto the shot ray, clamped between striker and goal line
    gx_rel = goalie.x_m - striker.x_m
    gy_rel = goalie.y_m - striker.y_m
    d_proj = max(0.0, min(d_goal, gx_rel * ux + gy_rel * uy))

    block_x = striker.x_m + ux * d_proj
    block_y = striker.y_m + uy * d_proj

    # Ball time to reach the goalie's interception point
    disc_block = max(0.0, v0 * v0 - 2.0 * BALL_DECELERATION * d_proj)
    t_ball_block = (v0 - math.sqrt(disc_block)) / BALL_DECELERATION
    if t_ball_block <= 0.0:
        return 0.0

    # 3. Goalie travel time to block point (includes latency, acceleration ramp, and current velocity)
    t_ramp = ROBOT_MAX_SPEED / ROBOT_ACCELERATION
    d_ramp = 0.5 * ROBOT_ACCELERATION * t_ramp * t_ramp

    rx, ry = block_x - goalie.x_m, block_y - goalie.y_m
    raw_dist = math.hypot(rx, ry)
    dist = max(0.0, raw_dist - ROBOT_RADIUS_M)
    if dist == 0.0:
        return 0.0  # Goalie is already blocking the shot line

    # Account for goalie's existing momentum toward the block point
    v_along = ((goalie.vx_mps or 0.0) * rx + (goalie.vy_mps or 0.0) * ry) / raw_dist
    effective_dist = max(0.0, dist - max(0.0, v_along) * 0.15)

    if effective_dist <= d_ramp:
        t_goalie = latency_s + math.sqrt(2.0 * effective_dist / ROBOT_ACCELERATION)
    else:
        t_goalie = latency_s + t_ramp + (effective_dist - d_ramp) / ROBOT_MAX_SPEED

    return t_goalie / t_ball_block


def brake_inside_area(
    robot,
    vx: float,
    vy: float,
    area: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Cap velocity commands so the robot can always brake before leaving `area`."""
    x0, x1, y0, y1 = area
    vx = _limit_axis_velocity(robot.x_m, robot.vx_mps, vx, x0 + AREA_BRAKE_MARGIN, x1 - AREA_BRAKE_MARGIN)
    vy = _limit_axis_velocity(robot.y_m, robot.vy_mps, vy, y0 + AREA_BRAKE_MARGIN, y1 - AREA_BRAKE_MARGIN)
    return vx, vy


@dataclass
class PasserState:
    phase: str = "APPROACH"
    aligned_steps: int = 0
    hold_steps: int = 0
    prev_ball: tuple[float, float] | None = None

    def reset(self) -> None:
        self.phase = "APPROACH"
        self.aligned_steps = 0
        self.hold_steps = 0
        self.prev_ball = None


class PasserStrategy:
    """Collects ball, positions near area edge, aims opposite interceptor, and passes."""

    def __init__(
        self,
        passer_area: tuple[float, float, float, float] = PASSER_AREA,
        striker_area: tuple[float, float, float, float] = STRIKER_AREA,
        min_pass_speed: float = MIN_PASS_SPEED,
        max_pass_speed: float = MAX_PASS_SPEED,
    ):
        self.passer_area = passer_area
        self.striker_area = striker_area
        self.min_pass_speed = min_pass_speed
        self.max_pass_speed = max_pass_speed
        self.state = PasserState()
        self.world_state_filter = WorldStateFilter()
        self.last_intent = RobotIntent()
        self.pass_side_ty: float | None = None

    def reset(self, seed=None) -> None:
        self.state.reset()
        self.world_state_filter.reset()
        self.last_intent = RobotIntent()
        self.pass_side_ty = None

    def _compute_pass_speed(self, state: WorldState, passer, tx: float, ty: float) -> float:
        striker = state.robots_blue.get(STRIKER_ID)
        ref = striker if striker is not None else passer
        dist = math.hypot(tx - ref.x_m, ty - ref.y_m)
        frac = clamp((dist - 0.6) / (2.8 - 0.6), 0.0, 1.0)
        return self.min_pass_speed + frac * (self.max_pass_speed - self.min_pass_speed)

    def _kick_reaches_striker_area(
        self,
        passer,
        kick_speed: float,
        heading_rad: float,
        tx: float | None = None,
        y_margin: float = 0.85,
    ) -> bool:
        if kick_speed <= 0.0:
            return False

        vx = (passer.vx_mps or 0.0) + kick_speed * math.cos(heading_rad)
        vy = (passer.vy_mps or 0.0) + kick_speed * math.sin(heading_rad)
        sx0, sx1, sy0, sy1 = self.striker_area
        if vx <= 0.20 or passer.x_m >= sx0:
            return False

        end_x = tx if tx is not None else (sx1 - 0.30)
        t_end = (end_x - passer.x_m) / vx
        if t_end <= 0.0 or t_end > 2.5:
            return False

        ix0, ix1, _, _ = INTERCEPTOR_AREA
        for i in range(1, 26):
            t = t_end * (i / 25)
            px = passer.x_m + vx * t
            py = passer.y_m + vy * t
            if abs(py) >= FIELD_HALF_WIDTH - 0.55:
                return False
            if ix0 <= px <= ix1 and abs(py) >= FIELD_HALF_WIDTH - 0.65:
                return False
            if px >= sx0 and not ((sy0 + y_margin * 0.75) <= py <= (sy1 - y_margin * 0.75)):
                return False

        y_entry = passer.y_m + vy * ((sx0 - passer.x_m) / vx)
        y_back = passer.y_m + vy * t_end
        return (
            (sy0 + y_margin) <= y_entry <= (sy1 - y_margin)
            and (sy0 + y_margin * 0.75) <= y_back <= (sy1 - y_margin * 0.75)
        )

    def _pick_target(self, state: WorldState) -> tuple[float, float, bool]:
        """Choose a pass target (tx, ty) in striker_area and check if the passing lane is clear."""
        sx0, sx1, sy0, sy1 = self.striker_area

        # Target depth: 0.85 m inside the striker area's front edge (x = 2.35 m), safely away from borders
        tx = clamp(sx0 + 0.85, sx0 + 0.50, sx1 - 0.60)
        # Safe vertical bounds ([-1.95, 1.95]) so passes never risk going out of bounds on the sidelines
        min_ty, max_ty = sy0 + TARGET_Y_MARGIN, sy1 - TARGET_Y_MARGIN

        striker = state.robots_blue.get(STRIKER_ID)
        interceptor = state.robots_yellow.get(INTERCEPTOR_ID)
        ball = state.ball

        # Vertical offset of the interceptor relative to our striker
        offset_y = (
            interceptor.y_m - striker.y_m
            if interceptor is not None and striker is not None
            else None
        )

        # Only switch pass sides if we have no prior target OR the interceptor clearly crossed past the striker
        # (prevents vision noise around offset_y ≈ 0 from oscillating the target every frame)
        if offset_y is not None and (self.pass_side_ty is None or abs(offset_y) > SIDE_SWITCH_MARGIN):
            # Interceptor below striker -> pass high (+y); interceptor above -> pass low (-y)
            ty = max_ty if offset_y < 0.0 else min_ty
        elif self.pass_side_ty is not None:
            # Keep previous side if interceptor vanished for 1 frame or sits inside the deadband
            ty = self.pass_side_ty
        elif interceptor is not None:
            # Fallback if striker is missing: aim to the opposite half of the field from the interceptor
            ty = min_ty if interceptor.y_m >= 0.0 else max_ty
        else:
            # Fallback if interceptor is missing: pass directly to the striker's y-position
            ty = striker.y_m if striker is not None else 0.0

        ty = clamp(ty, min_ty, max_ty)
        self.pass_side_ty = ty  # Persist chosen side for hysteresis on subsequent frames

        # Use current ball position (or passer-area center if vanished) as start of the pass segment
        start_x = ball.x_m if ball is not None else 0.5 * (self.passer_area[0] + self.passer_area[1])
        start_y = ball.y_m if ball is not None else ty

        # Perpendicular distance from the interceptor to the pass line segment (start -> target)
        clearance = (
            seg_dist(interceptor.x_m, interceptor.y_m, start_x, start_y, tx, ty)
            if interceptor is not None
            else 3.0
        )

        # Share chosen target with StrikerStrategy so it can pre-position at (tx, ty)
        return tx, ty, clearance >= 0.50

    def _best_kick_speed(self, state: WorldState, passer) -> tuple[float, float, float]:
        """Search kick speeds in [2.5, 5.0) and pick the one maximizing (striker_score - interceptor_score).

        Returns:
            (best_kick_speed, striker_score, interceptor_score)
        """
        passer = state.robots_blue.get(PASSER_ID)
        striker = state.robots_blue.get(STRIKER_ID)
        interceptor = state.robots_yellow.get(INTERCEPTOR_ID)

        best_spd = self.min_pass_speed
        best_utility = -1e9
        best_s_score = 0.0
        best_i_score = 1.0

        # Iterate over candidate kick speeds: 2.5, 2.6, ..., 5.0 m/s
        for step in range(25, 51):
            spd = step * 0.1

            s_score = pass_catch_score(passer, striker, spd)
            # Skip speeds where the striker cannot reach the ball in time (< 1.0) or ball goes out of bounds (0.0)
            if s_score <= 1.0:
                continue

            i_score = pass_catch_score(passer, interceptor, spd, INTERCEPTOR_AREA)

            # Utility balances high striker catch margin against low interceptor reachability
            utility = s_score - 1.4 * i_score
            if utility > best_utility:
                best_utility = utility
                best_spd = spd
                best_s_score = s_score
                best_i_score = i_score

        return best_spd, best_s_score, best_i_score

    def _update_phase(self, passer, ball, has_ball: bool) -> None:
        if self.state.prev_ball is not None:
            if math.hypot(ball.x_m - self.state.prev_ball[0], ball.y_m - self.state.prev_ball[1]) > 0.7:
                self.state.reset()
        self.state.prev_ball = (ball.x_m, ball.y_m)

        ball_dist = math.hypot(ball.x_m - passer.x_m, ball.y_m - passer.y_m)
        if self.state.phase == "PASS" and not has_ball and ball_dist > 0.30:
            self.state.phase = "APPROACH"
            self.state.aligned_steps = 0
            self.state.hold_steps = 0
        elif self.state.phase == "APPROACH" and has_ball:
            self.state.phase = "PASS"
            self.state.aligned_steps = 0
            self.state.hold_steps = 0

    def _step_approach(self, passer, ball) -> RobotIntent:
        px0, px1, py0, py1 = self.passer_area
        reach = BALL_REACH_BEHIND_LINE
        reachable = (px0 - reach <= ball.x_m <= px1 + reach) and (py0 - reach <= ball.y_m <= py1 + reach)
        edge = AREA_BRAKE_MARGIN + 0.01

        ball_gx = clamp(ball.x_m, px0 + edge, px1 - edge) if reachable else -2.0
        ball_gy = clamp(ball.y_m, py0 + edge, py1 - edge) if reachable else 0.0

        angle_to_ball = math.atan2(ball.y_m - passer.y_m, ball.x_m - passer.x_m)
        angle_err = wrap_angle(angle_to_ball - passer.heading_rad)
        aligned_to_ball = abs(angle_err) <= 0.15  # ~8.5 deg tolerance

        if reachable and not aligned_to_ball:
            # Hold a safe standoff distance behind the ball until facing it
            standoff = 0.24
            gx = clamp(ball.x_m - standoff * math.cos(angle_to_ball), px0 + edge, px1 - edge)
            gy = clamp(ball.y_m - standoff * math.sin(angle_to_ball), py0 + edge, py1 - edge)
        else:
            gx, gy = ball_gx, ball_gy

        dx, dy = gx - passer.x_m, gy - passer.y_m
        dist = math.hypot(dx, dy)
        if dist < 0.03:
            vx, vy = 0.0, 0.0
        else:
            spd = clamp(3.8 * dist, 0.35, MAX_MOVE_SPEED)
            vx, vy = spd * dx / dist, spd * dy / dist

        vx, vy = brake_inside_area(passer, vx, vy, self.passer_area)
        turn = clamp(5.5 * angle_err, -MAX_TURN_SPEED, MAX_TURN_SPEED)
        return RobotIntent(
            vx_mps=vx,
            vy_mps=vy,
            angular_velocity_rad_s=turn,
            dribbler=aligned_to_ball,
            kick_speed_mps=0.0,
        )

    def _step_pass(self, state: WorldState, passer, has_ball: bool) -> RobotIntent:
        self.state.hold_steps += 1
        tx, ty, _ = self._pick_target(state)

        # 1) Find optimal kick speed & catchability scores at current heading
        kick_spd, striker_score, interceptor_score = self._best_kick_speed(state, passer)

        px0, px1, py0, py1 = self.passer_area
        target_x = clamp(px1 - 0.30, px0 + 0.35, px1 - 0.14)
        target_y = clamp(ty, py0 + POS_Y_MARGIN, py1 - POS_Y_MARGIN)

        dx, dy = target_x - passer.x_m, target_y - passer.y_m
        dist_to_pos = math.hypot(dx, dy)
        if dist_to_pos < 0.01:
            vx, vy = 0.0, 0.0
        else:
            move_spd = clamp(3.2 * dist_to_pos, 0.45, MAX_MOVE_SPEED * 0.65)
            vx = move_spd * dx / dist_to_pos
            vy = (move_spd + 1.0) * dy / dist_to_pos

        dx_t, dy_t = tx - passer.x_m, ty - passer.y_m
        dist_t = max(math.hypot(dx_t, dy_t), 1e-6)
        ux, uy = dx_t / dist_t, dy_t / dist_t

        v_perp = (passer.vx_mps or 0.0) * uy - (passer.vy_mps or 0.0) * ux
        lead_offset = math.asin(clamp(v_perp / max(kick_spd, 1e-6), -0.6, 0.6))
        aim_err = wrap_angle(math.atan2(dy_t, dx_t) + lead_offset - passer.heading_rad)

        # 2) Shrinking margins as hold_steps increases (prevents infinite stalling)
        # decay goes from 0.0 -> 1.0 over MIN_HOLD_STEPS_FORCED (50 steps)
        decay = clamp(self.state.hold_steps / max(MIN_HOLD_STEPS_FORCED, 1), 0.0, 1.0)

        # Striker required score shrinks: 1.35 (comfortable margin) -> 0.95 (tight/forced pass)
        min_striker_score = 1.35 - 0.40 * decay
        # Interceptor allowed score grows: 0.70 (clearly beats interceptor) -> 1.2 (accepts contested pass)
        max_interceptor_score = 0.70 + 0.5 * decay

        pass_promising = (striker_score >= min_striker_score) and (interceptor_score <= max_interceptor_score)

        if pass_promising:
            vy = -math.copysign(0.85, dy_t) if abs(dy_t) > 0.10 else 0.0
            vx = clamp(vx, 0.4, 1.8)

        vx, vy = guard_area(passer.x_m, passer.y_m, vx, vy, self.passer_area)
        turn = clamp(6.0 * aim_err, -MAX_TURN_SPEED, MAX_TURN_SPEED)

        if has_ball and pass_promising:
            if self._kick_reaches_striker_area(passer, kick_spd, passer.heading_rad, tx=tx):
                self.state.phase = "APPROACH"
                self.state.aligned_steps = 0
                self.state.hold_steps = 0
                return RobotIntent(
                    vx_mps=vx,
                    vy_mps=vy,
                    angular_velocity_rad_s=turn,
                    dribbler=False,
                    kick_speed_mps=kick_spd,
                )
            self.state.aligned_steps = 0

        return RobotIntent(vx_mps=vx, vy_mps=vy, angular_velocity_rad_s=turn, dribbler=True, kick_speed_mps=0.0)

    def _decide_frame(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        state = self.world_state_filter.update(state)
        passer = state.robots_blue.get(PASSER_ID)
        ball = state.ball
        if passer is None or ball is None:
            return {PASSER_ID: self.last_intent}

        has_ball = check_has_ball(passer, ball)
        self._update_phase(passer, ball, has_ball)

        intent = (
            self._step_approach(passer, ball)
            if self.state.phase == "APPROACH"
            else self._step_pass(state, passer, has_ball)
        )
        return {PASSER_ID: intent}

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        intents = self._decide_frame(state, config)
        robot_id = config.controlled_robot_ids[0]
        self.last_intent = replace(intents[robot_id], kick_speed_mps=0.0)
        return intents


class StrikerStrategy:
    """Stages, intercepts/approaches ball in striker_area, catches, repositions, and shoots."""

    def __init__(self, striker_area: tuple[float, float, float, float] = STRIKER_AREA):
        self.striker_area = striker_area
        self.pass_attempted = False
        self.phase = "MOVE_TO_FREE_AREA"
        self.steady_steps = 0
        self.distance_reposition = 1.0
        self.aim_y = 0.0
        self.world_state_filter = WorldStateFilter()
        self.last_intent = RobotIntent()

    def reset(self, seed=None) -> None:
        self.phase = "MOVE_TO_FREE_AREA"
        self.pass_attempted = False
        self.steady_steps = 0
        self.distance_reposition = 1.0
        self.aim_y = 0.0
        self.world_state_filter.reset()
        self.last_intent = RobotIntent()

    def _move_to_point(self, r, gx: float, gy: float, face_x: float, face_y: float) -> RobotIntent:
        x0, x1, y0, y1 = self.striker_area
        gx = clamp(gx, x0 + 0.30, x1 - 0.25)
        gy = clamp(gy, y0 + 0.35, y1 - 0.35)

        dx, dy = gx - r.x_m, gy - r.y_m
        dist = math.hypot(dx, dy)
        if dist < 0.03:
            vx, vy = 0.0, 0.0
        else:
            gain = 4.2 if dist < 0.25 else 7.5
            spd = clamp(gain * dist, 0.35, MAX_STRIKER_SPEED)
            vx, vy = spd * dx / dist, spd * dy / dist

        vx, vy = brake_inside_area(r, vx, vy, self.striker_area)
        angle_err = wrap_angle(math.atan2(face_y - r.y_m, face_x - r.x_m) - r.heading_rad)
        turn = clamp(7.5 * angle_err, -MAX_STRIKER_TURN, MAX_STRIKER_TURN)
        return RobotIntent(vx_mps=vx, vy_mps=vy, angular_velocity_rad_s=turn, dribbler=True, kick_speed_mps=0.0)

    def _update_phase(self, ball, has_ball: bool) -> None:
        x0, x1, y0, y1 = self.striker_area
        reach = BALL_REACH_BEHIND_LINE
        ball_in_area = (x0 - reach <= ball.x_m <= x1 + reach) and (y0 - reach <= ball.y_m <= y1 + reach)

        bvx = ball.vx_mps or 0.0
        bvy = ball.vy_mps or 0.0
        ball_speed = math.hypot(bvx, bvy)

        if (ball_speed > 0.70 and bvx > 0.35 and ball.x_m >= -1.6) or has_ball:
            self.pass_attempted = True
        elif ball.x_m < PASSER_AREA[1] and ball_speed < 1.0:
            self.pass_attempted = False

        if has_ball:
            self.phase = "ATTACK_AND_SHOOT"
        else:
            self.hold_steps = 0
            if ball_in_area and ball.vx_mps < 0.75:
                self.phase = "APPROACH"
            elif self.pass_attempted:
                self.phase = "POSITION_TO_CATCH"
            else:
                self.phase = "MOVE_TO_FREE_AREA"

    def _best_free_spot(self, state: WorldState, striker, ball) -> tuple[float, float]:
        x0, x1, y0, y1 = self.striker_area
        interceptor = state.robots_yellow.get(INTERCEPTOR_ID)
        goalie = state.robots_yellow.get(GOALIE_ID)

        # Candidate grid inside striker area (stay clear of borders and goalie box)
        xs = (x0 + 0.55, x0 + 1.05, x0 + 1.50)
        ys = (-1.95, -1.20, -0.45, 0.45, 1.20, 1.95)

        best_score = -1e9
        best_spot = (x0 + 0.85, 0.0)

        for cx in xs:
            for cy in ys:
                # 1. Passing-lane clearance from ball -> (cx, cy)
                if interceptor is not None:
                    lane_dist = seg_dist(interceptor.x_m, interceptor.y_m, ball.x_m, ball.y_m, cx, cy)
                    robot_dist = math.hypot(interceptor.x_m - cx, interceptor.y_m - cy)
                    # Heavy penalty if interceptor can block the lane or contest the catch
                    if lane_dist < 0.45 or robot_dist < 0.50:
                        continue
                    score = 2.5 * min(lane_dist, 2.0) + 1.5 * min(robot_dist, 2.5)
                else:
                    score = 0.0

                # 2. Avoid crowding the goalkeeper
                if goalie is not None:
                    score += 0.5 * min(math.hypot(goalie.x_m - cx, goalie.y_m - cy), 2.0)

                # 3. Prefer spots closer to goal & low travel time for striker (hysteresis against jitter)
                travel_dist = math.hypot(cx - striker.x_m, cy - striker.y_m)
                goal_dist = math.hypot(GOAL_X - cx, 0.0 - cy)
                score -= 0.45 * travel_dist
                score -= 0.30 * goal_dist

                if score > best_score:
                    best_score = score
                    best_spot = (cx, cy)

        return best_spot

    def _step_move_to_free_area(self, state: WorldState, striker, ball) -> RobotIntent:
        gx, gy = self._best_free_spot(state, striker, ball)
        return self._move_to_point(striker, gx, gy, ball.x_m, ball.y_m)

    def _step_approach(self, striker, ball) -> RobotIntent:
        dx, dy = ball.x_m - striker.x_m, ball.y_m - striker.y_m
        dist = max(math.hypot(dx, dy), 1e-6)
        angle_err = wrap_angle(math.atan2(dy, dx) - striker.heading_rad)
        speed = clamp(4.0 * dist, 0.3, 2.0)

        vx, vy = brake_inside_area(striker, speed * dx / dist, speed * dy / dist, self.striker_area)
        return RobotIntent(
            vx_mps=vx,
            vy_mps=vy,
            angular_velocity_rad_s=clamp(4.0 * angle_err, -3.0, 3.0),
            dribbler=dist < 0.3,
        )

    def _find_catch_point(self, striker, ball) -> tuple[float, float, float]:
        """Find the earliest point (gx, gy, t_ball) on the decelerating ball path inside striker_area
        that the striker can reach and brake at before the ball arrives.
        """
        x0, x1, y0, y1 = self.striker_area
        margin = AREA_BRAKE_MARGIN + 0.08
        ix_min, ix_max = x0 + margin, x1 - margin
        iy_min, iy_max = y0 + margin, y1 - margin

        bvx = ball.vx_mps or 0.0
        bvy = ball.vy_mps or 0.0
        v0 = math.hypot(bvx, bvy)

        # Fallback if ball is nearly stationary
        if v0 < 0.20:
            gx = clamp(ball.x_m, ix_min, ix_max)
            gy = clamp(ball.y_m, iy_min, iy_max)
            return gx, gy, 0.0

        ux, uy = bvx / v0, bvy / v0
        t_stop = v0 / BALL_DECELERATION
        d_stop = (v0 * v0) / (2.0 * BALL_DECELERATION)

        # Clip ball ray to striker_area x-bounds and maximum roll distance
        if ux > 1e-4:
            d_enter = max(0.0, (ix_min - ball.x_m) / ux)
            d_exit = min(d_stop, (ix_max - ball.x_m) / ux)
        elif ux < -1e-4:
            d_enter = max(0.0, (ix_max - ball.x_m) / ux)
            d_exit = min(d_stop, (ix_min - ball.x_m) / ux)
        else:
            d_enter, d_exit = 0.0, d_stop

        if d_exit <= d_enter:
            gx = clamp(ball.x_m + ux * d_stop, ix_min, ix_max)
            gy = clamp(ball.y_m + uy * d_stop, iy_min, iy_max)
            return gx, gy, t_stop

        # Robot ramp constants (v_max = 2.0 m/s @ a = 4.0 m/s^2 -> 0.5 s over 0.5 m)
        t_ramp = ROBOT_MAX_SPEED / ROBOT_ACCELERATION
        d_ramp = 0.5 * ROBOT_ACCELERATION * t_ramp * t_ramp

        def striker_travel_time(px: float, py: float) -> float:
            # Account for current striker velocity along the vector toward the catch point
            rx, ry = px - striker.x_m, py - striker.y_m
            dist = math.hypot(rx, ry)
            if dist < 0.03:
                return 0.0
            v_along = ((striker.vx_mps or 0.0) * rx + (striker.vy_mps or 0.0) * ry) / dist
            effective_dist = max(0.0, dist - max(0.0, v_along) * 0.15)
            if effective_dist <= d_ramp:
                return math.sqrt(2.0 * effective_dist / ROBOT_ACCELERATION)
            return t_ramp + (effective_dist - d_ramp) / ROBOT_MAX_SPEED

        best_spot = None
        best_margin = -1e9
        samples = 24

        for i in range(samples + 1):
            d = d_enter + (d_exit - d_enter) * (i / samples)
            bx = ball.x_m + ux * d
            by = ball.y_m + uy * d
            if not (iy_min <= by <= iy_max):
                continue

            # Exact ball arrival time under constant deceleration: d = v0*t - 0.5*a*t^2
            disc = max(0.0, v0 * v0 - 2.0 * BALL_DECELERATION * d)
            t_ball = (v0 - math.sqrt(disc)) / BALL_DECELERATION

            # Place robot center slightly behind the ball along its path so the dribbler meets the ball front-on
            gx = clamp(bx - CATCH_STANDOFF * ux, ix_min, ix_max)
            gy = clamp(by - CATCH_STANDOFF * uy, iy_min, iy_max)

            t_robot = striker_travel_time(gx, gy)
            margin_s = t_ball - t_robot

            # Pick the earliest reachable point with >= 0.06s safety buffer; otherwise maximize time margin
            if margin_s >= 0.06:
                return gx, gy, t_ball
            if margin_s > best_margin:
                best_margin = margin_s
                best_spot = (gx, gy, t_ball)

        if best_spot is not None:
            return best_spot

        gx = clamp(ball.x_m + ux * min(d_stop, d_exit), ix_min, ix_max)
        gy = clamp(ball.y_m + uy * min(d_stop, d_exit), iy_min, iy_max)
        return gx, gy, t_stop

    def _step_position_to_catch(self, striker, ball) -> RobotIntent:
        gx, gy, _ = self._find_catch_point(striker, ball)

        dx, dy = gx - striker.x_m, gy - striker.y_m
        dist = math.hypot(dx, dy)

        if dist < 0.02:
            vx, vy = 0.0, 0.0
        else:
            # Braking profile: v_cmd <= sqrt(2 * a_brake * dist) so striker arrives at 0 m/s without bouncing the ball
            v_brake = math.sqrt(2.0 * (ROBOT_ACCELERATION * 0.85) * dist)
            spd = min(ROBOT_MAX_SPEED, v_brake)
            vx, vy = spd * (dx / dist), spd * (dy / dist)

        vx, vy = brake_inside_area(striker, vx, vy, self.striker_area)

        # Face directly into the incoming ball vector so the dribbler absorbs momentum cleanly
        angle_to_ball = math.atan2(ball.y_m - striker.y_m, ball.x_m - striker.x_m)
        angle_err = wrap_angle(angle_to_ball - striker.heading_rad)
        turn = clamp(7.5 * angle_err, -MAX_STRIKER_TURN, MAX_STRIKER_TURN)

        return RobotIntent(
            vx_mps=vx,
            vy_mps=vy,
            angular_velocity_rad_s=turn,
            dribbler=True,
            kick_speed_mps=0.0,
        )

    def _shield_heading(self, striker, interceptor, fallback_heading: float) -> float:
        """Compute a heading that keeps the striker's body between the ball and the interceptor."""
        if interceptor is None:
            return fallback_heading

        away_angle = math.atan2(
            striker.y_m - interceptor.y_m,
            striker.x_m - interceptor.x_m,
        )
        goal_angle = math.atan2(-striker.y_m, GOAL_X - striker.x_m)
        diff = wrap_angle(away_angle - goal_angle)

        shield_offset = clamp(diff, -1.83, 1.83)
        return wrap_angle(goal_angle + shield_offset)

    def _step_carry(self, state: WorldState, striker) -> RobotIntent:
        goalie = state.robots_yellow.get(0)
        if goalie is None:
            return RobotIntent()

        interceptor = state.robots_yellow.get(1)

        dx_rep, dy_rep = 3.0 - striker.x_m, 0.0 - striker.y_m
        self.distance_reposition = max(math.hypot(dx_rep, dy_rep), 1e-6)
        speed = clamp(4.0 * self.distance_reposition, 0.3, 2.0)

        vx, vy = brake_inside_area(
            striker,
            speed * dx_rep / self.distance_reposition,
            speed * dy_rep / self.distance_reposition,
            self.striker_area,
        )

        # Turn body away from the interceptor while carrying if interceptor is close (< 1.6 m)
        goal_angle = math.atan2(-striker.y_m, GOAL_X - striker.x_m)
        if interceptor is not None and math.hypot(interceptor.x_m - striker.x_m, interceptor.y_m - striker.y_m) < 1.6:
            desired_heading = self._shield_heading(striker, interceptor, goal_angle)
        else:
            desired_heading = goal_angle

        angle_err = wrap_angle(desired_heading - striker.heading_rad)

        if self.distance_reposition < 0.4:
            if abs(goalie.y_m) > 1.0:
                self.aim_y = 0.0
            else:
                self.aim_y = 0.35 if goalie.y_m < 0.0 else -0.35

        return RobotIntent(
            vx_mps=vx,
            vy_mps=vy,
            angular_velocity_rad_s=clamp(8.0 * angle_err, -3.0, 3.0),
            dribbler=True,
        )

    def _step_turning(self, state: WorldState, striker) -> RobotIntent:
        goalie = state.robots_yellow.get(GOALIE_ID)
        if goalie is not None:
            self.aim_y = -AIM_POST_Y if goalie.y_m > striker.y_m * 0.3 else AIM_POST_Y

        angle_to_goal = wrap_angle(math.atan2(self.aim_y - striker.y_m, GOAL_X - striker.x_m) - striker.heading_rad)
        speed = math.hypot(striker.vx_mps or 0.0, striker.vy_mps or 0.0)
        turning = abs(striker.angular_velocity_rad_s or 0.0)

        aligned = abs(angle_to_goal) < 0.075
        calm = speed < 0.4 and turning < 1.0
        self.steady_steps = self.steady_steps + 1 if (aligned and calm) else 0

        return RobotIntent(angular_velocity_rad_s=clamp(8.0 * angle_to_goal, -3.0, 3.0), dribbler=True)

    def _step_shooting(self) -> RobotIntent:
        self.steady_steps = 0
        self.distance_reposition = 1.0
        return RobotIntent(
            vx_mps=0.0,
            vy_mps=0.0,
            angular_velocity_rad_s=0.0,
            kick_speed_mps=STRIKER_KICK_SPEED,
            dribbler=False,
        )

    def _best_goal_aim(self, striker, goalie) -> float:
        """Scan candidate y-positions across the goal mouth and return the aim_y with highest goal_shot_score."""
        if goalie is None:
            return 0.0

        best_y = -AIM_POST_Y if goalie.y_m >= 0.0 else AIM_POST_Y
        best_score = -1.0

        # Evaluate 9 targets across [-0.40, +0.40] m using virtual headings
        for i in range(-4, 5):
            cand_y = i * 0.10
            dx = GOAL_X - striker.x_m
            dy = cand_y - striker.y_m
            dist = max(math.hypot(dx, dy), 1e-6)
            ux, uy = dx / dist, dy / dist

            # Compensate heading for striker's current velocity so resultant shot hits cand_y
            v_perp = (striker.vx_mps or 0.0) * uy - (striker.vy_mps or 0.0) * ux
            lead = math.asin(clamp(v_perp / STRIKER_KICK_SPEED, -0.55, 0.55))
            cand_heading = wrap_angle(math.atan2(dy, dx) - lead)

            # Temporarily evaluate goal_shot_score at cand_heading
            score = goal_shot_score(striker, goalie, STRIKER_KICK_SPEED, cand_heading)

            if score > best_score:
                best_score = score
                best_y = cand_y

        return best_y

    def _step_attack_and_shoot(self, state: WorldState, striker) -> RobotIntent:
        """Drive into shooting range while strafing away from goalie/interceptor, aim with lead, and shoot on the move."""
        self.hold_steps += 1
        goalie = state.robots_yellow.get(0)
        interceptor = state.robots_yellow.get(1)
        x0, x1, y0, y1 = self.striker_area

        # 1. Pick optimal target corner based on live goalie kinematics
        self.aim_y = self._best_goal_aim(striker, goalie)

        # 2. Continuous movement: advance to x ≈ 2.95 m and strafe toward the open side to stretch the goalie
        target_x = clamp(x1 - 0.55, x0 + 0.60, x1 - 0.35)
        target_y = clamp(self.aim_y * 2.2, y0 + 0.65, y1 - 0.65)

        dx, dy = target_x - striker.x_m, target_y - striker.y_m
        dist = math.hypot(dx, dy)
        if dist < 0.05:
            vx, vy = 0.0, 0.0
        else:
            # Keep smooth, predictable speed (<= 1.6 m/s) so shot lead compensation remains accurate
            spd = clamp(3.2 * dist, 0.35, 1.6)
            vx, vy = spd * dx / dist, spd * dy / dist

        vx, vy = brake_inside_area(striker, vx, vy, self.striker_area)

        # 3. Velocity-compensated heading toward (GOAL_X, aim_y)
        dx_g, dy_g = GOAL_X - striker.x_m, self.aim_y - striker.y_m
        dist_g = max(math.hypot(dx_g, dy_g), 1e-6)
        ux, uy = dx_g / dist_g, dy_g / dist_g

        v_perp = (striker.vx_mps or 0.0) * uy - (striker.vy_mps or 0.0) * ux
        lead_offset = math.asin(clamp(v_perp / STRIKER_KICK_SPEED, -0.55, 0.55))
        desired_heading = wrap_angle(math.atan2(dy_g, dx_g) - lead_offset)

        # If interceptor is dangerously close (< 0.75 m) and we're still far back (x < 2.2), briefly shield first
        if (
                interceptor is not None
                and striker.x_m < 2.2
                and math.hypot(interceptor.x_m - striker.x_m, interceptor.y_m - striker.y_m) < 0.75
        ):
            desired_heading = self._shield_heading(striker, interceptor, desired_heading)

        angle_err = wrap_angle(desired_heading - striker.heading_rad)
        # Cap angular speed at 3.5 rad/s while dribbling so centrifugal force doesn't lose the ball
        turn = clamp(7.5 * angle_err, -3.5, 3.5)

        # 4. Evaluate actual shot score at the striker's CURRENT heading + velocity
        live_shot_score = goal_shot_score(striker, goalie, STRIKER_KICK_SPEED)

        # Shrinking threshold: starts at 1.25 (clear beat on goalie), relaxes to 0.90 over 45 steps
        decay = clamp(self.hold_steps / STRIKER_FORCED_HOLD_STEPS, 0.0, 1.0)
        required_score = STRIKER_MIN_SHOT_SCORE - 0.35 * decay

        aligned = abs(angle_err) <= 0.08
        in_range = striker.x_m >= (x0 + 0.50)

        if aligned and in_range and live_shot_score >= required_score:
            self.hold_steps = 0
            return RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=0,
                dribbler=False,
                kick_speed_mps=STRIKER_KICK_SPEED,
            )

        return RobotIntent(
            vx_mps=vx,
            vy_mps=vy,
            angular_velocity_rad_s=turn,
            dribbler=True,
            kick_speed_mps=0.0,
        )

    def _decide_frame(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        state = self.world_state_filter.update(state)
        striker = state.robots_blue.get(STRIKER_ID)
        ball = state.ball
        if striker is None or ball is None or ball.velocity_source == VelocitySource.UNAVAILABLE:
            return {STRIKER_ID: self.last_intent}

        has_ball = check_has_ball(striker, ball)
        self._update_phase(ball, has_ball)

        phase_actions = {
            "MOVE_TO_FREE_AREA": lambda: self._step_move_to_free_area(state, striker, ball),
            "POSITION_TO_CATCH": lambda: self._step_position_to_catch(striker, ball),
            "APPROACH": lambda: self._step_approach(striker, ball),
            "ATTACK_AND_SHOOT": lambda: self._step_attack_and_shoot(state, striker)
        }
        return {STRIKER_ID: phase_actions[self.phase]()}

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        intents = self._decide_frame(state, config)
        robot_id = config.controlled_robot_ids[0]
        self.last_intent = replace(intents[robot_id], kick_speed_mps=0.0)
        return intents