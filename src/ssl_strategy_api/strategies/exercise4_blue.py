from dataclasses import dataclass, replace
import math
from typing import Mapping

from ssl_strategy_api import RobotIntent, TeamConfig, VelocitySource, WorldState
from ssl_strategy_api.helpers.state_filter import WorldStateFilter

TEAM_NAME = "Gradient Defenders"
PASSER_ID = 0
STRIKER_ID = 1

PASSER_AREA = (-3.5, -1.5, -3.0, 3.0)
STRIKER_AREA = (1.5, 3.5, -3.0, 3.0)
INTERCEPTOR_X_BOUNDS = (-1.5, 1.5)
FIELD_HALF_WIDTH = 3.0

MAX_MOVE_SPEED = 5.0
MAX_TURN_SPEED = 3.8
MAX_PASS_ANGLE = 0.48
TARGET_Y_MARGIN = 1.05
POS_Y_MARGIN = 0.90
MIN_PASS_SPEED = 3.8
MAX_PASS_SPEED = 4.6
SIDE_SWITCH_MARGIN = 0.20

MIN_ALIGNED_STEPS = 6
MIN_HOLD_STEPS_AIMED = 35
MIN_HOLD_STEPS_FORCED = 50

BALL_REACH_BEHIND_LINE = 0.12
AIM_POST_Y = 0.42
MAX_STRIKER_SPEED = 5.0
MAX_STRIKER_TURN = 7.5
GOAL_X = 4.5
STRIKER_KICK_SPEED = 5.0

AREA_BRAKE_MARGIN = 0.06
AREA_BRAKE_DECELERATION = 2.5
ROBOT_MAX_SPEED = 2.0

PASS_PLAN: dict[str, tuple[float, float] | None] = {"target": None}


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

        ix0, ix1 = INTERCEPTOR_X_BOUNDS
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
        sx0, sx1, sy0, sy1 = self.striker_area
        tx = clamp(sx0 + 0.85, sx0 + 0.50, sx1 - 0.60)
        min_ty, max_ty = sy0 + TARGET_Y_MARGIN, sy1 - TARGET_Y_MARGIN

        striker = state.robots_blue.get(STRIKER_ID)
        interceptor = state.robots_yellow.get(1)
        ball = state.ball

        offset_y = (
            interceptor.y_m - striker.y_m
            if interceptor is not None and striker is not None
            else None
        )
        if offset_y is not None and (self.pass_side_ty is None or abs(offset_y) > SIDE_SWITCH_MARGIN):
            ty = max_ty if offset_y < 0.0 else min_ty
        elif self.pass_side_ty is not None:
            ty = self.pass_side_ty
        elif interceptor is not None:
            ty = min_ty if interceptor.y_m >= 0.0 else max_ty
        else:
            ty = striker.y_m if striker is not None else 0.0

        ty = clamp(ty, min_ty, max_ty)
        self.pass_side_ty = ty

        start_x = ball.x_m if ball is not None else 0.5 * (self.passer_area[0] + self.passer_area[1])
        start_y = ball.y_m if ball is not None else ty
        clearance = (
            seg_dist(interceptor.x_m, interceptor.y_m, start_x, start_y, tx, ty)
            if interceptor is not None
            else 3.0
        )
        PASS_PLAN["target"] = (tx, ty)
        return tx, ty, clearance >= 0.50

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
        tx, ty, lane_safe = self._pick_target(state)
        kick_spd = self._compute_pass_speed(state, passer, tx, ty)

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

        in_safe_y = (py0 + POS_Y_MARGIN) <= passer.y_m <= (py1 - POS_Y_MARGIN)
        if abs(aim_err) < 0.25 and lane_safe and in_safe_y:
            vy = -math.copysign(0.85, dy_t) if abs(dy_t) > 0.10 else 0.0
            vx = clamp(vx, 0.4, 1.8)

        vx, vy = guard_area(passer.x_m, passer.y_m, vx, vy, self.passer_area)
        turn = clamp(6.0 * aim_err, -MAX_TURN_SPEED, MAX_TURN_SPEED)

        low_angle = abs(math.atan2(ty - passer.y_m, max(0.2, tx - passer.x_m))) <= MAX_PASS_ANGLE
        aimed = abs(aim_err) <= 0.09
        self.state.aligned_steps = self.state.aligned_steps + 1 if (has_ball and aimed and low_angle) else 0

        near_right_edge = abs(target_x - passer.x_m) <= 0.6
        ready = (
            (self.state.aligned_steps >= MIN_ALIGNED_STEPS and low_angle and near_right_edge)
            or (aimed and self.state.hold_steps >= MIN_HOLD_STEPS_AIMED)
        )

        if has_ball and ready and (lane_safe or self.state.hold_steps >= MIN_HOLD_STEPS_FORCED):
            if self._kick_reaches_striker_area(passer, kick_spd, passer.heading_rad, tx=tx):
                self.state.phase = "APPROACH"
                self.state.aligned_steps = 0
                self.state.hold_steps = 0
                return RobotIntent(vx_mps=vx, vy_mps=vy, angular_velocity_rad_s=turn, dribbler=False, kick_speed_mps=kick_spd)
            self.state.aligned_steps = 0

        return RobotIntent(vx_mps=vx, vy_mps=vy, angular_velocity_rad_s=turn, dribbler=True, kick_speed_mps=0.0)

    def _decide_frame(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        state = self.world_state_filter.update(state)
        pid = config.controlled_robot_ids[0]
        passer = state.robots_blue.get(pid)
        ball = state.ball
        if passer is None or ball is None:
            return {pid: self.last_intent}

        has_ball = check_has_ball(passer, ball)
        self._update_phase(passer, ball, has_ball)

        intent = (
            self._step_approach(passer, ball)
            if self.state.phase == "APPROACH"
            else self._step_pass(state, passer, has_ball)
        )
        return {pid: intent}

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
        elif PASS_PLAN["target"] is not None and ball.x_m < PASSER_AREA[1] and ball_speed < 1.0:
            self.pass_attempted = False

        if has_ball:
            if self.steady_steps >= 2:
                self.phase = "SHOOTING"
            elif self.distance_reposition < 0.4:
                self.phase = "TURNING"
            else:
                self.phase = "CARRY"
        elif ball_in_area:
            self.phase = "APPROACH"
        elif self.pass_attempted:
            self.phase = "POSITION_TO_CATCH"
        else:
            self.phase = "MOVE_TO_FREE_AREA"

    def _step_move_to_free_area(self, state: WorldState, striker, ball) -> RobotIntent:
        if PASS_PLAN["target"] is not None:
            gx, gy = PASS_PLAN["target"]
        else:
            x0, x1, y0, y1 = self.striker_area
            interceptor = state.robots_yellow.get(1)
            gx = clamp(x0 + 0.75, x0 + 0.45, x1 - 0.45)
            gy = ((y0 + 1.5) if interceptor.y_m >= 0.0 else (y1 - 1.5)) if interceptor is not None else 0.0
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

    def _step_position_to_catch(self, striker, ball) -> RobotIntent:
        x0, x1, y0, y1 = self.striker_area
        gx = clamp(x0 + 1.0, x0 + 0.40, x1 - 0.45)
        bvx = ball.vx_mps or 0.0
        bvy = ball.vy_mps or 0.0
        if abs(bvx) > 0.25 and ball.x_m < gx:
            t_cross = clamp((gx - ball.x_m) / bvx, 0.02, 0.85)
            target_y = ball.y_m + bvy * t_cross
        else:
            target_y = ball.y_m
        gy = clamp(target_y, y0 + 0.35, y1 - 0.35)
        return self._move_to_point(striker, gx, gy, ball.x_m, ball.y_m)

    def _step_carry(self, state: WorldState, striker) -> RobotIntent:
        goalie = state.robots_yellow.get(0)
        if goalie is None:
            return RobotIntent()

        dx_rep, dy_rep = 3.0 - striker.x_m, 0.0 - striker.y_m
        self.distance_reposition = max(math.hypot(dx_rep, dy_rep), 1e-6)
        speed = clamp(4.0 * self.distance_reposition, 0.3, 2.0)
        angle_to_goal = wrap_angle(math.atan2(-striker.y_m, GOAL_X - striker.x_m) - striker.heading_rad)

        vx, vy = brake_inside_area(
            striker,
            speed * dx_rep / self.distance_reposition,
            speed * dy_rep / self.distance_reposition,
            self.striker_area,
        )
        if self.distance_reposition < 0.4:
            if abs(goalie.y_m) > 1.0:
                self.aim_y = 0.0
            else:
                self.aim_y = 0.35 if goalie.y_m < 0.0 else -0.35

        return RobotIntent(
            vx_mps=vx,
            vy_mps=vy,
            angular_velocity_rad_s=clamp(8.0 * angle_to_goal, -3.0, 3.0),
            dribbler=True,
        )

    def _step_turning(self, state: WorldState, striker) -> RobotIntent:
        goalie = state.robots_yellow.get(0)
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

    def _decide_frame(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        state = self.world_state_filter.update(state)
        sid = config.controlled_robot_ids[0]
        striker = state.robots_blue.get(sid)
        ball = state.ball
        if striker is None or ball is None or ball.velocity_source == VelocitySource.UNAVAILABLE:
            return {sid: self.last_intent}

        has_ball = check_has_ball(striker, ball)
        self._update_phase(ball, has_ball)

        phase_actions = {
            "MOVE_TO_FREE_AREA": lambda: self._step_move_to_free_area(state, striker, ball),
            "APPROACH": lambda: self._step_approach(striker, ball),
            "POSITION_TO_CATCH": lambda: self._step_position_to_catch(striker, ball),
            "CARRY": lambda: self._step_carry(state, striker),
            "TURNING": lambda: self._step_turning(state, striker),
            "SHOOTING": self._step_shooting,
        }
        return {sid: phase_actions[self.phase]()}

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        intents = self._decide_frame(state, config)
        robot_id = config.controlled_robot_ids[0]
        self.last_intent = replace(intents[robot_id], kick_speed_mps=0.0)
        return intents