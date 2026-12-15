"""Yellow team strategies for Exercise 4: the interceptor and the goalkeeper."""

import math
from typing import Mapping

import numpy as np

from ssl_strategy_api import RobotIntent, TeamColor, TeamConfig, WorldState
from ssl_strategy_api.helpers.state_filter import WorldStateFilter
from ssl_strategy_api.strategies.interceptor_tools import (
    AREA_MAX_X, AREA_MAX_Y, AREA_MIN_Y, MAX_SPEED, TARGET_MARGIN,
    avoid_crashes, clamp_to_area, keep_inside_area, turn_towards, velocity_towards,
)

# Put your team name here. It is shown at the top of the evaluation window.
TEAM_NAME = "Gradient Defenders"

# =====================================================================
# Interceptor (Yellow 1)
# =====================================================================

# --- Ball state ---
BALL_MOVING_MIN_SPEED = 0.5       # m/s, faster than this the ball counts as rolling
BALL_MOVING_CONFIRM_FRAMES = 3    # frames in a row before we trust that a pass is rolling
SLOW_BALL_MAX_SPEED = 1.5         # m/s, slower balls can be collected directly
MIN_DIRECTION_X = 0.1             # x-part of the unit ball direction; smaller = not towards the striker

# --- Cutting a rolling pass ---
TRAJECTORY_SAMPLE_DISTANCE = 0.05 # m between two sampled points on the ball path
ROBOT_REACTION_TIME = 0.2         # s, extra time the robot needs to accelerate and settle

# --- Guarding the striker ---
GUARD_DISTANCE = 0.4              # m between the striker centre and our centre (0.18 = touching)
STRIKER_LOOKAHEAD = 0.0           # s, guard where the striker will be; raise to ~0.3 once robot velocities are filtered


def we_reach_ball_first(ball, robot, blue_robots):
    """True if we are closer to the ball than every blue robot, so we do not fight the passer for it."""
    our_distance = math.hypot(ball.x_m - robot.x_m, ball.y_m - robot.y_m)
    return all(our_distance < math.hypot(ball.x_m - blue.x_m, ball.y_m - blue.y_m)
               for blue in blue_robots)


def target_on_ball_trajectory(ball, robot, end_x):
    """Ball rolls towards the striker side: the point on its path that we reach before the ball.

    Among the reachable points we take the one closest to end_x (the ball is slowest there).
    If no point is reachable we take the one where we arrive least late.
    """
    ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
    direction_x = ball.vx_mps / ball_speed
    direction_y = ball.vy_mps / ball_speed
    if direction_x < MIN_DIRECTION_X:
        return None   # the ball does not roll towards the striker side
    path_length = (end_x - ball.x_m) / direction_x
    if path_length <= 0:
        return None   # the ball has already passed end_x

    furthest_reachable_point = None
    least_late_point, least_lateness = None, math.inf
    for distance_along_path in np.arange(0.0, path_length, TRAJECTORY_SAMPLE_DISTANCE):
        point_x = ball.x_m + distance_along_path * direction_x
        point_y = ball.y_m + distance_along_path * direction_y
        if not AREA_MIN_Y + TARGET_MARGIN < point_y < AREA_MAX_Y - TARGET_MARGIN:
            break   # the ball leaves our area here, later points as well
        # constant ball speed assumed: friction makes the real ball slower, so this is on the safe side
        ball_time = distance_along_path / ball_speed
        robot_time = math.hypot(point_x - robot.x_m, point_y - robot.y_m) / MAX_SPEED + ROBOT_REACTION_TIME
        lateness = robot_time - ball_time   # negative = we are there first
        if lateness <= 0:
            furthest_reachable_point = (point_x, point_y)   # overwritten on purpose: keeps the furthest one
        if lateness < least_lateness:
            least_late_point, least_lateness = (point_x, point_y), lateness

    chosen_point = furthest_reachable_point or least_late_point
    return clamp_to_area(*chosen_point) if chosen_point is not None else None


def guard_target(ball, striker):
    """Stand on the line from the striker to the ball, GUARD_DISTANCE in front of the striker.

    With STRIKER_LOOKAHEAD > 0 we guard the striker's future position, so a pass into its run is covered.
    """
    striker_x = striker.x_m + (striker.vx_mps or 0.0) * STRIKER_LOOKAHEAD
    striker_y = striker.y_m + (striker.vy_mps or 0.0) * STRIKER_LOOKAHEAD
    to_ball_x = ball.x_m - striker_x
    to_ball_y = ball.y_m - striker_y
    distance_to_ball = math.hypot(to_ball_x, to_ball_y)
    if distance_to_ball < 1e-6:
        return clamp_to_area(striker_x, striker_y)
    # never stand behind the ball: at most half the way from the striker to the ball
    guard_distance = min(GUARD_DISTANCE, 0.5 * distance_to_ball)
    return clamp_to_area(striker_x + guard_distance * to_ball_x / distance_to_ball,
                         striker_y + guard_distance * to_ball_y / distance_to_ball)


class InterceptorStrategy:
    """Control yellow robot 1: collect free balls, cut rolling passes, otherwise guard the striker."""

    def __init__(self):
        self.world_state_filter = WorldStateFilter()
        self.reset()

    def reset(self, seed=None) -> None:
        self.world_state_filter.reset()
        self.ball_moving_frames = 0   # frames in a row in which the ball rolled towards the striker side
        self.last_target = None       # kept for frames without ball information
        self.last_intent = RobotIntent()  # repeated when we are missing from a frame

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        state = self.world_state_filter.update(state)
        if not config.controlled_robot_ids:
            return {}
        robot_id = config.controlled_robot_ids[0]
        robot = state.robots_yellow.get(robot_id)
        if robot is None:
            # we are missing from this frame: repeat the last command instead of sending none
            return {robot_id: self.last_intent}

        ball = state.ball
        if ball is None or ball.vx_mps is None:
            # no ball information in this frame: keep driving to the last target
            if self.last_target is None:
                return {robot_id: RobotIntent()}
            target = self.last_target
            look_at = target
        else:
            target = self.choose_target(ball, robot, state.robots_blue)
            look_at = (ball.x_m, ball.y_m)
        self.last_target = target

        other_robots = list(state.robots_blue.values()) + [
            other for other_id, other in state.robots_yellow.items() if other_id != robot_id]
        velocity_x, velocity_y = velocity_towards(robot, *target)
        velocity_x, velocity_y = avoid_crashes(robot, velocity_x, velocity_y, other_robots)
        velocity_x, velocity_y = keep_inside_area(robot, velocity_x, velocity_y)   # always last
        turn_speed = turn_towards(robot, *look_at)
        self.last_intent = RobotIntent(vx_mps=velocity_x, vy_mps=velocity_y,
                                       angular_velocity_rad_s=turn_speed, dribbler=True)
        return {robot_id: self.last_intent}

    def choose_target(self, ball, robot, blue_robots):
        """Pick the target point. The first phase that applies wins."""
        ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
        rolling_towards_striker = ball_speed > BALL_MOVING_MIN_SPEED and ball.vx_mps > 0
        self.ball_moving_frames = self.ball_moving_frames + 1 if rolling_towards_striker else 0
        striker = blue_robots.get(1)

        # Phase 1, collect: a slow ball that we reach before every blue robot
        if ball_speed < SLOW_BALL_MAX_SPEED and we_reach_ball_first(ball, robot, blue_robots.values()):
            return clamp_to_area(ball.x_m, ball.y_m)

        # Phase 2, cut the pass: the ball clearly rolls towards the striker side
        if self.ball_moving_frames >= BALL_MOVING_CONFIRM_FRAMES:
            end_x = striker.x_m - GUARD_DISTANCE if striker is not None else AREA_MAX_X - TARGET_MARGIN
            target = target_on_ball_trajectory(ball, robot, end_x)
            if target is not None:
                return target

        # Phase 3, guard: stand between the ball and the striker
        if striker is not None:
            return guard_target(ball, striker)
        return clamp_to_area(robot.x_m, ball.y_m)   # no striker seen: follow the ball sideways

# =====================================================================
# Dynamic Angle-Narrowing & Striker-Reading Goalkeeper (Yellow 0)
# =====================================================================

GK_MAX_SPEED = 2.0                # m/s, full MotionLimits linear speed
GK_MAX_OMEGA = 3.0                # rad/s, full MotionLimits angular speed
GK_CLEAR_KICK_SPEED = 5.0         # m/s, punch rebounds / loose balls out of the box

GK_KP_POSITION = 5.8              # PD proportional gain for smooth guard positioning
GK_KD_POSITION = 0.30             # PD derivative damping against overshoot
GK_KP_REFLEX = 8.5                # High-urgency gain when an active shot is flying
GK_KD_REFLEX = 0.22
GK_DEADBAND_M = 0.015             # m, position tolerance (1.5 cm)

# Safe box bounds relative to goal_x = +4.5 m (GOALKEEPER_AREA is 3.5 < x < 4.7)
GK_MIN_OFFSET_FROM_GOAL_M = 0.16  # x <= 4.34 m -> never clips goalposts at (4.50, +/-0.50)
GK_MAX_ADVANCE_FROM_GOAL_M = 0.78 # x >= 3.72 m -> 22 cm inside x = 3.50 (0 Out-of-Area!)
GK_STANDBY_OFFSET_M = 0.22        # x = 4.28 m when ball is still in left half
GK_MIN_BALL_STANDOFF_M = 0.55     # base reaction cushion against stationary striker (m)
GK_CHARGE_STANDOFF_GAIN = 0.0     # was 0.32; striker velocity is a raw two-frame estimate in grSim and jumps by ~0.8 m/s at 10 mm noise
GK_MAX_Y_OUT_M = 1.05             # max lateral reach when stepped out in front of goalposts

# Shot, sweep & striker-reading thresholds
GK_SHOT_MIN_VX_MPS = 0.65         # m/s toward goal when ball is free from striker
GK_RELEASED_SHOT_SPEED = 2.15     # m/s (> max robot speed 2.0 -> guaranteed real kick, not dribble!)
GK_DRIBBLE_ATTACH_DIST_M = 0.24   # m, closer than this & <= 2.15 m/s = striker still dribbling
GK_SHOT_GOAL_MARGIN_M = 0.22      # m extra margin around goal posts for shot detection
GK_SWEEP_MAX_BALL_SPEED = 1.10    # m/s, slow ball inside box (not rolling away) -> sweep clear
GK_STRIKER_READ_DIST_M = 0.38     # m, max striker-to-ball distance to trust striker heading
GK_MAX_AIM_BLEND = 0.45           # max weight shifted toward striker's aiming ray

def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _find_closest_attacker(state: WorldState, config: TeamConfig, ball_x: float, ball_y: float):
    """Return the opposing robot closest to the ball (typically Blue 1 Striker)."""
    opponents = (
        state.robots_blue if config.team == TeamColor.YELLOW else state.robots_yellow
    )
    if not opponents:
        return None
    return min(
        opponents.values(),
        key=lambda r: math.hypot(r.x_m - ball_x, r.y_m - ball_y),
    )


def _clamp_goalie_pose(
    tx: float, ty: float, goal_x: float, half_goal_w: float
) -> tuple[float, float]:
    """Clamp canonical target (goal at +goal_x) strictly inside safe goalkeeper bounds."""
    min_x = goal_x - GK_MAX_ADVANCE_FROM_GOAL_M   # 3.72 m (safe margin to 3.50 m border)
    max_x = goal_x - GK_MIN_OFFSET_FROM_GOAL_M    # 4.34 m (safe margin to 4.50 m goalposts)
    clamped_x = float(np.clip(tx, min_x, max_x))

    near_line = clamped_x > (goal_x - 0.20)
    max_y = (half_goal_w - 0.04) if near_line else GK_MAX_Y_OUT_M
    clamped_y = float(np.clip(ty, -max_y, max_y))
    return clamped_x, clamped_y


def _apply_goalie_zone_shield(
    rx: float, ry: float, vx_canon: float, vy_canon: float, goal_x: float, half_wid: float
) -> tuple[float, float]:
    """Kinematic braking shield: guarantees inertia never carries Goalie across x=3.5 or y=+/-3.0."""
    # Front border is at canonical x = goal_x - 1.0 (= 3.50 m). Start braking smoothly before 3.60 m.
    front_stop_line = goal_x - 0.90  # 3.60 m (10 cm inside the 3.50 m foul line)
    if vx_canon < 0.0:
        dist_front = rx - front_stop_line
        if dist_front <= 0.0:
            vx_canon = 2.5 * (-dist_front)  # Active gentle push back inside if drifted past 3.60 m
        else:
            max_out_speed = math.sqrt(2.0 * 3.2 * dist_front)
            vx_canon = max(vx_canon, -max_out_speed)

    # Back border near goal line / posts (canonical x = 4.36 m)
    back_stop_line = goal_x - 0.14  # 4.36 m
    if vx_canon > 0.0:
        dist_back = back_stop_line - rx
        if dist_back <= 0.0:
            vx_canon = -2.5 * (-dist_back)
        else:
            max_back_speed = math.sqrt(2.0 * 3.2 * dist_back)
            vx_canon = min(vx_canon, max_back_speed)

    # Top / bottom field borders (|y| < 3.0 m, keep inside |y| <= 2.80 m)
    y_limit = half_wid - 0.20
    if ry > y_limit - 0.30 and vy_canon > 0.0:
        dist_top = max(0.0, y_limit - ry)
        vy_canon = min(vy_canon, math.sqrt(2.0 * 3.2 * dist_top))
    elif ry < -(y_limit - 0.30) and vy_canon < 0.0:
        dist_bot = max(0.0, ry + y_limit)
        vy_canon = max(vy_canon, -math.sqrt(2.0 * 3.2 * dist_bot))

    return vx_canon, vy_canon


def _cone_bisector_target(
    bx: float,
    by: float,
    goal_x: float,
    half_goal_w: float,
    striker_approach_vx: float = 0.0,
) -> tuple[float, float, float, float]:
    """Compute angle-narrowing position that retreats smoothly if a striker charges too close."""
    dx = max(goal_x - bx, 0.08)
    dy1 = -half_goal_w - by
    dy2 = half_goal_w - by
    d1 = math.hypot(dx, dy1)
    d2 = math.hypot(dx, dy2)

    u1x, u1y = dx / d1, dy1 / d1
    u2x, u2y = dx / d2, dy2 / d2

    bis_x, bis_y = u1x + u2x, u1y + u2y
    bis_norm = max(math.hypot(bis_x, bis_y), 1e-6)
    bis_x /= bis_norm
    bis_y /= bis_norm

    s_goal = dx / max(bis_x, 1e-6)
    anchor_y = float(np.clip(by + s_goal * bis_y, -half_goal_w, half_goal_w))

    # Step out when threat enters zone, BUT keep dynamic reaction cushion as striker closes in!
    threat = float(np.clip((bx - 0.8) / (3.2 - 0.8), 0.0, 1.0))
    desired_depth = 0.20 + 0.56 * threat

    dynamic_standoff = GK_MIN_BALL_STANDOFF_M + GK_CHARGE_STANDOFF_GAIN * max(
        0.0, striker_approach_vx
    )
    max_safe_depth = max(GK_MIN_OFFSET_FROM_GOAL_M, s_goal - dynamic_standoff)
    depth = min(desired_depth, max_safe_depth)

    cone_x = goal_x - depth * bis_x
    cone_y = anchor_y - depth * bis_y
    cone_x, cone_y = _clamp_goalie_pose(cone_x, cone_y, goal_x, half_goal_w)

    frac = float(np.clip((cone_x - bx) / dx, 0.0, 1.0))
    low_y = by + frac * (-half_goal_w - by)
    high_y = by + frac * (half_goal_w - by)
    return cone_x, cone_y, min(low_y, high_y), max(low_y, high_y)

def _blend_striker_heading(
    cone_x: float,
    cone_y: float,
    low_cone_y: float,
    high_cone_y: float,
    bx: float,
    by: float,
    striker_x: float,
    striker_y: float,
    striker_dir_x: float,
    striker_dir_y: float,
    striker_infrared: bool,
    goal_x: float,
    half_goal_w: float,
) -> float:
    """Shift target y toward where the striker's front kicker is pointing before the shot."""
    dist_sb = math.hypot(bx - striker_x, by - striker_y)
    if dist_sb > GK_STRIKER_READ_DIST_M or striker_dir_x <= 0.20:
        return cone_y

    y_aim_goal = by + ((goal_x - bx) / striker_dir_x) * striker_dir_y
    if abs(y_aim_goal) > half_goal_w + 0.25:
        return cone_y

    y_aim_plane = by + ((cone_x - bx) / striker_dir_x) * striker_dir_y
    margin = 0.04
    clamped_aim_y = float(
        np.clip(y_aim_plane, low_cone_y + margin, high_cone_y - margin)
        if (high_cone_y - low_cone_y) > 2 * margin
        else cone_y
    )

    proximity = float(
        np.clip(1.0 - (dist_sb - 0.11) / (GK_STRIKER_READ_DIST_M - 0.11), 0.0, 1.0)
    )
    weight = GK_MAX_AIM_BLEND * proximity
    if striker_infrared:
        weight = min(0.52, weight + 0.10)

    return (1.0 - weight) * cone_y + weight * clamped_aim_y


def _shot_intercept_target(
    rx: float,
    ry: float,
    bx: float,
    by: float,
    bvx: float,
    bvy: float,
    goal_x: float,
    half_goal_w: float,
) -> tuple[float, float]:
    """Compute shortest perpendicular intercept on an incoming shot ray inside safe bounds."""
    b_speed = math.hypot(bvx, bvy)
    ux, uy = bvx / b_speed, bvy / b_speed

    s = (rx - bx) * ux + (ry - by) * uy
    if s > 0.04:
        px = bx + s * ux
        py = by + s * uy
        min_x = goal_x - GK_MAX_ADVANCE_FROM_GOAL_M
        max_x = goal_x - GK_MIN_OFFSET_FROM_GOAL_M
        if min_x <= px <= max_x and abs(py) <= GK_MAX_Y_OUT_M:
            return _clamp_goalie_pose(px, py, goal_x, half_goal_w)

    line_x = goal_x - GK_MIN_OFFSET_FROM_GOAL_M
    t_line = (line_x - bx) / max(bvx, 1e-6)
    pred_y = by + bvy * max(0.0, t_line)
    return _clamp_goalie_pose(
        line_x,
        float(np.clip(pred_y, -(half_goal_w - 0.03), half_goal_w - 0.03)),
        goal_x,
        half_goal_w,
    )


class GoalkeeperStrategy: 
    """ Dynamic cone-bisector, striker-reading, backpedaling, and zone-safe goalkeeper. """

    def __init__(self):
        self.world_state_filter = WorldStateFilter()
        self.reset()

    def reset(self, seed=None) -> None:
        # last world-frame velocity command, repeated when we or the ball are missing from a noisy frame
        self.last_velocity_command_x = 0.0
        self.last_velocity_command_y = 0.0

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        state = self.world_state_filter.update(state)
        if not config.controlled_robot_ids:
            return {}

        robot_id = config.controlled_robot_ids[0]
        robots = (
            state.robots_yellow
            if config.team == TeamColor.YELLOW
            else state.robots_blue
        )
        robot = robots.get(robot_id)
        ball = state.ball
        if robot is None or ball is None:
            # a missing frame must not stop the goalie in the middle of a save: repeat the last command
            return {robot_id: RobotIntent(vx_mps=self.last_velocity_command_x,
                                          vy_mps=self.last_velocity_command_y)}

        def_dir = -config.attack_direction_x  # +1 for Yellow (right goal), -1 for Blue
        goal_x = state.field.length_m / 2.0
        half_wid = state.field.width_m / 2.0
        half_goal_w = state.field.goal_width_m / 2.0

        rx = def_dir * robot.x_m
        ry = robot.y_m
        rvx = def_dir * (robot.vx_mps or 0.0)
        rvy = robot.vy_mps or 0.0

        bx = def_dir * ball.x_m
        by = ball.y_m
        bvx = def_dir * (ball.vx_mps or 0.0)
        bvy = ball.vy_mps or 0.0
        b_speed = math.hypot(bvx, bvy)

        striker = _find_closest_attacker(state, config, ball.x_m, ball.y_m)
        dist_striker_ball = (
            math.hypot(ball.x_m - striker.x_m, ball.y_m - striker.y_m)
            if striker is not None
            else math.inf
        )
        striker_vx_canon = (
            def_dir * (striker.vx_mps or 0.0) if striker is not None else 0.0
        )

        # Distinguish a real released shot from a striker still dribbling the ball!
        striker_dribbling = (
            dist_striker_ball <= GK_DRIBBLE_ATTACH_DIST_M
            and b_speed <= GK_RELEASED_SHOT_SPEED
        )

        urgent_reflex = False

        # --- Mode 1: Released shot flying toward our goal ---
        shot_on_goal = False
        if not striker_dribbling and bvx > GK_SHOT_MIN_VX_MPS and bx < goal_x:
            t_goal = (goal_x - bx) / bvx
            y_at_goal = by + bvy * t_goal
            if t_goal > 0.0 and abs(y_at_goal) <= half_goal_w + GK_SHOT_GOAL_MARGIN_M:
                shot_on_goal = True

        if shot_on_goal:
            tx, ty = _shot_intercept_target(
                rx, ry, bx, by, bvx, bvy, goal_x, half_goal_w
            )
            urgent_reflex = True

        # --- Mode 2: Slow free ball inside our safe box AND NOT rolling away ---
        elif (
            not striker_dribbling
            and (goal_x - GK_MAX_ADVANCE_FROM_GOAL_M + 0.04) < bx < (goal_x - 0.24)
            and abs(by) < 1.05
            and b_speed < GK_SWEEP_MAX_BALL_SPEED
            and bvx >= -0.10
        ):
            clear_dir_y = 0.45 if by >= 0.0 else -0.45
            if rx > bx + 0.05 and abs(ry - by) < 0.16:
                tx, ty = _clamp_goalie_pose(
                    bx - 0.04, by + 0.05 * clear_dir_y, goal_x, half_goal_w
                )
                urgent_reflex = True
            else:
                tx, ty = _clamp_goalie_pose(
                    bx + 0.16, by - 0.05 * clear_dir_y, goal_x, half_goal_w
                )

        # --- Mode 3: Cone Bisector + Retreat Cushion + Striker Heading Fusion ---
        elif bx >= 0.5:
            approach_speed = max(0.0, striker_vx_canon) if dist_striker_ball < 0.45 else 0.0
            cone_x, cone_y, low_y, high_y = _cone_bisector_target(
                bx, by, goal_x, half_goal_w, striker_approach_vx=approach_speed
            )
            if bvx < -0.25 and not striker_dribbling:
                cone_x = max(cone_x, goal_x - 0.35)

            if striker is not None and striker.heading_rad is not None and bvx >= -0.15:
                s_dir_x = def_dir * math.cos(striker.heading_rad)
                s_dir_y = math.sin(striker.heading_rad)
                ty_blended = _blend_striker_heading(
                    cone_x,
                    cone_y,
                    low_y,
                    high_y,
                    bx,
                    by,
                    def_dir * striker.x_m,
                    striker.y_m,
                    s_dir_x,
                    s_dir_y,
                    bool(striker.infrared),
                    goal_x,
                    half_goal_w,
                )
                tx, ty = _clamp_goalie_pose(cone_x, ty_blended, goal_x, half_goal_w)
            else:
                tx, ty = _clamp_goalie_pose(cone_x, cone_y, goal_x, half_goal_w)

        # --- Mode 4: Ball far away in left half -> calm deep standby ---
        else:
            standby_x = goal_x - GK_STANDBY_OFFSET_M
            standby_y = float(np.clip(by * 0.12, -0.32, 0.32))
            tx, ty = _clamp_goalie_pose(standby_x, standby_y, goal_x, half_goal_w)

        # --- PD Linear Velocity Control + Kinematic Zone Shield ---
        err_x = tx - rx
        err_y = ty - ry
        dist = math.hypot(err_x, err_y)
        if dist < GK_DEADBAND_M and math.hypot(rvx, rvy) < 0.15:
            vx_canon, vy_canon = 0.0, 0.0
        else:
            kp = GK_KP_REFLEX if urgent_reflex else GK_KP_POSITION
            kd = GK_KD_REFLEX if urgent_reflex else GK_KD_POSITION
            vx_canon = kp * err_x - kd * rvx
            vy_canon = kp * err_y - kd * rvy
            spd = math.hypot(vx_canon, vy_canon)
            if spd > GK_MAX_SPEED:
                scale = GK_MAX_SPEED / spd
                vx_canon *= scale
                vy_canon *= scale

        vx_canon, vy_canon = _apply_goalie_zone_shield(
            rx, ry, vx_canon, vy_canon, goal_x, half_wid
        )
        vx_world = def_dir * vx_canon
        vy_world = vy_canon

        # --- Ball-Facing Heading Control ---
        raw_ball_angle = math.atan2(by - ry, bx - rx)
        clamped_canon_angle = math.pi + float(
            np.clip(_wrap_pi(raw_ball_angle - math.pi), -1.25, 1.25)
        )
        desired_world_heading = (
            clamped_canon_angle
            if def_dir > 0
            else _wrap_pi(math.pi - clamped_canon_angle)
        )

        omega = 0.0
        if robot.heading_rad is not None:
            head_err = _wrap_pi(desired_world_heading - robot.heading_rad)
            omega = (
                0.0
                if abs(head_err) < math.radians(2.5)
                else float(np.clip(5.0 * head_err, -GK_MAX_OMEGA, GK_MAX_OMEGA))
            )

        # --- Safe Active Punch / Clear Kick ---
        facing_field = (
            robot.heading_rad is not None
            and (def_dir * math.cos(robot.heading_rad)) < -0.25
        )
        ball_in_front = bx < (rx - 0.02)
        dist_rb = math.hypot(bx - rx, by - ry)
        touching_front = bool(robot.infrared) or (
            dist_rb < 0.125
            and robot.heading_rad is not None
            and abs(
                _wrap_pi(
                    math.atan2(ball.y_m - robot.y_m, ball.x_m - robot.x_m)
                    - robot.heading_rad
                )
            )
            < math.radians(22)
        )
        kick_speed = (
            GK_CLEAR_KICK_SPEED
            if (facing_field and ball_in_front and touching_front)
            else 0.0
        )

        self.last_velocity_command_x = vx_world
        self.last_velocity_command_y = vy_world
        return {
            robot_id: RobotIntent(
                vx_mps=vx_world,
                vy_mps=vy_world,
                angular_velocity_rad_s=omega,
                kick_speed_mps=kick_speed,
                dribbler=False,
            )
        }