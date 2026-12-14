"""Motion and geometry helpers for the interceptor (yellow robot 1) in Exercise 4."""

import math

# --- Area the interceptor may use (robot centre, metres) ---
AREA_MIN_X = -3.5
AREA_MAX_X = 3.5
AREA_MIN_Y = -3.0
AREA_MAX_Y = 3.0
TARGET_MARGIN = 0.15            # target points stay this far inside the area border
BRAKE_MARGIN = 0.06             # the robot centre may get this close to the border
BRAKE_DECELERATION = 2.5        # m/s^2, braking we can rely on (the simulated robot reaches about 3)

# --- Driving ---
MAX_SPEED = 2.0                 # m/s, upper limit of MotionLimits
POSITION_GAIN = 3.0             # commanded speed per metre of distance to the target
POSITION_TOLERANCE = 0.02       # m, closer than this counts as arrived

# --- Turning ---
MAX_TURN_SPEED = 3.0            # rad/s, upper limit of MotionLimits
TURN_GAIN = 4.0                 # commanded turn speed per radian of heading error
TURN_TOLERANCE = math.radians(3)

# --- Crash avoidance (foul rule: closing speed above 1.5 m/s) ---
TOUCHING_DISTANCE = 0.18        # m, centres of two touching robots (radius 0.09 each)
AVOID_RADIUS = 0.5              # m, robots closer than this limit our approach speed
MAX_CLOSING_SPEED = 1.0         # m/s, allowed approach speed at AVOID_RADIUS, shrinks to 0 at contact


def wrap_angle(angle):
    """Map an angle to the range -pi .. pi."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clamp_to_area(target_x, target_y):
    """Move a target point inside the interceptor area, with a margin to the border."""
    clamped_x = min(max(target_x, AREA_MIN_X + TARGET_MARGIN), AREA_MAX_X - TARGET_MARGIN)
    clamped_y = min(max(target_y, AREA_MIN_Y + TARGET_MARGIN), AREA_MAX_Y - TARGET_MARGIN)
    return float(clamped_x), float(clamped_y)


def velocity_towards(robot, target_x, target_y):
    """P-controller: speed grows with the distance to the target, capped at MAX_SPEED.

    The cap applies to the length of the velocity vector, so the robot drives straight at the target.
    """
    error_x = target_x - robot.x_m
    error_y = target_y - robot.y_m
    distance_to_target = math.hypot(error_x, error_y)
    if distance_to_target < POSITION_TOLERANCE:
        return 0.0, 0.0
    speed = min(POSITION_GAIN * distance_to_target, MAX_SPEED)
    return speed * error_x / distance_to_target, speed * error_y / distance_to_target


def avoid_crashes(robot, velocity_x, velocity_y, other_robots):
    """Limit the speed towards every nearby robot and keep the sideways part of the velocity."""
    for other in other_robots:
        offset_x = other.x_m - robot.x_m
        offset_y = other.y_m - robot.y_m
        distance = math.hypot(offset_x, offset_y)
        if distance >= AVOID_RADIUS or distance == 0.0:
            continue
        towards_x = offset_x / distance
        towards_y = offset_y / distance
        # part of our velocity that points at the other robot
        closing_speed = velocity_x * towards_x + velocity_y * towards_y
        # the allowed closing speed shrinks linearly to 0 when the robots touch
        free_share = max(0.0, (distance - TOUCHING_DISTANCE) / (AVOID_RADIUS - TOUCHING_DISTANCE))
        allowed_closing_speed = MAX_CLOSING_SPEED * free_share
        if closing_speed > allowed_closing_speed:
            excess_speed = closing_speed - allowed_closing_speed
            velocity_x -= excess_speed * towards_x
            velocity_y -= excess_speed * towards_y
    return velocity_x, velocity_y


def limit_axis_velocity(position, measured_velocity, commanded_velocity, low, high):
    """Cap the velocity on one axis so that the robot can always stop before low / high."""
    room_to_high = high - position
    room_to_low = position - low
    if room_to_high <= 0.0:
        return min(commanded_velocity, -0.5)      # already past the soft border: push back inside
    if room_to_low <= 0.0:
        return max(commanded_velocity, 0.5)
    # the braking distance v^2 / (2a) must fit into the remaining room
    max_speed_to_high = math.sqrt(2.0 * BRAKE_DECELERATION * room_to_high)
    max_speed_to_low = math.sqrt(2.0 * BRAKE_DECELERATION * room_to_low)
    commanded_velocity = min(max(commanded_velocity, -max_speed_to_low), max_speed_to_high)
    # the robot already moves faster than it can brake (e.g. it slides while turning): brake hard
    if measured_velocity is not None and measured_velocity > max_speed_to_high:
        commanded_velocity = -MAX_SPEED
    if measured_velocity is not None and measured_velocity < -max_speed_to_low:
        commanded_velocity = MAX_SPEED
    return commanded_velocity


def keep_inside_area(robot, velocity_x, velocity_y):
    """Applied last to every move command: the robot can always brake before it leaves its area."""
    velocity_x = limit_axis_velocity(robot.x_m, robot.vx_mps, velocity_x,
                                     AREA_MIN_X + BRAKE_MARGIN, AREA_MAX_X - BRAKE_MARGIN)
    velocity_y = limit_axis_velocity(robot.y_m, robot.vy_mps, velocity_y,
                                     AREA_MIN_Y + BRAKE_MARGIN, AREA_MAX_Y - BRAKE_MARGIN)
    return velocity_x, velocity_y


def turn_towards(robot, point_x, point_y):
    """P-controller for the heading: turn the kicker side towards a point."""
    if robot.heading_rad is None:
        return 0.0
    heading_error = wrap_angle(math.atan2(point_y - robot.y_m, point_x - robot.x_m) - robot.heading_rad)
    if abs(heading_error) < TURN_TOLERANCE:
        return 0.0
    return max(-MAX_TURN_SPEED, min(MAX_TURN_SPEED, TURN_GAIN * heading_error))