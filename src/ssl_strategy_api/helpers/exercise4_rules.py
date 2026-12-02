"""Exercise 4 rules that work on a ``WorldState`` and need no simulator.

The rSoccer runners implement the same rules inside their gym environment. The grSim
runners have no environment, so they use this module instead. Everything here is based on
time in seconds (not steps), because grSim delivers vision frames at its own rate.
"""

from dataclasses import dataclass
from math import cos, hypot, pi, sin
from random import Random
from typing import Dict, Optional, Tuple

from ssl_strategy_api.models import RobotState, TeamColor, TeamConfig, WorldState

Area = Tuple[float, float, float, float]   # min_x, max_x, min_y, max_y (centre coordinates)

# These are centre-coordinate bounds, not physical walls.
PASSER_AREA: Area = (-3.5, -1.5, -3.0, 3.0)
STRIKER_AREA: Area = (1.5, 3.5, -3.0, 3.0)
INTERCEPTOR_AREA: Area = (-1.5, 1.5, -3.0, 3.0)            # spawn area only
INTERCEPTOR_ALLOWED_AREA: Area = (-3.5, 3.5, -3.0, 3.0)    # leaving it is out of area
GOALKEEPER_AREA: Area = (3.5, 4.7, -3.0, 3.0)
RESTRICTED_AREAS: Dict[Tuple[bool, int], Area] = {      # (is_yellow, robot id) -> area
    (False, 0): PASSER_AREA,
    (False, 1): STRIKER_AREA,
    (True, 0): GOALKEEPER_AREA,
    (True, 1): INTERCEPTOR_ALLOWED_AREA,
}

GOALKEEPER_START = (4.3, 0.0)
ROBOT_RADIUS_M = 0.09
BALL_RADIUS_M = 0.0215
BALL_MAX_DISTANCE_M = 0.3            # the ball starts within this distance of the passer

STUCK_SECONDS = 2.0                  # stationary ball, only when x < -3.5 or x > 3.5
STUCK_SPEED_MPS = 0.06
STATIONARY_X_LIMIT = 3.5
POSSESSION_DISTANCE_M = 0.15         # interception
POSSESSION_RELATIVE_SPEED_MPS = 0.4
POSSESSION_SECONDS = 0.25
LONG_STATIONARY_SECONDS = 10.0       # stationary anywhere on the field
OUT_OF_AREA_INTERVAL_SECONDS = 2.0

PASSER_CONFIG = TeamConfig(TeamColor.BLUE, (0,), 1)
STRIKER_CONFIG = TeamConfig(TeamColor.BLUE, (1,), 1)
GOALKEEPER_CONFIG = TeamConfig(TeamColor.YELLOW, (0,), -1)
INTERCEPTOR_CONFIG = TeamConfig(TeamColor.YELLOW, (1,), -1)


def inside_area(x: float, y: float, area: Area) -> bool:
    return area[0] < x < area[1] and area[2] < y < area[3]


@dataclass(frozen=True)
class Layout:
    """Initial centre positions (metres) of the four robots and the ball."""

    passer: Tuple[float, float]
    striker: Tuple[float, float]
    interceptor: Tuple[float, float]
    goalkeeper: Tuple[float, float]
    ball: Tuple[float, float]

    # Initial headings in degrees (as in the rSoccer runner).
    PASSER_HEADING = 0.0
    STRIKER_HEADING = 0.0
    GOALKEEPER_HEADING = 180.0
    INTERCEPTOR_HEADING = 180.0


def _sample_point(rng: Random, area: Area) -> Tuple[float, float]:
    epsilon = 1e-6
    return (rng.uniform(area[0] + epsilon, area[1] - epsilon),
            rng.uniform(area[2] + epsilon, area[3] - epsilon))


def sample_ball_near_passer(rng: Random, passer: Tuple[float, float], others,
                            inside: Optional[Area] = PASSER_AREA) -> Optional[Tuple[float, float]]:
    """Random point within ``BALL_MAX_DISTANCE_M`` of the passer that overlaps no robot.

    ``others`` are (x, y) centres of all robots. If ``inside`` is given the point must also
    lie inside that area. Returns None when no valid point is found.
    """
    clearance = ROBOT_RADIUS_M + BALL_RADIUS_M
    for _ in range(500):
        angle = rng.uniform(-pi, pi)
        distance = rng.uniform(clearance + 0.01, BALL_MAX_DISTANCE_M)
        x, y = passer[0] + distance * cos(angle), passer[1] + distance * sin(angle)
        if inside is not None and not inside_area(x, y, inside):
            continue
        if all(hypot(x - ox, y - oy) >= clearance for ox, oy in others):
            return x, y
    return None


def sample_layout(rng: Random) -> Layout:
    """Random start: every robot inside its own area, no overlaps, ball next to the passer."""
    for _ in range(1000):
        passer = _sample_point(rng, PASSER_AREA)
        striker = _sample_point(rng, STRIKER_AREA)
        interceptor = _sample_point(rng, INTERCEPTOR_AREA)
        robots = [passer, striker, interceptor, GOALKEEPER_START]
        if any(hypot(a[0] - b[0], a[1] - b[1]) <= 2 * ROBOT_RADIUS_M
               for i, a in enumerate(robots) for b in robots[i + 1:]):
            continue
        ball = sample_ball_near_passer(rng, passer, robots)
        if ball is not None:
            return Layout(passer, striker, interceptor, GOALKEEPER_START, ball)
    raise RuntimeError("could not sample a valid Exercise 4 layout")


class Exercise4Referee:
    """Decide when the evaluation ball must be respawned.

    ``update`` returns None, or one of: ``goal``, ``own_goal``, ``out_of_bounds``,
    ``interception``, ``stationary``.
    """

    def __init__(self, long_stationary_seconds: Optional[float] = LONG_STATIONARY_SECONDS) -> None:
        self.long_stationary_seconds = long_stationary_seconds
        self.reset(0.0)

    def reset(self, now: float) -> None:
        self._possession_since: Optional[float] = None
        self._still_outside_since: Optional[float] = None
        self._still_since: Optional[float] = None

    def update(self, state: WorldState, now: float) -> Optional[str]:
        ball = state.ball
        if ball is None:
            return None
        half_length = state.field.length_m / 2
        half_width = state.field.width_m / 2
        if abs(ball.x_m) >= half_length and abs(ball.y_m) <= state.field.goal_width_m / 2:
            return "goal" if ball.x_m > 0 else "own_goal"
        if abs(ball.x_m) >= half_length or abs(ball.y_m) >= half_width:
            return "out_of_bounds"

        has_velocity = ball.vx_mps is not None and ball.vy_mps is not None
        interceptor = state.robots_yellow.get(1)
        has_ball = (has_velocity and interceptor is not None and interceptor.vx_mps is not None
                    and hypot(ball.x_m - interceptor.x_m, ball.y_m - interceptor.y_m) < POSSESSION_DISTANCE_M
                    and hypot(ball.vx_mps - interceptor.vx_mps, ball.vy_mps - interceptor.vy_mps)
                    <= POSSESSION_RELATIVE_SPEED_MPS)
        if not has_ball:
            self._possession_since = None
        elif self._possession_since is None:
            self._possession_since = now
        if self._possession_since is not None and now - self._possession_since >= POSSESSION_SECONDS:
            return "interception"

        still = has_velocity and hypot(ball.vx_mps, ball.vy_mps) < STUCK_SPEED_MPS
        outside = ball.x_m < -STATIONARY_X_LIMIT or ball.x_m > STATIONARY_X_LIMIT
        self._still_outside_since = (self._still_outside_since if self._still_outside_since is not None
                                     else now) if still and outside else None
        self._still_since = (self._still_since if self._still_since is not None else now) if still else None
        if self._still_outside_since is not None and now - self._still_outside_since >= STUCK_SECONDS:
            return "stationary"
        if (self.long_stationary_seconds is not None and self._still_since is not None
                and now - self._still_since > self.long_stationary_seconds):
            return "stationary"
        return None


class OutOfAreaTracker:
    """Count an event when a restricted robot leaves its area, then every 2 s while outside."""

    def __init__(self, interval_seconds: float = OUT_OF_AREA_INTERVAL_SECONDS) -> None:
        self.interval_seconds = interval_seconds
        self._last_counted: Dict[Tuple[bool, int], float] = {}

    def reset(self) -> None:
        self._last_counted.clear()

    def update(self, state: WorldState, now: float) -> Tuple[int, int]:
        """Return the (blue, yellow) out-of-area events counted on this frame."""
        counts = {False: 0, True: 0}
        for (yellow, robot_id), area in RESTRICTED_AREAS.items():
            robot: Optional[RobotState] = (state.robots_yellow if yellow else state.robots_blue).get(robot_id)
            if robot is None:
                continue
            key = (yellow, robot_id)
            if inside_area(robot.x_m, robot.y_m, area):
                self._last_counted.pop(key, None)
            elif key not in self._last_counted or now - self._last_counted[key] >= self.interval_seconds:
                counts[yellow] += 1
                self._last_counted[key] = now
        return counts[False], counts[True]
