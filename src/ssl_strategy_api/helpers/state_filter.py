import math
from dataclasses import replace

import numpy as np
from ssl_strategy_api import VelocitySource
from ssl_strategy_api.models import WorldState, RobotState, BallState

FPS = 40.0          # frame rate; used to convert velocity from m/frame to m/s
JUMP_DIST = 0.7     # m, a bigger jump = ball respawn, so drop the history

def _wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def _unwrap_headings(headings: list[float]) -> np.ndarray:
    unwrapped = [headings[0]]
    for h in headings[1:]:
        delta = _wrap_angle(h - unwrapped[-1])
        unwrapped.append(unwrapped[-1] + delta)
    return np.array(unwrapped, dtype=float)

def _gaussian_smooth_last(values: np.ndarray, sigma_frames: float = 1.5) -> float:
    """Causal Gaussian weighted value at the newest sample (last element)."""
    if len(values) == 0:
        return 0.0
    if len(values) == 1 or sigma_frames <= 0.0:
        return float(values[-1])

    # Relative frame offsets: e.g. [-3, -2, -1, 0] for 4 points
    offsets = np.arange(-(len(values) - 1), 1, dtype=float)
    weights = np.exp(-0.5 * (offsets / sigma_frames) ** 2)
    weights /= np.sum(weights)
    return float(np.dot(weights, values))

class WorldStateFilter:
    """Smooths the ball with a line fit over recent frames and bridges short dropouts."""

    def __init__(self, history_length: int = 5) -> None:
        self.history_length = max(2, history_length)
        self.reset()

    def reset(self) -> None:
        self._frame = 0
        self._points_ball: list[tuple[int, float, float]] = [] # list of (frame, x, y) raw ball sightings
        self._last_ball = None  
        self._last_raw_state: WorldState | None = None
        self._last_filtered_state: WorldState | None = None                           # template for frames without a ball
        
        self._points_robot: dict[tuple[str, int], list[tuple[int, float, float]]] = {}
        self._last_robot: dict[tuple[str, int], RobotState] = {}
        self._last_robot_frame: dict[tuple[str, int], int] = {}

    def update_ball(self, raw_world_state: WorldState) -> WorldState:

        # If called again with the exact same WorldState instance, return cached result
        if self._last_filtered_state is not None and raw_world_state is self._last_raw_state:
            return self._last_filtered_state


        self._frame += 1
        ball = raw_world_state.ball
        #print(f"WorldState:raw: frame={self._frame}, state={raw_world_state.ball}")  # Debug print
        
        if ball is not None:
                    # If the ball has moved a lot since the last sighting, assume it was a respawn and drop the history
                    if self._points_ball and math.hypot(ball.x_m - self._points_ball[-1][1],
                                                        ball.y_m - self._points_ball[-1][2]) > JUMP_DIST:
                        self._points_ball.clear()
                    self._points_ball.append((self._frame, ball.x_m, ball.y_m))
                    # Keep only the most recent history_length points
                    self._points_ball = self._points_ball[-self.history_length:]
                    self._last_ball = ball
        if ball is None and self._last_ball is None and not self._points_ball:
            x_now, y_now, vx, vy = 0.0, 0.0, 0.0, 0.0
            if self._last_ball is None:
                self._last_ball = BallState(
                    x_m=x_now,
                    y_m=y_now,
                    vx_mps=vx * FPS,
                    vy_mps=vy * FPS,
                    velocity_source=VelocitySource.ESTIMATED,
                )
        elif not self._points_ball or self._last_ball is None:
            return raw_world_state
        else:
            # create matrix of all sightings and transpose to get arrays of frame, x, y
            f, x, y = np.array(self._points_ball).T
            # relative frame numbers, 0 = now, negative = past
            t = f - self._frame  # 0 = now, negative = past
            if len(t) >= 2:
                # Fit a line to the x and y positions over time to estimate current position and velocity
                # calculates x(t) = slope * t + intercept, where slope = velocity, intercept = position now
                vx, x_now = np.polyfit(t, x, 1)  # slope = m/frame, intercept = position now
                vy, y_now = np.polyfit(t, y, 1)
            else:
                x_now, y_now, vx, vy = x[0], y[0], 0.0, 0.0

        changes = {
            "x_m": x_now,
            "y_m": y_now,
            "vx_mps": vx * FPS,  # convert from m/frame to m/s
            "vy_mps": vy * FPS,
        }
        if getattr(self._last_ball, "velocity_source", None) == VelocitySource.UNAVAILABLE:
            est = getattr(VelocitySource, "ESTIMATED", None)
            if est is not None:
                changes["velocity_source"] = est

        filtered = replace(raw_world_state, ball=replace(self._last_ball, **changes))
        #print(f"WorldStateFilter.update: filtered={filtered.ball}")  # Debug print
        self._last_raw_state = raw_world_state
        self._last_filtered_state = filtered
 # Debug print
        #print(filtered.ball)
        return filtered

    def _update_team_robots(self, team:str, robots: dict[int, RobotState] | None ) -> dict[int, RobotState]:
        updated: dict[int, RobotState] = {}
        for robot_id, robot in robots.items():
            #print(robots)
            key = (team, robot_id)
            pts = self._points_robot.setdefault(key, [])

            # If the robot jumped a lot since the last sighting, drop its history
            if pts and math.hypot(robot.x_m - pts[-1][1], robot.y_m - pts[-1][2]) > JUMP_DIST:
                pts.clear()

            # Compute estimates from existing history first
            vx, vy = 0.0, 0.0
            omega = None
            x_est, y_est, h_est = None, None, None
            t = np.array([], dtype=float)
            if len(pts) >= 2:
                f, x, y, hr = np.array(pts, dtype=float).T
                t = f - self._frame  # 0 = now, negative = past
                if np.ptp(t) > 0:
                    vx, x_fit = np.polyfit(t, x, 1)  # slope = m/frame, intercept = position now
                    vy, y_fit = np.polyfit(t, y, 1)
                    h_unwrapped = _unwrap_headings(hr.tolist())
                    omega, h_fit = np.polyfit(t, h_unwrapped, 1)
                    x_est, y_est, h_est = float(x_fit), float(y_fit), _wrap_angle(float(h_fit))
                else:
                    x_est, y_est, h_est = float(x[-1]), float(y[-1]), float(hr[-1])
            elif len(pts) == 1:
                f, x, y, hr = np.array(pts, dtype=float).T
                t = f - self._frame
                x_est, y_est, h_est = float(x[0]), float(y[0]), float(hr[0])
            else:
                x_est, y_est, h_est = 0.0, 0.0, 0.0

            # Use real value when available; only fall back to estimation when None
            x_val = float(robot.x_m) if robot.x_m is not None else x_est
            y_val = float(robot.y_m) if robot.y_m is not None else y_est
            h_val = float(robot.heading_rad) if robot.heading_rad is not None else h_est

            temp_pts = list(pts) + [(self._frame, x_val, y_val, h_val)]
            temp_pts = temp_pts[-self.history_length :]
            _, x_win, y_win, h_win = np.array(temp_pts, dtype=float).T
            h_win_unwrapped = _unwrap_headings(h_win.tolist())

            x_smooth = _gaussian_smooth_last(x_win)
            y_smooth = _gaussian_smooth_last(y_win)
            h_smooth = _wrap_angle(_gaussian_smooth_last(h_win_unwrapped))

        
            changes: dict[str, object] = {
                "x_m": x_smooth,
                "y_m": y_smooth,
                "heading_rad": h_smooth,
            }
            if robot.vx_mps is None and len(t) >= 2 and np.ptp(t) > 0:
                changes["vx_mps"] = float(vx) * FPS
            if robot.vy_mps is None and len(t) >= 2 and np.ptp(t) > 0:
                changes["vy_mps"] = float(vy) * FPS
            if robot.angular_velocity_rad_s is None and omega is not None and len(t) >= 2 and np.ptp(t) > 0:
                changes["angular_velocity_rad_s"] = float(omega) * FPS

            if (
                ("vx_mps" in changes or "vy_mps" in changes or "angular_velocity_rad_s" in changes)
                and robot.velocity_source == VelocitySource.UNAVAILABLE
            ):
                est = getattr(VelocitySource, "ESTIMATED", None)
                if est is not None:
                    changes["velocity_source"] = est

            updated[robot_id] = replace(robot, **changes)

            #print('updated', updated[robot_id])
            pts.append((self._frame, x_smooth, y_smooth, h_smooth))
            pts = pts[-self.history_length :]
            self._points_robot[key] = pts

        return updated

        
    def update_robot(self, raw_world_state: WorldState) -> WorldState:
        """Update the filter with a new raw WorldState and return the filtered WorldState."""
        # For now, we are not filtering robot positions, so just return the raw state
        blue = self._update_team_robots("blue", raw_world_state.robots_blue)
        yellow = self._update_team_robots("yellow", raw_world_state.robots_yellow)
        return replace(raw_world_state, robots_blue=blue, robots_yellow=yellow)

    def update(self, raw_world_state: WorldState) -> WorldState:
            """Update the filter with a new raw WorldState and return the filtered WorldState."""
            filtered_state = self.update_ball(raw_world_state)
            #print(raw_world_state)
            #return filtered_state
            
            state=  self.update_robot(filtered_state)
            return state
            #return raw_world_state

    
