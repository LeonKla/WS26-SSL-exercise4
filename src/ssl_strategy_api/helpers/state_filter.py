import math
from dataclasses import replace

import numpy as np
from ssl_strategy_api import VelocitySource
from ssl_strategy_api.models import WorldState, RobotState, BallState

FPS = 40.0          # frame rate; used to convert velocity from m/frame to m/s
JUMP_DIST = 0.7     # m, a bigger jump = ball respawn, so drop the history
ROBOT_JUMP_DIST = 0.5
MAX_MISSED = 10


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class RobotEKF:
    """EKF for one robot. State: [x, y, theta, vx, vy, omega]."""

    def __init__(self, robot: RobotState,
                 sigma_pos: float = 0.01,     # m, std-dev of position measurement noise (-> R)
                 sigma_theta: float = 0.03,   # rad, std-dev of heading measurement noise (-> R)
                 sigma_acc: float = 2.0,      # m/s^2, std-dev of linear acceleration (-> Q)
                 sigma_alpha: float = 10.0):  # rad/s^2, std-dev of angular acceleration (-> Q)
        vx = robot.vx_mps if robot.vx_mps is not None else 0.0
        vy = robot.vy_mps if robot.vy_mps is not None else 0.0
        w = robot.angular_velocity_rad_s if robot.angular_velocity_rad_s is not None else 0.0
        theta = robot.heading_rad if robot.heading_rad is not None else 0.0
        var_theta0 = sigma_theta**2 if robot.heading_rad is not None else math.pi**2

        # initial state
        self.x = np.array([robot.x_m, robot.y_m, robot.heading_rad, vx, vy, w], dtype=float)
        # initial covarianca
        self.P = np.diag([sigma_pos**2, sigma_pos**2, sigma_theta**2, 1.0, 1.0, 1.0])
        # measurement noise
        self.R = np.diag([sigma_pos**2, sigma_pos**2, sigma_theta**2])
        # pick x, y and theta
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])
        #acceleration covariance
        self.q = np.array([sigma_acc**2, sigma_acc**2, sigma_alpha**2])
        # consecutive steps without usable data
        self.missed = 0
        self.template = robot

    def predict(self, dt: float) -> None:
        F = np.eye(6)   # identity
        F[0, 3] = F[1, 4] = F[2, 5] = dt           # Jacobian of the motion model
        self.x = F @ self.x # propagate through motion model 
        self.x[2] = _wrap(self.x[2])
        # white-noise-acceleration process noise for each (pos, vel) pair
        Q = np.zeros((6, 6))
        for i in range(3):
            Q[i, i] = self.q[i] * dt**4 / 4
            Q[i, i + 3] = Q[i + 3, i] = self.q[i] * dt**3 / 2
            Q[i + 3, i + 3] = self.q[i] * dt**2
        self.P = F @ self.P @ F.T + Q

    def update(self, robot: RobotState) -> None:
        z = np.array([robot.x_m, robot.y_m, robot.heading_rad])
        y = z - self.H @ self.x                    # innovation
        y[2] = _wrap(y[2])
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = _wrap(self.x[2])
        self.P = (np.eye(6) - K @ self.H) @ self.P
        self.missed = 0
        self.template = robot

    def to_state(self) -> RobotState:
        return replace(
            self.template,
            x_m=float(self.x[0]), y_m=float(self.x[1]), heading_rad=float(self.x[2]),
            vx_mps=float(self.x[3]), vy_mps=float(self.x[4]),
            angular_velocity_rad_s=float(self.x[5]),
            velocity_source=VelocitySource.ESTIMATED,
        )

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
        self._ekf_blue: dict[int, RobotEKF] = {}
        self._ekf_yellow: dict[int, RobotEKF] = {}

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

    def _filter_team(self, raw: dict[int, RobotState],
                     ekfs: dict[int, RobotEKF], dt: float) -> dict[int, RobotState]:
        out: dict[int, RobotState] = {}

        for rid, r in raw.items():
            ekf = ekfs.get(rid)
            if ekf is not None:
                ekf.predict(dt)
                # teleport / respawn -> restart this robot's filter
                if math.hypot(r.x_m - ekf.x[0], r.y_m - ekf.x[1]) > ROBOT_JUMP_DIST:
                    ekf = None
            if ekf is None:
                ekf = ekfs[rid] = RobotEKF(r)
            else:
                ekf.update(r)
            out[rid] = ekf.to_state()

        # bridge short dropouts with prediction only, then forget the robot
        for rid in list(ekfs.keys()):
            if rid in raw:
                continue
            ekf = ekfs[rid]
            ekf.missed += 1
            if ekf.missed > MAX_MISSED:
                del ekfs[rid]
                continue
            ekf.predict(dt)
            out[rid] = ekf.to_state()
        return out

    def update_robot(self, raw_world_state: WorldState) -> WorldState:
        """Run one EKF per blue/yellow robot and return the filtered WorldState."""
        ts = raw_world_state.timestamp_seconds

        # idempotent for repeated calls on the same frame (EKF must only step once per frame)
        if self._last_robot_ts is not None and ts == self._last_robot_ts \
                and self._last_robot_out is not None:
            return self._last_robot_out

        dt = 1.0 / FPS
        if self._last_robot_ts is not None:
            d = ts - self._last_robot_ts
            if 0.0 < d < 0.5:
                dt = d
            elif d >= 0.5:          # long gap -> stale filters
                self._ekf_blue.clear()
                self._ekf_yellow.clear()

        filtered = replace(
            raw_world_state,
            robots_blue=self._filter_team(raw_world_state.robots_blue, self._ekf_blue, dt),
            robots_yellow=self._filter_team(raw_world_state.robots_yellow, self._ekf_yellow, dt),
        )
        self._last_robot_ts = ts
        self._last_robot_out = filtered
        return filtered

    def update(self, raw_world_state: WorldState) -> WorldState:
            """Update the filter with a new raw WorldState and return the filtered WorldState."""
            return self.update_ball(raw_world_state)
    
