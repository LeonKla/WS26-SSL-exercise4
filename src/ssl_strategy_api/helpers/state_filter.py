import math
from dataclasses import dataclass, replace
from typing import Hashable

import numpy as np
from ssl_strategy_api import VelocitySource
from ssl_strategy_api.models import BallState, RobotState, WorldState

FPS = 40.0       # fallback frame rate (Hz)
DEFAULT_DT = 1.0 / FPS
BALL_JUMP_DIST = 0.7     # m: larger jump indicates ball respawn / teleport
ROBOT_JUMP_DIST = 1.5    # m: larger jump indicates robot teleport / placement


def _wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class _BallKF:
    """Constant-velocity 2D Kalman filter: state = [x, y, vx, vy]."""

    x: np.ndarray  # state vector
    P: np.ndarray  # # state covariance matrix (4,4)
    last_ts: float | None = None #last processed state
    last_frame: int = 0 #last updated/predicted
    missed_frames: int = 0 #continous steps where ball missing

    @classmethod
    def create(cls, x_m: float, y_m: float, vx_mps: float = 0.0, vy_mps: float = 0.0,
               ts: float | None = None, frame: int = 0) -> "_BallKF":
        state = np.array([x_m, y_m, vx_mps, vy_mps], dtype=float)
        cov = np.diag([0.02, 0.02, 1.0, 1.0])
        #initilized BallKF
        return cls(x=state, P=cov, last_ts=ts, last_frame=frame, missed_frames=0)

    def predict(self, dt: float, frame: int, ts: float | None = None) -> None:
        dt = max(dt, 1e-4) # timestep
        # state transition matrix: x_next = x + vx*dt, y_next = y + vy*dt 
        F = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=float)

        # Process noise scaled for a fast-moving SSL ball (kicks, rebounds, deceleration)
        q_pos = 1e-4
        #velocity variance grows linearly with variance dt
        q_vel = 4.0 * dt
        # prediction noise covariance
        Q = np.diag([q_pos, q_pos, q_vel, q_vel])

        #current best prediction: mean state forward in time x_{k|k-1} = F * x_{k-1|k-1}
        self.x = F @ self.x
        # covarinance forward in time P_{k|k-1} = F * P_{k-1|k-1} * F^T + Q
        self.P = F @ self.P @ F.T + Q
        self.last_frame = frame
        if ts is not None:
            self.last_ts = ts

    def update(self, z_x: float, z_y: float) -> None:
        #observation matrix H selects which parts are directly measured by the sensor[x,y]
        H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=float)
        # measured noise covariance
        R = np.diag([0.0025, 0.0025])  # ~5 cm position measurement std dev

        #measurement vector - raw observations
        z = np.array([z_x, z_y], dtype=float)
        #difference between actual and predicted measurement
        y = z - (H @ self.x)
        # Total expected covariance combining measurement covariance and predicted covariance
        S = H @ self.P @ H.T + R
        #Kalman gain K = P * H^T * S^{-1} balances model prediction uncertainty vs. sensor noise
        #K -> small => noisy measurement => trust prediction
        K = self.P @ H.T @ np.linalg.inv(S)

        #state update x_{k|k} = x_{k|k-1} + K * y
        #weights y with Kalman gain so if good measurement move towards y
        self.x = self.x + K @ y
        # identity matrix for covariance update (4,4)
        I = np.eye(4)
        # Posterior covariance update: P_{k|k} = (I - K * H) * P_{k|k-1}
        self.P = (I - K @ H) @ self.P
        self.missed_frames = 0


@dataclass
class _RobotKF:
    """2D pose + velocity + heading rate Kalman filter: state = [x, y, vx, vy, heading]."""

    x: np.ndarray  # state vector 
    P: np.ndarray  # covariance matrix (uncertainty of x)
    last_ts: float | None = None #last timestep
    last_frame: int = 0 #when last updated/predicted
    missed_frames: int = 0 #continius steps where 

    @classmethod
    def create(cls, x_m: float, y_m: float, heading_rad: float,
               vx_mps: float = 0.0, vy_mps: float = 0.0,
               ts: float | None = None, frame: int = 0) -> "_RobotKF":
        state = np.array([
            x_m, y_m, vx_mps, vy_mps, _wrap_angle(heading_rad), 0.0
        ], dtype=float)
        cov = np.diag([0.02, 0.02, 1.0, 1.0, 0.05, 1.0])
        return cls(x=state, P=cov, last_ts=ts, last_frame=frame, missed_frames=0)

    def predict(self, dt: float, frame: int, ts: float | None = None) -> None:
        dt = max(dt, 1e-4)
        #constant velocity but still need constant turning?
        # pos += vel * dt,
        F = np.array([
            [1, 0, dt, 0, 0, 0],
            [0, 1, 0, dt, 0, 0],
            [0, 0, 1,  0, 0, 0],
            [0, 0, 0,  1, 0, 0],
            [0, 0, 0,  0, 1, dt],   # heading += omega*dt
            [0, 0, 0,  0, 0, 1],    # omega constant
        ], dtype=float)

        q_pos = 1e-4
        q_vel = 2.5 * dt
        q_ang = 1e-4
        # prediction noise covariance (5,5)
        Q = np.diag([q_pos, q_pos, q_vel, q_vel, q_ang, 20.0 * dt])

        #predict next state mean
        self.x = F @ self.x
        self.x[4] = _wrap_angle(self.x[4])
        # predict next covariance matrix 
        self.P = F @ self.P @ F.T + Q
        self.last_frame = frame
        if ts is not None:
            self.last_ts = ts

    def update(self, z_x: float, z_y: float, z_heading: float) -> None:
        # Measurement extract [x,y, heading]
        H = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ], dtype=float)

        # measurement noise covariance
        R = np.diag([0.002, 0.002, 0.01])

        #measurement vector
        z = np.array([z_x, z_y, _wrap_angle(z_heading)], dtype=float)
        #difference of predictiona and measured state
        y = z - (H @ self.x)
        y[2] = _wrap_angle(y[2])  # shortest angular difference

        # Total expected variance
        S = H @ self.P @ H.T + R
        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)

        #updated state weighted with kalman gain
        self.x = self.x + K @ y
        #keep posterior heading wrapped
        self.x[4] = _wrap_angle(self.x[4])

        #identity matrix
        I = np.eye(6)
        #updated state covarance
        self.P = (I - K @ H) @ self.P
        self.missed_frames = 0


class WorldStateFilter:
    """Kalman filter for ball and blue/yellow robots in WorldState."""

    def __init__(self, history_length: int = 5, max_dropout_frames: int = 20) -> None:
        self.history_length = max(2, history_length)
        self.max_dropout_frames = max(1, max_dropout_frames)
        self.reset()

    def reset(self) -> None:
        self._frame = 0
        self._last_ts: float | None = None
        self._ball_kf: _BallKF | None = None
        self._last_ball: BallState | None = None
        self._robot_kfs: dict[tuple[str, Hashable], _RobotKF] = {}
        self._last_raw_state: WorldState | None = None
        self._last_filtered_state: WorldState | None = None

    def _compute_dt(self, raw_world_state: WorldState, last_ts: float | None) -> tuple[float, float | None]:
        ts = getattr(raw_world_state, "timestamp_seconds", None)
        if ts is not None and last_ts is not None:
            dt = ts - last_ts
            if 1e-4 <= dt <= 1.0:
                return float(dt), float(ts)
        return DEFAULT_DT, float(ts) if ts is not None else None

    def _filter_ball_state(self, raw_world_state: WorldState, dt: float, ts: float | None) -> BallState | None:
        ball = raw_world_state.ball
        #print(ball)
        if ball is not None:
            if self._ball_kf is None:
                #initilize kf
                vx0 = ball.vx_mps if ball.vx_mps is not None else 0.0
                vy0 = ball.vy_mps if ball.vy_mps is not None else 0.0
                self._ball_kf = _BallKF.create(ball.x_m, ball.y_m, vx0, vy0, ts=ts, frame=self._frame)
            else:
                #distance from currentfilter to new measurement
                dist = math.hypot(ball.x_m - self._ball_kf.x[0], ball.y_m - self._ball_kf.x[1])
                #large jump probably reset?
                if dist > BALL_JUMP_DIST:
                    self._ball_kf = _BallKF.create(ball.x_m, ball.y_m, 0.0, 0.0, ts=ts, frame=self._frame)
                else:
                    #predict and tehn correct
                    self._ball_kf.predict(dt, self._frame, ts=ts)
                    self._ball_kf.update(ball.x_m, ball.y_m)

            self._last_ball = ball
        #if ball is None
        else:
            # waits for first measurement
            if self._ball_kf is None or self._last_ball is None:
                return None
            self._ball_kf.missed_frames += 1
            # expires prediction if ball is missing for too many frames
            if self._ball_kf.missed_frames > self.max_dropout_frames:
                self._ball_kf = None
                return None
            #else only use prediction no correction by measurement
            self._ball_kf.predict(dt, self._frame, ts=ts)
            ball = self._last_ball

        # changes based on filters changes
        x_now, y_now, vx_mps, vy_mps = self._ball_kf.x
        changes: dict[str, object] = {
            "x_m": float(x_now),
            "y_m": float(y_now),
            "vx_mps": float(vx_mps),
            "vy_mps": float(vy_mps),
        }
        if getattr(ball, "velocity_source", None) == VelocitySource.UNAVAILABLE:
            est = getattr(VelocitySource, "ESTIMATED", None)
            if est is not None:
                changes["velocity_source"] = est

        return replace(ball, **changes)

    def _filter_robot_map(
        self,
        team: str,
        robots: dict[Hashable, RobotState] | None,
        dt: float,
        ts: float | None,
    ) -> dict[Hashable, RobotState]:
        if not robots:
            return {}

        filtered_robots: dict[Hashable, RobotState] = {}
        active_ids = set(robots.keys())

        # Advance filters for robots present in this frame
        for robot_id, robot in robots.items():
            #print(robot)
            key = (team, robot_id)
            kf = self._robot_kfs.get(key)

            if kf is None:
                vx0 = robot.vx_mps if robot.vx_mps is not None else 0.0
                vy0 = robot.vy_mps if robot.vy_mps is not None else 0.0
                kf = _RobotKF.create(
                    robot.x_m, robot.y_m, robot.heading_rad,
                    vx_mps=vx0, vy_mps=vy0, ts=ts, frame=self._frame
                )
                self._robot_kfs[key] = kf
            else:
                dist = math.hypot(robot.x_m - kf.x[0], robot.y_m - kf.x[1])
                if dist > ROBOT_JUMP_DIST:
                    kf = _RobotKF.create(
                        robot.x_m, robot.y_m, robot.heading_rad,
                        ts=ts, frame=self._frame
                    )
                    self._robot_kfs[key] = kf
                else:
                    kf.predict(dt, self._frame, ts=ts)
                    kf.update(robot.x_m, robot.y_m, robot.heading_rad)

            x_now, y_now, vx_mps, vy_mps, heading_now, omega = kf.x
            changes: dict[str, object] = {
                "x_m": float(x_now),
                "y_m": float(y_now),
                "vx_mps": float(vx_mps),
                "vy_mps": float(vy_mps),
                "heading_rad": float(_wrap_angle(heading_now)),
            }
            #print('changes',changes)

            if (
                getattr(robot, "velocity_source", None) == VelocitySource.UNAVAILABLE
                or robot.vx_mps is None
                or robot.vy_mps is None
            ):
                est = getattr(VelocitySource, "ESTIMATED", None)
                if est is not None:
                    changes["velocity_source"] = est

            filtered_robots[robot_id] = replace(robot, **changes)

        # Clean up stale entries from the same team that were not seen this frame
        stale_keys = [
            k for k in self._robot_kfs
            if k[0] == team and k[1] not in active_ids and (self._frame - self._robot_kfs[k].last_frame) > self.max_dropout_frames
        ]
        for k in stale_keys:
            del self._robot_kfs[k]

        return filtered_robots

    def update_ball(self, raw_world_state: WorldState) -> WorldState:
        if self._last_filtered_state is not None and raw_world_state is self._last_raw_state:
            return self._last_filtered_state

        self._frame += 1
        #extract timestep
        dt, ts = self._compute_dt(raw_world_state, self._last_ts)
        self._last_ts = ts

        filtered_ball = self._filter_ball_state(raw_world_state, dt, ts)
        filtered = replace(raw_world_state, ball=filtered_ball)

        self._last_raw_state = raw_world_state
        self._last_filtered_state = filtered
        return filtered

    def update_robot(self, raw_world_state: WorldState) -> WorldState:
        if self._last_filtered_state is not None and raw_world_state is self._last_raw_state:
            return self._last_filtered_state

        self._frame += 1
        dt, ts = self._compute_dt(raw_world_state, self._last_ts)
        self._last_ts = ts

        filtered_blue = self._filter_robot_map("blue", raw_world_state.robots_blue, dt, ts)
        filtered_yellow = self._filter_robot_map("yellow", raw_world_state.robots_yellow, dt, ts)

        filtered = replace(
            raw_world_state,
            robots_blue=filtered_blue,
            robots_yellow=filtered_yellow,
        )
        self._last_raw_state = raw_world_state
        self._last_filtered_state = filtered
        return filtered

    def update(self, raw_world_state: WorldState) -> WorldState:
        """Filter ball and blue/yellow robots in a single pass."""
        if self._last_filtered_state is not None and raw_world_state is self._last_raw_state:
            return self._last_filtered_state

        self._frame += 1
        dt, ts = self._compute_dt(raw_world_state, self._last_ts)
        self._last_ts = ts

        filtered_ball = self._filter_ball_state(raw_world_state, dt, ts)
        filtered_blue = self._filter_robot_map("blue", raw_world_state.robots_blue, dt, ts)
        filtered_yellow = self._filter_robot_map("yellow", raw_world_state.robots_yellow, dt, ts)

        filtered = replace(
            raw_world_state,
            ball=filtered_ball,
            robots_blue=filtered_blue,
            robots_yellow=filtered_yellow,
        )
        self._last_raw_state = raw_world_state
        self._last_filtered_state = filtered
        return filtered