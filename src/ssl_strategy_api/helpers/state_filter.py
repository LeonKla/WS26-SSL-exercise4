import math
from dataclasses import replace

import numpy as np
from ssl_strategy_api import VelocitySource
from ssl_strategy_api.models import WorldState, RobotState, BallState

FPS = 60.0          # assumed frame rate; used to convert velocity from m/frame to m/s
JUMP_DIST = 0.7     # m, a bigger jump = ball respawn, so drop the history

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

    def update_ball(self, raw_world_state: WorldState) -> WorldState:

        # If called again with the exact same WorldState instance, return cached result
        if self._last_filtered_state is not None and raw_world_state is self._last_raw_state:
            return self._last_filtered_state


        self._frame += 1
        ball = raw_world_state.ball
        print(f"WorldState:raw: frame={self._frame}, state={raw_world_state.ball}")  # Debug print
        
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
        print(filtered.ball)
        return filtered


    def update_robot(self, raw_world_state: WorldState) -> WorldState:
        """Update the filter with a new raw WorldState and return the filtered WorldState."""
        # For now, we are not filtering robot positions, so just return the raw state
        return raw_world_state

    def update(self, raw_world_state: WorldState) -> WorldState:
            """Update the filter with a new raw WorldState and return the filtered WorldState."""
            return self.update_ball(raw_world_state)
    
