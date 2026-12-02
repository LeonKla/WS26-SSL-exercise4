"""Vision noise for the strategies: a noisy copy of a ``WorldState``.

It imitates the options of grSim's "Gaussian noise" and "Vanishing" settings, but it is
applied by us, only to the state that is given to the strategies. The referee, the
counters and the commands use the exact state, so the noise cannot change the score.

On every call to ``apply`` new random values are drawn (they do not depend on the previous
frame):

* the x and y of the ball and of every robot get a Gaussian error (standard deviation in mm);
* the heading of every robot gets a Gaussian error (standard deviation in degrees);
* the ball and every robot are left out of the copy with a given probability (vanishing);
* the velocities are not noised themselves. They are recalculated from the noisy positions
  and the timestamps of the frames, so they jump like velocities from real noisy vision.
  The angular velocity is not provided.
"""

from dataclasses import replace
from math import atan2, cos, isfinite, pi, sin
from random import Random
from typing import Dict, Optional

from ssl_strategy_api.adapters.team_control import FrameVelocityEstimator
from ssl_strategy_api.models import BallState, RobotState, VelocitySource, WorldState

MAX_POSITION_NOISE_MM = 50.0
MAX_HEADING_NOISE_DEG = 10.0
MAX_VANISH_PROBABILITY = 0.5


def _check_range(name: str, value: float, maximum: float) -> float:
    if not isfinite(value) or not 0.0 <= value <= maximum:
        raise ValueError("{} must be between 0 and {}".format(name, maximum))
    return float(value)


class VisionNoise:
    """Make noisy copies of world states. With all values 0 it returns the state unchanged."""

    def __init__(self, position_noise_mm: float = 0.0, heading_noise_deg: float = 0.0,
                 robot_vanish_probability: float = 0.0, ball_vanish_probability: float = 0.0,
                 seed: Optional[int] = None) -> None:
        self.position_noise_mm = _check_range("position noise (mm)", position_noise_mm, MAX_POSITION_NOISE_MM)
        self.heading_noise_deg = _check_range("heading noise (degrees)", heading_noise_deg, MAX_HEADING_NOISE_DEG)
        self.robot_vanish_probability = _check_range("robot vanish probability", robot_vanish_probability,
                                                     MAX_VANISH_PROBABILITY)
        self.ball_vanish_probability = _check_range("ball vanish probability", ball_vanish_probability,
                                                    MAX_VANISH_PROBABILITY)
        # Its own generator, so the noise does not change the layout or the respawns.
        self._rng = Random(None if seed is None else "vision-noise-{}".format(seed))
        self._estimator = FrameVelocityEstimator()

    @property
    def enabled(self) -> bool:
        return bool(self.position_noise_mm or self.heading_noise_deg
                    or self.robot_vanish_probability or self.ball_vanish_probability)

    def describe(self) -> str:
        if not self.enabled:
            return "off"
        return ("position {:g} mm, heading {:g} deg, robot vanish probability {:g}, "
                "ball vanish probability {:g}".format(self.position_noise_mm, self.heading_noise_deg,
                                                      self.robot_vanish_probability, self.ball_vanish_probability))

    def reset(self) -> None:
        """Forget the previous frame (the next state has no velocities)."""
        self._estimator.reset()

    def apply(self, state: WorldState) -> WorldState:
        if not self.enabled:
            return state
        noisy = replace(
            state,
            ball=self._noisy_ball(state.ball),
            robots_blue=self._noisy_team(state.robots_blue),
            robots_yellow=self._noisy_team(state.robots_yellow),
        )
        return self._estimator.update(noisy)

    def _noisy_ball(self, ball: Optional[BallState]) -> Optional[BallState]:
        if ball is None or self._rng.random() < self.ball_vanish_probability:
            return None
        sigma = self.position_noise_mm / 1000.0
        return BallState(ball.x_m + self._rng.gauss(0.0, sigma), ball.y_m + self._rng.gauss(0.0, sigma))

    def _noisy_team(self, robots: Dict[int, RobotState]) -> Dict[int, RobotState]:
        sigma = self.position_noise_mm / 1000.0
        heading_sigma = self.heading_noise_deg * pi / 180.0
        noisy = {}
        for robot_id, robot in robots.items():
            if self._rng.random() < self.robot_vanish_probability:
                continue
            heading = robot.heading_rad
            if heading is not None:
                heading += self._rng.gauss(0.0, heading_sigma)
                heading = atan2(sin(heading), cos(heading))      # keep it in (-pi, pi]
            noisy[robot_id] = RobotState(
                robot_id,
                robot.x_m + self._rng.gauss(0.0, sigma),
                robot.y_m + self._rng.gauss(0.0, sigma),
                heading,
                velocity_source=VelocitySource.UNAVAILABLE,
                infrared=robot.infrared,
            )
        return noisy
