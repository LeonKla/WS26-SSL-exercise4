"""Exercise 4 on grSim (through TeamControl): evaluation over 60 simulated seconds.

Run this from the grSim virtual environment while grSim is running. The four robots
keep playing; when the ball ends up in one of the respawn conditions it is put back next to
the passer while the robots keep playing. Unlike the rSoccer
evaluation there is no overlay in grSim, so the scoreboard counters are printed in the terminal
each time one of them changes.

Optional vision noise (``--noise-mm``, ``--noise-deg``, ``--robot-vanish-prob``,
``--ball-vanish-prob``) is added only to the state the strategies receive. The referee and the
counters always use the exact state.
"""

import argparse
from collections import Counter
from dataclasses import replace
import importlib
import math
import random
import sys
from typing import Any, List, Optional, Sequence, Tuple

from ssl_strategy_api.adapters.grsim import GrSimConnection
from ssl_strategy_api.helpers import CrashFoulTracker
from ssl_strategy_api.helpers.noise import (
    MAX_HEADING_NOISE_DEG, MAX_POSITION_NOISE_MM, MAX_VANISH_PROBABILITY, VisionNoise,
)
from ssl_strategy_api.models import VelocitySource
from ssl_strategy_api.helpers.exercise4_rules import (
    PASSER_AREA, Exercise4Referee, OutOfAreaTracker,
    sample_ball_near_passer, sample_layout,
)

ROLES = ("passer", "striker", "goalkeeper", "interceptor")
EVALUATION_SECONDS = 60.0
RESPAWN_TIMEOUT_SECONDS = 1.5      # give up waiting for vision to show the respawned ball


def load_strategy(path: str) -> Any:
    module_name, separator, class_name = path.partition(":")
    if not separator:
        raise ValueError("strategy must use module.path:ClassName format")
    return getattr(importlib.import_module(module_name), class_name)()


def _limited(maximum: float):
    """Argparse type: a number from 0 to ``maximum``."""
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError("{!r} is not a number".format(text))
        if not math.isfinite(value) or not 0.0 <= value <= maximum:
            raise argparse.ArgumentTypeError("{} is not between 0 and {:g}".format(text, maximum))
        return value
    return parse


def add_strategy_arguments(parser: argparse.ArgumentParser) -> None:
    for role in ROLES:
        team = "blue" if role in ("passer", "striker") else "yellow"
        parser.add_argument("--{}-strategy".format(role),
                            default="ssl_strategy_api.strategies.exercise4_{}:{}Strategy".format(
                                team, role.capitalize()))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--command-port", type=int, default=20011)
    parser.add_argument("--vision-port", type=int, default=10020)
    parser.add_argument("--camera-count", type=int, default=4)
    parser.add_argument("--noise-mm", type=_limited(MAX_POSITION_NOISE_MM), default=0.0,
                        help="Standard deviation of the position error of the ball and robots "
                             "seen by the strategies, in mm (0 to {:g}; default 0)".format(MAX_POSITION_NOISE_MM))
    parser.add_argument("--noise-deg", type=_limited(MAX_HEADING_NOISE_DEG), default=0.0,
                        help="Standard deviation of the heading error of the robots seen by the "
                             "strategies, in degrees (0 to {:g}; default 0)".format(MAX_HEADING_NOISE_DEG))
    parser.add_argument("--robot-vanish-prob", type=_limited(MAX_VANISH_PROBABILITY), default=0.0,
                        help="Probability that a robot is missing in a frame seen by the strategies "
                             "(0 to {:g}; default 0)".format(MAX_VANISH_PROBABILITY))
    parser.add_argument("--ball-vanish-prob", type=_limited(MAX_VANISH_PROBABILITY), default=0.0,
                        help="Probability that the ball is missing in a frame seen by the strategies "
                             "(0 to {:g}; default 0)".format(MAX_VANISH_PROBABILITY))


def load_strategies(args: argparse.Namespace) -> List[Any]:
    return [load_strategy(getattr(args, role + "_strategy")) for role in ROLES]


def team_names(strategies: Sequence[Any], max_length: int = 24) -> Tuple[str, str]:
    """(blue, yellow) team names from the ``TEAM_NAME`` of the strategies' modules."""
    names = []
    for default, candidates in (("Blue Team", strategies[0:2]), ("Yellow Team", strategies[2:4])):
        name = default
        for strategy in candidates:
            value = getattr(sys.modules.get(type(strategy).__module__), "TEAM_NAME", None)
            if isinstance(value, str) and value.strip():
                name = value.strip()[:max_length]
                break
        names.append(name)
    return tuple(names)


def reset_strategies(strategies: Sequence[Any], seed: Optional[int]) -> None:
    for strategy in strategies:
        reset = getattr(strategy, "reset", None)
        if reset is not None:
            reset(seed=seed)


def scoreboard_line(stats: Counter) -> str:
    return ("Blue Team Goals: {} | Blue Team Fouls: {} | Yellow Team Fouls: {} | "
            "Blue Out of Area: {} | Yellow Out of Area: {} | Ball Interceptions: {}".format(
                stats["goal"], stats["blue_team_fouls"], stats["yellow_team_fouls"],
                stats["blue_out_of_area"], stats["yellow_out_of_area"], stats["interception"]))


def ball_at_rest(state):
    """The same state with the ball velocity set to 0 (the ball has just been put in a new place)."""
    if state.ball is None:
        return state
    return replace(state, ball=replace(state.ball, vx_mps=0.0, vy_mps=0.0,
                                       velocity_source=VelocitySource.ESTIMATED))


def respawn_ball(connection: GrSimConnection, state, rng: random.Random):
    """Put the ball at rest next to the passer; the robots are not touched."""
    centres = [(r.x_m, r.y_m) for r in list(state.robots_blue.values()) + list(state.robots_yellow.values())]
    passer = state.robots_blue[0]
    point = sample_ball_near_passer(rng, (passer.x_m, passer.y_m), centres)
    if point is None:
        # The passer is outside its area (or boxed in): random point inside the passer area.
        for _ in range(5000):
            x = rng.uniform(PASSER_AREA[0], PASSER_AREA[1])
            y = rng.uniform(PASSER_AREA[2], PASSER_AREA[3])
            if all(math.hypot(x - cx, y - cy) >= 0.12 for cx, cy in centres):
                point = (x, y)
                break
        else:
            raise RuntimeError("could not place the evaluation ball safely")
    connection.place_ball(point)
    return point


def run_evaluation(strategies: Sequence, connection: GrSimConnection, seed=None, window=None,
                   noise: Optional[VisionNoise] = None) -> Counter:
    rng = random.Random(seed)
    noise = noise if noise is not None else VisionNoise()
    stats = Counter()
    referee = Exercise4Referee()
    out_of_area = OutOfAreaTracker()
    crashes = CrashFoulTracker()      # timed by the frames' t_capture (game time)
    layout = sample_layout(rng)
    connection.place_layout(layout)
    now = connection.settle(layout.ball)
    if now is None:
        raise RuntimeError("Vision did not show the start layout; is grSim running with {} camera(s)?".format(
            connection.camera_count))
    reset_strategies(strategies, seed)
    noise.reset()
    referee.reset(now)
    start = now
    pending = None                    # (ball point, vision time of the respawn) until vision shows it
    last_line = scoreboard_line(stats)
    while True:
        result = connection.read_state()
        if result is None:
            raise RuntimeError("No vision frames received; check that grSim is running.")
        state, now = result
        if now - start >= EVALUATION_SECONDS:
            if window is not None:
                window.update(stats)
            return stats
        seen = noise.apply(state)         # what the strategies see (the same state without noise)
        if state.ball is None or state.ball.vx_mps is None:
            continue                      # first frame after the layout was placed: no velocities yet
        blue_area, yellow_area = out_of_area.update(state, now)
        blue_crash, yellow_crash = crashes.update(state)
        stats["blue_out_of_area"] += blue_area
        stats["yellow_out_of_area"] += yellow_area
        stats["blue_team_fouls"] += blue_crash
        stats["yellow_team_fouls"] += yellow_crash
        if window is not None:
            window.update(stats)
        if pending is not None:
            # Frames sent before the teleport still show the old ball: the referee ignores
            # them (so an event is not counted twice) but the robots keep playing.
            point, since = pending
            if connection.ball_is_at(state, point) or now - since > RESPAWN_TIMEOUT_SECONDS:
                pending = None
                referee.reset(now)
                # The ball just jumped to its new place, so its estimated velocity is wrong;
                # it is at rest.
                state = ball_at_rest(state)
                seen = ball_at_rest(seen)
        else:
            reason = referee.update(state, now)
            if reason is not None:
                stats[reason] += 1
                pending = (respawn_ball(connection, state, rng), now)
                out_of_area.reset()
        line = scoreboard_line(stats)
        if line != last_line:                 # print the scoreboard only when a counter changed
            print(line, flush=True)
            last_line = line
        connection.send_intents(state, strategies, seen)


def main() -> int:
    parser = argparse.ArgumentParser(description="Exercise 4 evaluation on grSim (60 simulated seconds)")
    add_strategy_arguments(parser)
    parser.add_argument("--no-window", action="store_true",
                        help="Do not open the scoreboard window; print the scoreboard in the terminal only")
    args = parser.parse_args()
    strategies = load_strategies(args)
    try:
        noise = VisionNoise(args.noise_mm, args.noise_deg, args.robot_vanish_prob, args.ball_vanish_prob,
                            seed=args.seed)
    except ValueError as error:
        parser.error(str(error))
    blue, yellow = team_names(strategies)
    print("Blue Team ({}) - Yellow Team ({})".format(blue, yellow), flush=True)
    print("Vision noise for the strategies: {}".format(noise.describe()), flush=True)
    window = None
    if not args.no_window:
        try:
            from ssl_strategy_api.helpers.scoreboard_window import ScoreboardWindow
            window = ScoreboardWindow((blue, yellow))
        except (ImportError, RuntimeError) as error:
            print("Scoreboard window not available ({}); the scoreboard is printed in the terminal. "
                  "To get the window install pygame: python -m pip install pygame".format(error), flush=True)
    connection = GrSimConnection(args.command_port, args.vision_port, args.camera_count)
    try:
        stats = run_evaluation(strategies, connection, seed=args.seed, window=window, noise=noise)
    except KeyboardInterrupt:
        if window is not None:
            window.close()
        return 130
    finally:
        connection.stop_robots()
        connection.close()
    print("Goals: {}; blue team fouls: {}; yellow team fouls: {}; blue out of area: {}; "
          "yellow out of area: {}; interceptions: {}; own goals: {}; "
          "out of bounds: {}; stationary: {}".format(
              stats["goal"], stats["blue_team_fouls"], stats["yellow_team_fouls"],
              stats["blue_out_of_area"], stats["yellow_out_of_area"],
              stats["interception"], stats["own_goal"],
              stats["out_of_bounds"], stats["stationary"]), flush=True)
    if window is not None:
        print("Close the scoreboard window to exit.", flush=True)
        try:
            window.hold()
        except KeyboardInterrupt:
            window.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
