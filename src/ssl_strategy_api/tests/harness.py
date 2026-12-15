"""Episode test harness for grSim: placement, dummy bots, loop, and CSV output."""

from collections import defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime
import importlib
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ssl_strategy_api.helpers import CrashFoulTracker
from ssl_strategy_api.helpers.exercise4_rules import (
    GOALKEEPER_CONFIG,
    INTERCEPTOR_CONFIG,
    PASSER_CONFIG,
    ROBOT_RADIUS_M,
    BALL_RADIUS_M,
    STRIKER_CONFIG,
    Exercise4Referee,
    OutOfAreaTracker,
)
from ssl_strategy_api.models import RobotIntent, TeamColor, TeamConfig, WorldState
from ssl_strategy_api.strategies import exercise4_blue
from ssl_strategy_api.tests.profiles import NoiseProfile

# (is_yellow, robot_id) -> TeamConfig used when sending commands to grSim
SLOT_CONFIGS: Dict[Tuple[bool, int], TeamConfig] = {
    (False, 0): PASSER_CONFIG,
    (False, 1): STRIKER_CONFIG,
    (True, 0): GOALKEEPER_CONFIG,
    (True, 1): INTERCEPTOR_CONFIG,
}

# Safe physical front clearance when spawning a ball in front of a robot's kicker
FRONT_BALL_OFFSET_M = ROBOT_RADIUS_M + BALL_RADIUS_M + 0.018  # ~0.130 m (avoids spawn bump)
SETTLE_POS_TOL_M = 0.11
SETTLE_RETRY_INTERVAL_S = 0.35
RAW_BALL_MISSING_LIMIT_S = 0.22  # if raw grSim vision sees no ball this long, it flew off the table


def load_strategy_class(spec: str) -> Callable[[], Any]:
    """Return a zero-arg constructor for a ``module.path:ClassName`` strategy string."""
    module_name, sep, class_name = spec.partition(":")
    if not sep:
        raise ValueError(f"Strategy spec {spec!r} must use 'module.path:ClassName' format")
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls


class IdleController:
    """Does nothing; keeps a robot parked at rest."""

    def reset(self, seed: Optional[int] = None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        return {rid: RobotIntent() for rid in config.controlled_robot_ids}


def ball_in_front(x_m: float, y_m: float, heading_rad: float,
                  offset_m: float = FRONT_BALL_OFFSET_M) -> Tuple[float, float]:
    """Place the ball directly in front of a robot's flat kicker plate."""
    return (
        x_m + offset_m * math.cos(heading_rad),
        y_m + offset_m * math.sin(heading_rad),
    )


def wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def launch_ball_in_grsim(connection: Any, x_m: float, y_m: float,
                         vx_mps: float, vy_mps: float) -> None:
    """Set ball position and velocity directly via grSim replacement packet.

    Used only as a reliable fallback if a dummy shooter's physical kicker bar
    misses contact by a millimeter in grSim.
    """
    from TeamControl.network.proto2 import grSim_Packet_pb2, grSim_Replacement_pb2

    replacement = grSim_Replacement_pb2.grSim_Replacement()
    replacement.ball.x = float(x_m)
    replacement.ball.y = float(y_m)
    replacement.ball.vx = float(vx_mps)
    replacement.ball.vy = float(vy_mps)
    packet = grSim_Packet_pb2.grSim_Packet()
    packet.replacement.CopyFrom(replacement)
    sender = connection.senders[False]
    sender.sock.sendto(packet.SerializeToString(), sender.destination)


@dataclass
class EpisodeSetup:
    """Initial placement and controllers for a single episode trial.

    ``robots``: list of ``(is_yellow, robot_id, x_m, y_m, heading_deg)`` to place on field.
                Any robot not listed here is automatically switched off off-field.
    ``ball``: ``(x_m, y_m)`` initial ball position at rest.
    ``controllers``: mapping ``(is_yellow, robot_id) -> strategy``; strategies listed in
                     ``noisy_slots`` receive the noisy ``seen`` state, while scripted dummy
                     bots receive the exact ``state`` so the test stimulus itself is reproducible.
    """

    robots: List[Tuple[bool, int, float, float, float]]
    ball: Tuple[float, float]
    controllers: Dict[Tuple[bool, int], Any]
    noisy_slots: Tuple[Tuple[bool, int], ...]
    timeout_s: float
    pass_plan_target: Optional[Tuple[float, float]] = None
    on_step: Optional[Callable[[WorldState, float, Optional[str], Dict[str, Any]], Optional[Tuple[bool, str]]]] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyFactories:
    """Constructors for the four student strategies under test."""

    passer: Callable[[], Any]
    striker: Callable[[], Any]
    goalkeeper: Callable[[], Any]
    interceptor: Callable[[], Any]


@dataclass
class Scenario:
    """Definition of one role test scenario."""

    role: str
    name: str
    description: str
    build_episode: Callable[[random.Random, StrategyFactories, Any], EpisodeSetup]


@dataclass
class TrialResult:
    """Recorded metrics for one completed episode trial."""

    timestamp: str
    tag: str
    role: str
    scenario: str
    suite: str
    profile: str
    category: str
    seed: int
    noise_mm: float
    noise_deg: float
    robot_vanish: float
    ball_vanish: float
    success: int
    outcome: str
    duration_s: float
    sub_metric: int
    goals: int
    interceptions: int
    blue_fouls: int
    yellow_fouls: int
    blue_out_of_area: int
    yellow_out_of_area: int


TRIAL_CSV_FIELDS = [
    "timestamp",
    "tag",
    "role",
    "scenario",
    "suite",
    "profile",
    "category",
    "seed",
    "noise_mm",
    "noise_deg",
    "robot_vanish",
    "ball_vanish",
    "success",
    "outcome",
    "duration_s",
    "sub_metric",
    "goals",
    "interceptions",
    "blue_fouls",
    "yellow_fouls",
    "blue_out_of_area",
    "yellow_out_of_area",
]

SUMMARY_CSV_FIELDS = [
    "tag",
    "role",
    "scenario",
    "suite",
    "profile",
    "category",
    "noise_mm",
    "noise_deg",
    "robot_vanish",
    "ball_vanish",
    "trials",
    "success_rate",
    "sub_metric_rate",
    "avg_duration_s",
    "goals",
    "interceptions",
    "blue_fouls",
    "yellow_fouls",
    "blue_out_of_area",
    "yellow_out_of_area",
]


def _brake_active_robots(connection: Any, duration_s: float = 0.16) -> None:
    """Send zero-velocity commands for a few frames so ODE robot momentum dies before teleporting."""
    end_time = time.monotonic() + duration_s
    connection.stop_robots()
    while time.monotonic() < end_time:
        connection.stop_robots()
        connection.read_state(0.05)


def _settle_layout(
    connection: Any,
    robots: Sequence[Tuple[bool, int, float, float, float]],
    ball: Tuple[float, float],
    timeout_s: float = 3.5,
) -> Tuple[WorldState, float]:
    """Brake residual ODE momentum, teleport layout, and wait until vision confirms rest."""
    _brake_active_robots(connection)
    connection.place(robots, ball)
    connection.stop_robots()
    last_place_time = time.monotonic()

    deadline = last_place_time + timeout_s
    matched_frames = 0
    last_issue = "no vision frames received"

    while time.monotonic() < deadline:
        connection.stop_robots()
        result = connection.read_state(0.2)
        if result is None:
            continue
        state, now = result

        mismatch = None
        if state.ball is None:
            mismatch = "ball missing from vision"
        else:
            ball_err = math.hypot(state.ball.x_m - ball[0], state.ball.y_m - ball[1])
            if ball_err > SETTLE_POS_TOL_M:
                mismatch = f"ball at ({state.ball.x_m:.2f}, {state.ball.y_m:.2f}) != ({ball[0]:.2f}, {ball[1]:.2f})"

        if mismatch is None:
            for is_yellow, rid, rx, ry, _ in robots:
                team_map = state.robots_yellow if is_yellow else state.robots_blue
                obs = team_map.get(rid)
                if obs is None:
                    mismatch = f"robot (yellow={is_yellow}, id={rid}) missing from vision"
                    break
                r_err = math.hypot(obs.x_m - rx, obs.y_m - ry)
                if r_err > SETTLE_POS_TOL_M:
                    mismatch = (
                        f"robot (yellow={is_yellow}, id={rid}) at ({obs.x_m:.2f}, {obs.y_m:.2f}) "
                        f"!= ({rx:.2f}, {ry:.2f})"
                    )
                    break

        if mismatch is None:
            matched_frames += 1
            if matched_frames >= 2 and state.ball is not None and state.ball.vx_mps is not None:
                return state, now
        else:
            last_issue = mismatch
            matched_frames = 0
            # Throttle replacement retries so we do not reset FrameVelocityEstimator every frame
            if time.monotonic() - last_place_time >= SETTLE_RETRY_INTERVAL_S:
                connection.stop_robots()
                connection.place(robots, ball)
                connection.stop_robots()
                last_place_time = time.monotonic()

    raise RuntimeError(
        f"grSim vision did not confirm the placed start layout within {timeout_s:.1f}s "
        f"(last mismatch: {last_issue})."
    )


def _send_slot_intents(
    connection: Any,
    state: WorldState,
    seen: WorldState,
    controllers: Mapping[Tuple[bool, int], Any],
    noisy_slots: Sequence[Tuple[bool, int]],
) -> None:
    """Query active controllers and send commands using the true heading from ``state``."""
    from ssl_strategy_api.adapters.team_control import to_team_control_commands

    noisy_set = set(noisy_slots)
    for slot, controller in controllers.items():
        config = SLOT_CONFIGS[slot]
        obs_state = seen if slot in noisy_set else state
        intents = controller.decide(obs_state, config)
        if not intents:
            continue
        sender = connection.senders[config.team == TeamColor.YELLOW]
        for command in to_team_control_commands(state, config, intents):
            sender.GSC.kick_speed_x = intents[command.robot_id].kick_speed_mps
            sender.send_command(command)


def run_single_episode(
    connection: Any,
    scenario: Scenario,
    factories: StrategyFactories,
    profile: NoiseProfile,
    suite_name: str,
    seed: int,
    tag: str,
    timeout_override_s: Optional[float] = None,
) -> TrialResult:
    """Execute one episode in grSim and return its TrialResult."""
    rng = random.Random(f"{scenario.role}:{scenario.name}:{seed}")

    # Clear optional shared Blue module state if present in exercise4_blue
    pass_plan = getattr(exercise4_blue, "PASS_PLAN", None)
    if isinstance(pass_plan, dict):
        pass_plan["target"] = None

    setup = scenario.build_episode(rng, factories, connection)
    if isinstance(pass_plan, dict):
        pass_plan["target"] = setup.pass_plan_target

    noise = profile.make_noise(seed)
    noise.reset()

    for slot, controller in setup.controllers.items():
        reset_fn = getattr(controller, "reset", None)
        if reset_fn is not None:
            reset_fn(seed=seed)
    # Restore initial pass plan if a strategy reset cleared or touched anything
    if isinstance(pass_plan, dict):
        pass_plan["target"] = setup.pass_plan_target

    initial_state, start_time = _settle_layout(connection, setup.robots, setup.ball)
    # Prime the noisy velocity estimator on the settled pre-start frame
    noise.apply(initial_state)

    referee = Exercise4Referee(long_stationary_seconds=None)
    referee.reset(start_time)
    out_of_area = OutOfAreaTracker()
    crashes = CrashFoulTracker()

    goals = 0
    interceptions = 0
    blue_fouls = 0
    yellow_fouls = 0
    blue_ooa = 0
    yellow_ooa = 0

    max_duration = setup.timeout_s if timeout_override_s is None else timeout_override_s
    success_bool = False
    outcome = "timeout"
    elapsed = 0.0

    setup.meta.setdefault("sub_metric", 0)
    setup.meta["start_time"] = start_time

    last_ball = initial_state.ball
    ball_missing_since: Optional[float] = None

    try:
        while True:
            result = connection.read_state(0.5)
            if result is None:
                raise RuntimeError("Lost SSL-Vision packets from grSim during episode.")
            state, now = result
            elapsed = max(0.0, now - start_time)

            b_ooa, y_ooa = out_of_area.update(state, now)
            b_foul, y_foul = crashes.update(state)
            blue_ooa += b_ooa
            yellow_ooa += y_ooa
            blue_fouls += b_foul
            yellow_fouls += y_foul

            setup.meta["blue_ooa"] = blue_ooa
            setup.meta["yellow_ooa"] = yellow_ooa
            setup.meta["blue_fouls"] = blue_fouls
            setup.meta["yellow_fouls"] = yellow_fouls

            if state.ball is not None:
                ball_missing_since = None
                last_ball = state.ball
                # Always run referee when ball position exists (catches goal/out_of_bounds even if vx_mps is None)
                ref_reason = referee.update(state, now)
                if ref_reason == "goal":
                    goals += 1
                elif ref_reason == "interception":
                    interceptions += 1

                if setup.on_step is not None:
                    verdict = setup.on_step(state, elapsed, ref_reason, setup.meta)
                    if verdict is not None:
                        success_bool, outcome = verdict
                        break
            else:
                # Raw grSim vision has 0% internal vanish noise: if state.ball stays None,
                # the ball physically flew over the wall / off the green table out of camera range.
                if ball_missing_since is None:
                    ball_missing_since = now
                elif (now - ball_missing_since) >= RAW_BALL_MISSING_LIMIT_S:
                    off_reason = "out_of_bounds"
                    if last_ball is not None:
                        px = last_ball.x_m + (last_ball.vx_mps or 0.0) * 0.15
                        py = last_ball.y_m + (last_ball.vy_mps or 0.0) * 0.15
                        half_len = state.field.length_m / 2.0
                        half_goal = state.field.goal_width_m / 2.0
                        if px >= half_len - 0.08 and abs(py) <= half_goal:
                            off_reason = "goal"
                            goals += 1
                        elif px <= -half_len + 0.08 and abs(py) <= half_goal:
                            off_reason = "own_goal"
                    if setup.on_step is not None:
                        verdict = setup.on_step(state, elapsed, off_reason, setup.meta)
                        if verdict is not None:
                            success_bool, outcome = verdict
                            break
                    success_bool, outcome = False, off_reason
                    break

            if elapsed >= max_duration:
                if "on_timeout" in setup.meta:
                    success_bool, outcome = setup.meta["on_timeout"](state, setup.meta)
                else:
                    success_bool, outcome = False, "timeout"
                break

            seen = noise.apply(state)
            _send_slot_intents(connection, state, seen, setup.controllers, setup.noisy_slots)
    finally:
        for sender in getattr(connection, "senders", {}).values():
            if hasattr(sender, "GSC"):
                sender.GSC.kick_speed_x = 0.0
        connection.stop_robots()

    return TrialResult(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        tag=tag,
        role=scenario.role,
        scenario=scenario.name,
        suite=suite_name,
        profile=profile.name,
        category=profile.category,
        seed=seed,
        noise_mm=profile.noise_mm,
        noise_deg=profile.noise_deg,
        robot_vanish=profile.robot_vanish,
        ball_vanish=profile.ball_vanish,
        success=int(bool(success_bool)),
        outcome=outcome,
        duration_s=round(elapsed, 3),
        sub_metric=int(setup.meta.get("sub_metric", 0)),
        goals=goals,
        interceptions=interceptions,
        blue_fouls=blue_fouls,
        yellow_fouls=yellow_fouls,
        blue_out_of_area=blue_ooa,
        yellow_out_of_area=yellow_ooa,
    )


class CsvResultLogger:
    """Incremental trial CSV writer and end-of-run summary aggregator."""

    def __init__(self, output_dir: Path, tag: str, enabled: bool = True) -> None:
        self.output_dir = output_dir
        self.enabled = enabled
        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.trials_path = self.output_dir / f"{tag}_trials.csv"
        self.summary_path = self.output_dir / f"{tag}_summary.csv"
        self.results: List[TrialResult] = []
        self._initialized = False

    def append(self, trial: TrialResult) -> None:
        self.results.append(trial)
        if not self.enabled:
            return
        mode = "a" if self._initialized else "w"
        with self.trials_path.open(mode, newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=TRIAL_CSV_FIELDS)
            if not self._initialized:
                writer.writeheader()
                self._initialized = True
            writer.writerow(trial.__dict__)

    def write_summary(self) -> List[Dict[str, Any]]:
        grouped: Dict[Tuple[str, str, str], List[TrialResult]] = defaultdict(list)
        order: List[Tuple[str, str, str]] = []
        for item in self.results:
            key = (item.role, item.scenario, item.profile)
            if key not in grouped:
                order.append(key)
            grouped[key].append(item)

        rows: List[Dict[str, Any]] = []
        for key in order:
            batch = grouped[key]
            first = batch[0]
            n = len(batch)
            row = {
                "tag": first.tag,
                "role": first.role,
                "scenario": first.scenario,
                "suite": first.suite,
                "profile": first.profile,
                "category": first.category,
                "noise_mm": first.noise_mm,
                "noise_deg": first.noise_deg,
                "robot_vanish": first.robot_vanish,
                "ball_vanish": first.ball_vanish,
                "trials": n,
                "success_rate": round(sum(t.success for t in batch) / n, 4),
                "sub_metric_rate": round(sum(t.sub_metric for t in batch) / n, 4),
                "avg_duration_s": round(sum(t.duration_s for t in batch) / n, 3),
                "goals": sum(t.goals for t in batch),
                "interceptions": sum(t.interceptions for t in batch),
                "blue_fouls": sum(t.blue_fouls for t in batch),
                "yellow_fouls": sum(t.yellow_fouls for t in batch),
                "blue_out_of_area": sum(t.blue_out_of_area for t in batch),
                "yellow_out_of_area": sum(t.yellow_out_of_area for t in batch),
            }
            rows.append(row)

        if self.enabled:
            with self.summary_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=SUMMARY_CSV_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
        return rows
