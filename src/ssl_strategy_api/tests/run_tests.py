"""CLI runner for Exercise 4 grSim role tests.

Noise Profiles Overview:
  - tier0 .. tier4:
      tier0 = 0 mm,  0 deg, 0.00 robot-vanish, 0.00 ball-vanish (clean physics baseline)
      tier1 = 3 mm,  2 deg, 0.05 robot-vanish, 0.05 ball-vanish (light / README example)
      tier2 = 10 mm, 4 deg, 0.15 robot-vanish, 0.15 ball-vanish (moderate)
      tier3 = 25 mm, 7 deg, 0.30 robot-vanish, 0.30 ball-vanish (heavy)
      tier4 = 50 mm, 10 deg, 0.50 robot-vanish, 0.50 ball-vanish (tournament max)
  - Linear 6-point OAT sweeps (0 is shared from tier0):
      mm_10 .. mm_50       (step +10 mm)
      deg_2 .. deg_10      (step +2 deg)
      rvan_0.1 .. rvan_0.5 (step +0.1)
      bvan_0.1 .. bvan_0.5 (step +0.1)
  - Filter stress tests (position noise + ball vanish together):
      stress_low (15 mm, 0.15), stress_med (30 mm, 0.30), stress_max (50 mm, 0.50)

Suites (--suite):
  - quick  : tier0 + tier2 x 2 seeds (fast smoke check)
  - tiers  : tier0 .. tier4 x 8 seeds
  - oat    : tier0 + all 20 linear OAT profiles x 5 seeds
  - stress : tier0 + stress_low/med/max x 8 seeds
  - full   : deduplicated union of tiers + oat + stress

Examples:
  python -m ssl_strategy_api.tests.run_tests --role goalie --suite quick --tag v0
  python -m ssl_strategy_api.tests.run_tests --role goalie --scenario direct --suite tiers --tag v0
  python -m ssl_strategy_api.tests.run_tests --role all --suite full --tag baseline
"""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

from ssl_strategy_api.helpers.noise import (
    MAX_HEADING_NOISE_DEG,
    MAX_POSITION_NOISE_MM,
    MAX_VANISH_PROBABILITY,
)
from ssl_strategy_api.tests.goalie import GOALIE_SCENARIOS
from ssl_strategy_api.tests.harness import (
    CsvResultLogger,
    Scenario,
    StrategyFactories,
    load_strategy_class,
    run_single_episode,
)
from ssl_strategy_api.tests.interceptor import INTERCEPTOR_SCENARIOS
from ssl_strategy_api.tests.passer import PASSER_SCENARIOS
from ssl_strategy_api.tests.profiles import (
    ALL_PROFILES_BY_NAME,
    BASE_SEED,
    DEFAULT_SEEDS_TIERS,
    SUITE_NAMES,
    build_suite,
    make_custom_profile,
)
from ssl_strategy_api.tests.striker import STRIKER_SCENARIOS

SCENARIOS_BY_ROLE: Dict[str, List[Scenario]] = {
    "goalie": GOALIE_SCENARIOS,
    "interceptor": INTERCEPTOR_SCENARIOS,
    "passer": PASSER_SCENARIOS,
    "striker": STRIKER_SCENARIOS,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated grSim episode test suite for Exercise 4 roles."
    )
    parser.add_argument(
        "--role",
        default="all",
        help="Role(s) to test: goalie, interceptor, passer, striker, all, or comma-separated (default: all)",
    )
    parser.add_argument(
        "--scenario",
        default=None,
        help="Optional scenario name(s), e.g. 'direct' or 'direct,charge' (default: all in role)",
    )
    parser.add_argument(
        "--suite",
        default="quick",
        help="Noise suite ({}) or single profile name like 'tier2' or 'mm_30' (default: quick)".format(
            ", ".join(SUITE_NAMES)
        ),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="Override number of seeds per noise profile",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=BASE_SEED,
        help=f"Starting seed value for deterministic layouts & noise (default: {BASE_SEED})",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Run label used for CSV filenames in --output-dir (default: timestamp)",
    )
    parser.add_argument(
        "--output-dir",
        default="runs",
        help="Directory for <tag>_trials.csv and <tag>_summary.csv (default: runs)",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Do not write CSV files to disk (useful for quick visual/debug checks)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Optional override for max episode duration in seconds",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all scenarios and noise profiles and exit without connecting to grSim",
    )

    # Optional custom single-profile noise overrides
    parser.add_argument("--noise-mm", type=float, default=None,
                        help=f"Custom position noise in mm (0..{MAX_POSITION_NOISE_MM:g})")
    parser.add_argument("--noise-deg", type=float, default=None,
                        help=f"Custom heading noise in deg (0..{MAX_HEADING_NOISE_DEG:g})")
    parser.add_argument("--robot-vanish-prob", type=float, default=None,
                        help=f"Custom robot vanish probability (0..{MAX_VANISH_PROBABILITY:g})")
    parser.add_argument("--ball-vanish-prob", type=float, default=None,
                        help=f"Custom ball vanish probability (0..{MAX_VANISH_PROBABILITY:g})")

    # Strategy class selectors
    parser.add_argument(
        "--passer-strategy",
        default="ssl_strategy_api.strategies.exercise4_blue:PasserStrategy",
    )
    parser.add_argument(
        "--striker-strategy",
        default="ssl_strategy_api.strategies.exercise4_blue:StrikerStrategy",
    )
    parser.add_argument(
        "--goalkeeper-strategy",
        default="ssl_strategy_api.strategies.exercise4_yellow:GoalkeeperStrategy",
    )
    parser.add_argument(
        "--interceptor-strategy",
        default="ssl_strategy_api.strategies.exercise4_yellow:InterceptorStrategy",
    )

    # grSim UDP connection settings
    parser.add_argument("--command-port", type=int, default=20011)
    parser.add_argument("--vision-port", type=int, default=10020)
    parser.add_argument("--camera-count", type=int, default=4)
    return parser


def select_scenarios(role_arg: str, scenario_arg: str | None) -> List[Scenario]:
    if role_arg.strip().lower() == "all":
        roles = list(SCENARIOS_BY_ROLE.keys())
    else:
        roles = [r.strip().lower() for r in role_arg.split(",") if r.strip()]
        unknown = [r for r in roles if r not in SCENARIOS_BY_ROLE]
        if unknown:
            raise ValueError(
                f"Unknown role(s): {unknown}. Choose from {list(SCENARIOS_BY_ROLE)} or 'all'."
            )

    wanted_names = None
    if scenario_arg:
        wanted_names = {s.strip().lower() for s in scenario_arg.split(",") if s.strip()}

    selected: List[Scenario] = []
    for role in roles:
        for sc in SCENARIOS_BY_ROLE[role]:
            if wanted_names is None or sc.name.lower() in wanted_names:
                selected.append(sc)

    if not selected:
        raise ValueError(f"No matching scenarios found for role={role_arg!r}, scenario={scenario_arg!r}.")
    return selected


def print_catalog() -> None:
    print("Available Scenarios:")
    for role, scenarios in SCENARIOS_BY_ROLE.items():
        for sc in scenarios:
            print(f"  {role:12s} | {sc.name:15s} | {sc.description}")
    print("\nAvailable Noise Profiles:")
    for p in ALL_PROFILES_BY_NAME.values():
        print(
            f"  {p.name:12s} | {p.category:9s} | mm={p.noise_mm:4.1f}, deg={p.noise_deg:4.1f}, "
            f"rvan={p.robot_vanish:4.2f}, bvan={p.ball_vanish:4.2f} (default seeds={p.default_seeds})"
        )


def print_summary_table(rows: Sequence[dict]) -> None:
    if not rows:
        return
    print("\n" + "=" * 106)
    print(
        f"{'Role':11s} {'Scenario':15s} {'Profile':11s} {'N':>3s} {'Succ%':>7s} "
        f"{'Sub%':>7s} {'Avg_s':>6s} {'Goal':>5s} {'Int':>5s} {'Foul(B/Y)':>10s} {'OOA(B/Y)':>10s}"
    )
    print("-" * 106)
    for r in rows:
        fouls = f"{r['blue_fouls']}/{r['yellow_fouls']}"
        ooa = f"{r['blue_out_of_area']}/{r['yellow_out_of_area']}"
        print(
            f"{r['role']:11s} {r['scenario']:15s} {r['profile']:11s} {r['trials']:3d} "
            f"{100.0 * r['success_rate']:6.1f}% {100.0 * r['sub_metric_rate']:6.1f}% "
            f"{r['avg_duration_s']:6.2f} {r['goals']:5d} {r['interceptions']:5d} "
            f"{fouls:>10s} {ooa:>10s}"
        )
    print("=" * 106)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list:
        print_catalog()
        return 0

    try:
        scenarios = select_scenarios(args.role, args.scenario)
        custom_flags = (
            args.noise_mm,
            args.noise_deg,
            args.robot_vanish_prob,
            args.ball_vanish_prob,
        )
        if any(v is not None for v in custom_flags):
            suite_name = "custom"
            suite_plan = list(
                make_custom_profile(
                    noise_mm=args.noise_mm or 0.0,
                    noise_deg=args.noise_deg or 0.0,
                    robot_vanish=args.robot_vanish_prob or 0.0,
                    ball_vanish=args.ball_vanish_prob or 0.0,
                    seeds=args.seeds if args.seeds is not None else DEFAULT_SEEDS_TIERS,
                    base_seed=args.base_seed,
                )
            )
        else:
            suite_name = args.suite
            suite_plan = build_suite(args.suite, seeds_override=args.seeds, base_seed=args.base_seed)

        factories = StrategyFactories(
            passer=load_strategy_class(args.passer_strategy),
            striker=load_strategy_class(args.striker_strategy),
            goalkeeper=load_strategy_class(args.goalkeeper_strategy),
            interceptor=load_strategy_class(args.interceptor_strategy),
        )
    except ValueError as err:
        parser.error(str(err))
        return 2

    tag = args.tag or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    logger = CsvResultLogger(Path(args.output_dir), tag, enabled=not args.no_csv)

    total_trials = len(scenarios) * sum(len(seeds) for _, seeds in suite_plan)
    print(
        f"Starting test run tag={tag!r} | scenarios={len(scenarios)} | "
        f"profiles={len(suite_plan)} | total_trials={total_trials}",
        flush=True,
    )

    from ssl_strategy_api.adapters.grsim import GrSimConnection

    connection = GrSimConnection(
        command_port=args.command_port,
        vision_port=args.vision_port,
        camera_count=args.camera_count,
    )

    trial_idx = 0
    interrupted = False
    try:
        for scenario in scenarios:
            for profile, seeds in suite_plan:
                for seed in seeds:
                    trial_idx += 1
                    trial = run_single_episode(
                        connection=connection,
                        scenario=scenario,
                        factories=factories,
                        profile=profile,
                        suite_name=suite_name,
                        seed=seed,
                        tag=tag,
                        timeout_override_s=args.timeout,
                    )
                    logger.append(trial)
                    status = "OK  " if trial.success else "FAIL"
                    print(
                        f"[{trial_idx:4d}/{total_trials:4d}] {scenario.role}/{scenario.name:14s} | "
                        f"{profile.name:10s} | seed={seed} -> {status} "
                        f"({trial.outcome}, {trial.duration_s:.2f}s)",
                        flush=True,
                    )
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted by user; saving summary of completed trials...", flush=True)
    finally:
        connection.stop_robots()
        connection.close()

    summary_rows = logger.write_summary()
    print_summary_table(summary_rows)
    if logger.results and logger.enabled:
        print(f"Trials CSV : {logger.trials_path}")
        print(f"Summary CSV: {logger.summary_path}")
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
