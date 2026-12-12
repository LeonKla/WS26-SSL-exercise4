"""Noise profiles, suites, and seed generation for Exercise 4 tests.

Modify the constants below to adjust seed counts, add new noise profiles,
or change OAT step values.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ssl_strategy_api.helpers.noise import VisionNoise

# Default number of episode seeds per profile category (can be overridden via --seeds)
DEFAULT_SEEDS_QUICK = 2
DEFAULT_SEEDS_TIERS = 8
DEFAULT_SEEDS_OAT = 5
DEFAULT_SEEDS_STRESS = 8
BASE_SEED = 1000


@dataclass(frozen=True)
class NoiseProfile:
    """One named vision-noise configuration."""

    name: str
    category: str          # "tier", "oat_mm", "oat_deg", "oat_rvan", "oat_bvan", "stress", "custom"
    noise_mm: float = 0.0
    noise_deg: float = 0.0
    robot_vanish: float = 0.0
    ball_vanish: float = 0.0
    default_seeds: int = DEFAULT_SEEDS_TIERS

    def make_noise(self, seed: int) -> VisionNoise:
        return VisionNoise(
            position_noise_mm=self.noise_mm,
            heading_noise_deg=self.noise_deg,
            robot_vanish_probability=self.robot_vanish,
            ball_vanish_probability=self.ball_vanish,
            seed=seed,
        )


# ---------------------------------------------------------------------------
# 1. Combined Noise Tiers (tier0 .. tier4)
#    tier0: no noise (pure physics transfer check)
#    tier1: light / realistic SSL-Vision noise (matches README example)
#    tier2: moderate noise
#    tier3: heavy noise
#    tier4: maximum allowed tournament noise
# ---------------------------------------------------------------------------
TIERS: List[NoiseProfile] = [
    NoiseProfile("tier0", "tier", 0.0, 0.0, 0.00, 0.00, DEFAULT_SEEDS_TIERS),
    NoiseProfile("tier1", "tier", 3.0, 2.0, 0.05, 0.05, DEFAULT_SEEDS_TIERS),
    NoiseProfile("tier2", "tier", 10.0, 4.0, 0.15, 0.15, DEFAULT_SEEDS_TIERS),
    NoiseProfile("tier3", "tier", 25.0, 7.0, 0.30, 0.30, DEFAULT_SEEDS_TIERS),
    NoiseProfile("tier4", "tier", 50.0, 10.0, 0.50, 0.50, DEFAULT_SEEDS_TIERS),
]

# ---------------------------------------------------------------------------
# 2. Linear 6-Point One-at-a-Time (OAT) Sweeps
#    Point 0 on every axis is tier0 (0, 0, 0, 0) and is shared without re-running.
# ---------------------------------------------------------------------------
OAT_MM_VALUES: Tuple[float, ...] = (10.0, 20.0, 30.0, 40.0, 50.0)       # + 0 -> 6 linear points
OAT_DEG_VALUES: Tuple[float, ...] = (2.0, 4.0, 6.0, 8.0, 10.0)          # + 0 -> 6 linear points
OAT_RVAN_VALUES: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5)          # + 0 -> 6 linear points
OAT_BVAN_VALUES: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5)          # + 0 -> 6 linear points

OAT_PROFILES: List[NoiseProfile] = (
    [NoiseProfile(f"mm_{int(v)}", "oat_mm", noise_mm=v, default_seeds=DEFAULT_SEEDS_OAT)
     for v in OAT_MM_VALUES]
    + [NoiseProfile(f"deg_{int(v)}", "oat_deg", noise_deg=v, default_seeds=DEFAULT_SEEDS_OAT)
       for v in OAT_DEG_VALUES]
    + [NoiseProfile(f"rvan_{v:.1f}", "oat_rvan", robot_vanish=v, default_seeds=DEFAULT_SEEDS_OAT)
       for v in OAT_RVAN_VALUES]
    + [NoiseProfile(f"bvan_{v:.1f}", "oat_bvan", ball_vanish=v, default_seeds=DEFAULT_SEEDS_OAT)
       for v in OAT_BVAN_VALUES]
)

# ---------------------------------------------------------------------------
# 3. Filter Stress Profiles (position noise + ball vanish simultaneously)
# ---------------------------------------------------------------------------
STRESS_PROFILES: List[NoiseProfile] = [
    NoiseProfile("stress_low", "stress", noise_mm=15.0, ball_vanish=0.15, default_seeds=DEFAULT_SEEDS_STRESS),
    NoiseProfile("stress_med", "stress", noise_mm=30.0, ball_vanish=0.30, default_seeds=DEFAULT_SEEDS_STRESS),
    NoiseProfile("stress_max", "stress", noise_mm=50.0, ball_vanish=0.50, default_seeds=DEFAULT_SEEDS_STRESS),
]

ALL_PROFILES_BY_NAME: Dict[str, NoiseProfile] = {
    p.name: p for p in (TIERS + OAT_PROFILES + STRESS_PROFILES)
}

SUITE_NAMES = ("quick", "tiers", "oat", "stress", "full")


def build_suite(
    suite: str,
    seeds_override: Optional[int] = None,
    base_seed: int = BASE_SEED,
) -> List[Tuple[NoiseProfile, List[int]]]:
    """Return ordered ``(profile, [seed_1, ...])`` pairs for the chosen suite.

    Uses fixed deterministic seeds ``base_seed, base_seed + 1, ...`` across profiles
    so that comparing two strategy versions sees identical layouts and noise streams.
    """
    if suite == "quick":
        selected = [ALL_PROFILES_BY_NAME["tier0"], ALL_PROFILES_BY_NAME["tier2"]]
        default_override = DEFAULT_SEEDS_QUICK if seeds_override is None else seeds_override
        return [
            (p, [base_seed + i for i in range(default_override)])
            for p in selected
        ]

    if suite == "tiers":
        selected = list(TIERS)
    elif suite == "oat":
        tier0_oat = NoiseProfile("tier0", "tier", 0.0, 0.0, 0.0, 0.0, DEFAULT_SEEDS_OAT)
        selected = [tier0_oat] + list(OAT_PROFILES)
    elif suite == "stress":
        selected = [ALL_PROFILES_BY_NAME["tier0"]] + list(STRESS_PROFILES)
    elif suite == "full":
        # Deduplicated union: tier0..tier4 + all non-zero OAT points + stress_low..max
        selected = list(TIERS) + list(OAT_PROFILES) + list(STRESS_PROFILES)
    elif suite in ALL_PROFILES_BY_NAME:
        selected = [ALL_PROFILES_BY_NAME[suite]]
    else:
        valid = ", ".join(list(SUITE_NAMES) + list(ALL_PROFILES_BY_NAME))
        raise ValueError(f"Unknown suite or profile {suite!r}. Valid options: {valid}")

    plan: List[Tuple[NoiseProfile, List[int]]] = []
    for profile in selected:
        count = profile.default_seeds if seeds_override is None else seeds_override
        seeds = [base_seed + i for i in range(count)]
        plan.append((profile, seeds))
    return plan


def make_custom_profile(
    noise_mm: float,
    noise_deg: float,
    robot_vanish: float,
    ball_vanish: float,
    seeds: int = DEFAULT_SEEDS_TIERS,
    base_seed: int = BASE_SEED,
) -> Sequence[Tuple[NoiseProfile, List[int]]]:
    """Single custom noise setting from CLI flags."""
    profile = NoiseProfile(
        name="custom",
        category="custom",
        noise_mm=noise_mm,
        noise_deg=noise_deg,
        robot_vanish=robot_vanish,
        ball_vanish=ball_vanish,
        default_seeds=seeds,
    )
    return [(profile, [base_seed + i for i in range(seeds)])]
