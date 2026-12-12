"""Plot summary CSVs produced by run_tests.py into PNG charts.

Usage:
  python -m ssl_strategy_api.tests.plot_results runs/v0_summary.csv
  python -m ssl_strategy_api.tests.plot_results runs/unfiltered_summary.csv runs/filtered_summary.csv --out-dir runs/plots
"""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

TIER_ORDER = ["tier0", "tier1", "tier2", "tier3", "tier4"]
STRESS_ORDER = ["tier0", "stress_low", "stress_med", "stress_max"]

OAT_AXES = [
    ("oat_mm", "noise_mm", "Position Noise (mm)"),
    ("oat_deg", "noise_deg", "Heading Noise (deg)"),
    ("oat_rvan", "robot_vanish", "Robot Vanish Prob"),
    ("oat_bvan", "ball_vanish", "Ball Vanish Prob"),
]


def load_summary_rows(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for raw in reader:
                rows.append(
                    {
                        "tag": raw["tag"],
                        "role": raw["role"],
                        "scenario": raw["scenario"],
                        "profile": raw["profile"],
                        "category": raw["category"],
                        "noise_mm": float(raw["noise_mm"]),
                        "noise_deg": float(raw["noise_deg"]),
                        "robot_vanish": float(raw["robot_vanish"]),
                        "ball_vanish": float(raw["ball_vanish"]),
                        "trials": int(raw["trials"]),
                        "success_pct": 100.0 * float(raw["success_rate"]),
                        "sub_pct": 100.0 * float(raw["sub_metric_rate"]),
                    }
                )
    return rows


def _plot_bar_group(
    plt: Any,
    rows: Sequence[Dict[str, Any]],
    tags: Sequence[str],
    profile_order: Sequence[str],
    title: str,
    out_path: Path,
) -> bool:
    by_tag_prof = {(r["tag"], r["profile"]): r["success_pct"] for r in rows}
    present = [p for p in profile_order if any((t, p) in by_tag_prof for t in tags)]
    if len(present) < 2 and not (len(present) == 1 and present[0] != "tier0"):
        return False

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    n_tags = max(1, len(tags))
    width = 0.75 / n_tags
    xs = list(range(len(present)))

    for idx, tag in enumerate(tags):
        offset = (idx - (n_tags - 1) / 2.0) * width
        vals = [by_tag_prof.get((tag, p), 0.0) for p in present]
        positions = [x + offset for x in xs]
        bars = ax.bar(positions, vals, width=width * 0.92, label=tag)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(101.5, val + 1.8),
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(xs)
    ax.set_xticklabels(present)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    if len(tags) > 1:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def _plot_oat_curves(
    plt: Any,
    rows: Sequence[Dict[str, Any]],
    tags: Sequence[str],
    title: str,
    out_path: Path,
) -> bool:
    has_any_oat = any(r["category"].startswith("oat_") for r in rows)
    if not has_any_oat:
        return False

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2), sharey=True)
    flat_axes = [axes[0][0], axes[0][1], axes[1][0], axes[1][1]]

    for ax, (cat, field_name, xlabel) in zip(flat_axes, OAT_AXES):
        for tag in tags:
            pts: List[Tuple[float, float]] = []
            # Include tier0 as the (x = 0) baseline anchor on every OAT curve
            for r in rows:
                if r["tag"] != tag:
                    continue
                if r["profile"] == "tier0":
                    pts.append((0.0, r["success_pct"]))
                elif r["category"] == cat:
                    pts.append((r[field_name], r["success_pct"]))
            pts.sort(key=lambda item: item[0])
            if pts:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                ax.plot(xs, ys, marker="o", linewidth=2.0, label=tag)

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Success Rate (%)")
        ax.set_ylim(-3, 105)
        ax.grid(True, linestyle="--", alpha=0.35)
        if len(tags) > 1:
            ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate PNG plots from summary CSV files.")
    parser.add_argument("summaries", nargs="+", help="Path(s) to <tag>_summary.csv files")
    parser.add_argument("--out-dir", default="runs/plots", help="Output folder for PNG charts (default: runs/plots)")
    args = parser.parse_args(argv)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for plotting. Install it with: python -m pip install matplotlib")
        return 1

    csv_paths = [Path(p) for p in args.summaries]
    rows = load_summary_rows(csv_paths)
    if not rows:
        print("No summary rows found.")
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tags: List[str] = []
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    scenario_keys: List[Tuple[str, str]] = []
    for r in rows:
        if r["tag"] not in tags:
            tags.append(r["tag"])
        key = (r["role"], r["scenario"])
        if key not in grouped:
            scenario_keys.append(key)
        grouped[key].append(r)

    created: List[Path] = []
    for role, scenario in scenario_keys:
        subset = grouped[(role, scenario)]
        tier_path = out_dir / f"{role}_{scenario}_tiers.png"
        if _plot_bar_group(plt, subset, tags, TIER_ORDER, f"{role} / {scenario} – Noise Tiers", tier_path):
            created.append(tier_path)

        stress_path = out_dir / f"{role}_{scenario}_stress.png"
        if any(r["category"] == "stress" for r in subset):
            if _plot_bar_group(plt, subset, tags, STRESS_ORDER, f"{role} / {scenario} – Filter Stress", stress_path):
                created.append(stress_path)

        oat_path = out_dir / f"{role}_{scenario}_oat.png"
        if _plot_oat_curves(plt, subset, tags, f"{role} / {scenario} – OAT Sensitivity (6 Linear Points)", oat_path):
            created.append(oat_path)

    print(f"Generated {len(created)} plot(s) in {out_dir}:")
    for path in created:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
