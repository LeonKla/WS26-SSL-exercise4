"""Plot CSV test results from ``run_tests.py`` into presentation-ready PNG charts.

================================================================================
QUICK OVERVIEW
================================================================================

1. Prerequisites
   Run inside ``grsim_venv`` (requires matplotlib):
       python -m pip install matplotlib

2. How data gets into the plotter
   Every test run via ``ssl_strategy_api.tests.run_tests`` creates two CSV files
   in ``runs/`` (unless ``--no-csv`` was passed):
     - ``runs/<tag>_summary.csv`` : pre-aggregated success rates per scenario & noise profile
     - ``runs/<tag>_trials.csv``  : raw per-episode rows (also auto-aggregated if passed directly!)

   TIP: Always give meaningful runs a short ``--tag`` (e.g. ``--tag gk_ex3`` or
   ``--tag int_ppo_v1``). That tag becomes both the filename and the default legend
   label in the plots. For quick debug/watch runs that you do not want to save,
   add ``--no-csv``.

3. Accepted inputs
   You can pass any mix of:
     - One or more ``*_summary.csv`` files
     - One or more ``*_trials.csv`` files
     - A folder path (e.g. ``runs/`` -> prefers ``*_summary.csv`` and skips duplicate trials)
     - Glob patterns (e.g. ``runs/gk_*_summary.csv``)
     - Inline legend overrides using ``"Legend Name=path/to/file.csv"``

4. Generated PNG charts (saved to ``runs/plots/`` by default)
   For every matching ``(role, scenario)`` pair found in the input CSVs:
     - ``<role>_<scenario>_tiers.png``  : grouped bar chart across ``tier0 .. tier4``
     - ``<role>_<scenario>_stress.png`` : grouped bar chart across ``tier0, stress_low/med/max``
     - ``<role>_<scenario>_oat.png``    : 2x2 line plots for the 4 linear 6-point OAT sweeps
                                          (position mm, heading deg, robot vanish, ball vanish)
     - ``<role>_overview_tiers.png``    : all scenarios of a role side-by-side in one slide image
                                          (generated when >= 2 scenarios exist for that role)

   When passing ``--metric sub``, filenames get a ``_sub`` suffix and plot the
   role's secondary metric instead of overall success:
     - Goalie      : ball-touch / active deflection rate (%)
     - Interceptor : official interception possession rate (%)
     - Passer      : pass received by Striker rate (%)
     - Striker     : pass reception rate (%)

5. Useful CLI options
   --labels "A" "B" ... : Alternative way to set legend labels in input file order
   --role <roles>       : Filter to specific role(s), e.g. ``--role goalie`` or ``--role goalie,striker``
   --scenario <names>   : Filter to specific scenario(s), e.g. ``--scenario direct,vs_striker``
   --metric success|sub : Choose main success rate (default) or sub-metric rate
   --out-dir <path>     : Target directory for PNG charts (default: ``runs/plots``)

================================================================================
EXAMPLES
================================================================================

# 1. Plot a single run (works with either _summary.csv or _trials.csv):
python -m ssl_strategy_api.tests.plot_results runs/gk_v0_summary.csv
python -m ssl_strategy_api.tests.plot_results runs/gk_v0_trials.csv

# 2. Compare 2 runs (e.g. Before vs. After filter) in one plot:
python -m ssl_strategy_api.tests.plot_results \
  "Before (Ex3)=runs/gk_ex3_summary.csv" \
  "After (Filtered)=runs/gk_filtered_summary.csv"

# 3. Compare 5-6 iterations together in the same chart (bars & OAT curves adjust automatically):
python -m ssl_strategy_api.tests.plot_results \
  "1. Ex3 Raw=runs/gk_raw_summary.csv" \
  "2. Ball Filter=runs/gk_bfilter_summary.csv" \
  "3. Repeat Cmd=runs/gk_repeat_summary.csv" \
  "4. No Standoff=runs/gk_nostandoff_summary.csv" \
  "5. Robot Filter=runs/gk_rfilter_summary.csv" \
  "6. Final=runs/gk_final_summary.csv"

# 4. Compare using --labels instead of inline "Label=path" syntax:
python -m ssl_strategy_api.tests.plot_results \
  runs/int_rulebased_summary.csv \
  runs/int_ppo_v1_summary.csv \
  runs/int_ppo_v2_summary.csv \
  --labels "Rule-Based" "PPO v1" "PPO v2" \
  --role interceptor

# 5. Plot everything in runs/ but only for one scenario and save to a custom folder:
python -m ssl_strategy_api.tests.plot_results runs/ \
  --role goalie --scenario vs_striker --out-dir runs/plots_vs_striker

# 6. Plot the secondary metric (e.g. Goalie ball-touch % or Striker pass-catch %):
python -m ssl_strategy_api.tests.plot_results \
  "Raw=runs/gk_raw_summary.csv" \
  "Final=runs/gk_final_summary.csv" \
  --metric sub
"""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

TIER_ORDER = ["tier0", "tier1", "tier2", "tier3", "tier4"]
STRESS_ORDER = ["tier0", "stress_low", "stress_med", "stress_max"]

OAT_AXES = [
    ("oat_mm", "noise_mm", "Position Noise (mm)"),
    ("oat_deg", "noise_deg", "Heading Noise (deg)"),
    ("oat_rvan", "robot_vanish", "Robot Vanish Prob"),
    ("oat_bvan", "ball_vanish", "Ball Vanish Prob"),
]

MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def _parse_input_spec(spec: str) -> Tuple[Optional[str], Path]:
    """Parse either 'path/to/file.csv' or 'Custom Label=path/to/file.csv'."""
    if "=" in spec:
        label, raw_path = spec.split("=", 1)
        candidate = Path(raw_path.strip())
        if label.strip() and (candidate.exists() or not Path(spec).exists()):
            return label.strip(), candidate
    return None, Path(spec.strip())


def _clean_stem(path: Path) -> str:
    stem = path.stem
    for suffix in ("_summary", "_trials"):
        if stem.endswith(suffix) and len(stem) > len(suffix):
            return stem[: -len(suffix)]
    return stem


def _aggregate_trials_rows(raw_rows: Sequence[Dict[str, str]], label_override: Optional[str],
                           fallback_tag: str) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    order: List[Tuple[str, str, str]] = []
    for r in raw_rows:
        key = (r["role"], r["scenario"], r["profile"])
        if key not in grouped:
            order.append(key)
        grouped[key].append(r)

    out: List[Dict[str, Any]] = []
    for key in order:
        batch = grouped[key]
        first = batch[0]
        n = len(batch)
        tag = label_override or first.get("tag") or fallback_tag
        out.append(
            {
                "tag": tag,
                "role": first["role"],
                "scenario": first["scenario"],
                "profile": first["profile"],
                "category": first["category"],
                "noise_mm": float(first["noise_mm"]),
                "noise_deg": float(first["noise_deg"]),
                "robot_vanish": float(first["robot_vanish"]),
                "ball_vanish": float(first["ball_vanish"]),
                "trials": n,
                "success_pct": 100.0 * sum(int(x["success"]) for x in batch) / n,
                "sub_pct": 100.0 * sum(int(x.get("sub_metric", 0)) for x in batch) / n,
            }
        )
    return out


def load_any_csv_rows(
    specs: Sequence[str],
    explicit_labels: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Load rows from any mix of *_summary.csv, *_trials.csv, or directories."""
    expanded: List[Tuple[Optional[str], Path]] = []
    for idx, spec in enumerate(specs):
        inline_label, path = _parse_input_spec(spec)
        cli_label = (
            explicit_labels[idx]
            if explicit_labels is not None and idx < len(explicit_labels)
            else None
        )
        chosen_label = inline_label or cli_label
        if path.is_dir():
            # Prefer *_summary.csv inside a directory; include orphan *_trials.csv only if no summary exists
            summaries = sorted(path.glob("*_summary.csv"))
            summary_stems = {_clean_stem(p) for p in summaries}
            for s in summaries:
                expanded.append((None, s))
            for t in sorted(path.glob("*_trials.csv")):
                if _clean_stem(t) not in summary_stems:
                    expanded.append((None, t))
        else:
            expanded.append((chosen_label, path))

    # If user passed `runs/*.csv`, skip `foo_trials.csv` when `foo_summary.csv` is already in the list
    all_summary_paths = {p.resolve() for _, p in expanded if p.name.endswith("_summary.csv") and p.exists()}

    all_rows: List[Dict[str, Any]] = []
    seen_tag_slots: Dict[Tuple[str, str, str, str], Path] = {}

    for label_override, path in expanded:
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        if path.name.endswith("_trials.csv") and label_override is None:
            companion = path.with_name(_clean_stem(path) + "_summary.csv")
            if companion.exists() and companion.resolve() in all_summary_paths:
                continue

        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or [])
            raw_list = list(reader)

        if not raw_list:
            continue

        fallback_tag = _clean_stem(path)
        if "trials" in fieldnames and "success_rate" in fieldnames:
            file_rows: List[Dict[str, Any]] = []
            for raw in raw_list:
                tag = label_override or raw.get("tag") or fallback_tag
                file_rows.append(
                    {
                        "tag": tag,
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
                        "sub_pct": 100.0 * float(raw.get("sub_metric_rate", 0.0)),
                    }
                )
        elif "success" in fieldnames and "profile" in fieldnames:
            file_rows = _aggregate_trials_rows(raw_list, label_override, fallback_tag)
        else:
            raise ValueError(
                f"Unrecognized CSV format in {path} (columns: {sorted(fieldnames)}). "
                "Expected a *_summary.csv or *_trials.csv produced by run_tests.py."
            )

        # Prevent two different files that accidentally used the same internal `tag` from overwriting each other
        collision = any(
            (r["tag"], r["role"], r["scenario"], r["profile"]) in seen_tag_slots
            and seen_tag_slots[(r["tag"], r["role"], r["scenario"], r["profile"])] != path.resolve()
            for r in file_rows
        )
        if collision and label_override is None:
            for r in file_rows:
                r["tag"] = f"{r['tag']} ({fallback_tag})" if r["tag"] != fallback_tag else f"{fallback_tag}_{path.stem}"

        for r in file_rows:
            seen_tag_slots[(r["tag"], r["role"], r["scenario"], r["profile"])] = path.resolve()
            all_rows.append(r)

    return all_rows


def _draw_grouped_bars_on_ax(
    ax: Any,
    rows: Sequence[Dict[str, Any]],
    tags: Sequence[str],
    profile_order: Sequence[str],
    value_key: str,
    ylabel: str,
    subtitle: str,
) -> bool:
    by_tag_prof: Dict[Tuple[str, str], float] = {
        (r["tag"], r["profile"]): r[value_key] for r in rows
    }
    present = [p for p in profile_order if any((t, p) in by_tag_prof for t in tags)]
    # Also support custom single-profile names if neither tier nor stress matched
    if not present:
        extra = []
        for r in rows:
            if not r["category"].startswith("oat_") and r["profile"] not in extra:
                extra.append(r["profile"])
        present = extra
    if not present:
        return False

    n_tags = max(1, len(tags))
    group_span = 0.82 if n_tags >= 4 else 0.74
    width = group_span / n_tags
    xs = list(range(len(present)))

    rotate_labels = n_tags >= 4
    font_sz = 7.0 if n_tags >= 5 else (7.5 if n_tags == 4 else 8.5)

    for idx, tag in enumerate(tags):
        offset = (idx - (n_tags - 1) / 2.0) * width
        positions: List[float] = []
        vals: List[float] = []
        for x_i, prof in zip(xs, present):
            if (tag, prof) in by_tag_prof:
                positions.append(x_i + offset)
                vals.append(by_tag_prof[(tag, prof)])
        if not positions:
            continue
        bars = ax.bar(positions, vals, width=width * 0.90, label=tag)
        for bar, val in zip(bars, vals):
            y_txt = min(103.0, val + (2.2 if rotate_labels else 1.5))
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_txt,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=font_sz,
                rotation=90 if rotate_labels else 0,
            )

    ax.set_xticks(xs)
    ax.set_xticklabels(present)
    ax.set_ylim(0, 118 if rotate_labels else 112)
    ax.set_ylabel(ylabel)
    ax.set_title(subtitle, fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    return True


def _plot_bar_group(
    plt: Any,
    rows: Sequence[Dict[str, Any]],
    tags: Sequence[str],
    profile_order: Sequence[str],
    value_key: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> bool:
    active_tags = [t for t in tags if any(r["tag"] == t for r in rows)]
    if not active_tags:
        return False

    fig_w = max(7.8, 6.2 + 0.85 * len(active_tags))
    fig, ax = plt.subplots(figsize=(fig_w, 4.8))
    ok = _draw_grouped_bars_on_ax(ax, rows, active_tags, profile_order, value_key, ylabel, title)
    if not ok:
        plt.close(fig)
        return False

    if len(active_tags) > 1:
        ncol = min(4, len(active_tags))
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.08),
            ncol=ncol,
            frameon=True,
            fontsize=8.5,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return True


def _plot_role_overview(
    plt: Any,
    role: str,
    scenarios: Sequence[str],
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]],
    tags: Sequence[str],
    value_key: str,
    ylabel: str,
    out_path: Path,
) -> bool:
    if len(scenarios) < 2:
        return False

    role_rows = [r for sc in scenarios for r in grouped[(role, sc)]]
    active_tags = [t for t in tags if any(r["tag"] == t for r in role_rows)]
    if not active_tags:
        return False

    n_sc = len(scenarios)
    panel_w = max(4.6, 3.6 + 0.55 * len(active_tags))
    fig, axes = plt.subplots(1, n_sc, figsize=(panel_w * n_sc, 4.9), sharey=True)
    if n_sc == 1:
        axes = [axes]

    any_drawn = False
    for idx, (ax, sc) in enumerate(zip(axes, scenarios)):
        drawn = _draw_grouped_bars_on_ax(
            ax,
            grouped[(role, sc)],
            active_tags,
            TIER_ORDER,
            value_key,
            ylabel if idx == 0 else "",
            f"{role} / {sc}",
        )
        any_drawn = any_drawn or drawn

    if not any_drawn:
        plt.close(fig)
        return False

    if len(active_tags) > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        if not handles:
            for ax in axes[1:]:
                handles, labels = ax.get_legend_handles_labels()
                if handles:
                    break
        if handles:
            fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 1.01),
                ncol=min(5, len(active_tags)),
                frameon=True,
                fontsize=9,
            )

    fig.suptitle(f"{role.capitalize()} – Overview Across Scenarios", y=1.00, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return True


def _plot_oat_curves(
    plt: Any,
    rows: Sequence[Dict[str, Any]],
    tags: Sequence[str],
    value_key: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> bool:
    has_any_oat = any(r["category"].startswith("oat_") for r in rows)
    if not has_any_oat:
        return False

    active_tags = [t for t in tags if any(r["tag"] == t for r in rows)]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), sharey=True)
    flat_axes = [axes[0][0], axes[0][1], axes[1][0], axes[1][1]]

    for ax, (cat, field_name, xlabel) in zip(flat_axes, OAT_AXES):
        for idx, tag in enumerate(active_tags):
            x_to_vals: Dict[float, List[float]] = defaultdict(list)
            for r in rows:
                if r["tag"] != tag:
                    continue
                if r["profile"] == "tier0":
                    x_to_vals[0.0].append(r[value_key])
                elif r["category"] == cat:
                    x_to_vals[r[field_name]].append(r[value_key])
            if not x_to_vals:
                continue
            xs = sorted(x_to_vals.keys())
            ys = [sum(x_to_vals[x]) / len(x_to_vals[x]) for x in xs]
            marker = MARKERS[idx % len(MARKERS)]
            ax.plot(
                xs,
                ys,
                marker=marker,
                markersize=6,
                linewidth=2.0,
                alpha=0.88,
                label=tag,
            )

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_ylim(-4, 106)
        ax.grid(True, linestyle="--", alpha=0.35)

    if len(active_tags) > 1:
        handles, labels = flat_axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.99),
                ncol=min(4, len(active_tags)),
                frameon=True,
                fontsize=9,
            )

    fig.suptitle(title, y=1.06 if len(active_tags) > 1 else 1.01, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate PNG comparison charts from *_summary.csv or *_trials.csv files."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="CSV file(s), folder(s), or 'Label=path/to/file.csv' items to plot together",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Optional custom legend labels matching the order of input CSV files",
    )
    parser.add_argument(
        "--role",
        default=None,
        help="Optional filter by role(s), e.g. 'goalie' or 'goalie,interceptor'",
    )
    parser.add_argument(
        "--scenario",
        default=None,
        help="Optional filter by scenario(s), e.g. 'direct,vs_striker'",
    )
    parser.add_argument(
        "--metric",
        choices=("success", "sub"),
        default="success",
        help="'success' = Success Rate %%, 'sub' = Sub-Metric %% (e.g. ball touch / pass catch)",
    )
    parser.add_argument(
        "--out-dir",
        default="runs/plots",
        help="Output folder for PNG charts (default: runs/plots)",
    )
    args = parser.parse_args(argv)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for plotting. Install it with: python -m pip install matplotlib")
        return 1

    try:
        rows = load_any_csv_rows(args.inputs, explicit_labels=args.labels)
    except (FileNotFoundError, ValueError) as err:
        print(f"Error: {err}")
        return 1

    if args.role:
        wanted_roles = {r.strip().lower() for r in args.role.split(",") if r.strip()}
        rows = [r for r in rows if r["role"].lower() in wanted_roles]
    if args.scenario:
        wanted_sc = {s.strip().lower() for s in args.scenario.split(",") if s.strip()}
        rows = [r for r in rows if r["scenario"].lower() in wanted_sc]

    if not rows:
        print("No matching rows found to plot.")
        return 1

    value_key = "success_pct" if args.metric == "success" else "sub_pct"
    ylabel = "Success Rate (%)" if args.metric == "success" else "Sub-Metric Rate (%)"
    suffix = "" if args.metric == "success" else "_sub"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tags: List[str] = []
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    scenarios_by_role: Dict[str, List[str]] = defaultdict(list)
    scenario_keys: List[Tuple[str, str]] = []

    for r in rows:
        if r["tag"] not in tags:
            tags.append(r["tag"])
        key = (r["role"], r["scenario"])
        if key not in grouped:
            scenario_keys.append(key)
            scenarios_by_role[r["role"]].append(r["scenario"])
        grouped[key].append(r)

    created: List[Path] = []
    for role, scenario in scenario_keys:
        subset = grouped[(role, scenario)]

        tier_path = out_dir / f"{role}_{scenario}_tiers{suffix}.png"
        if _plot_bar_group(
            plt, subset, tags, TIER_ORDER, value_key, ylabel,
            f"{role} / {scenario} – Noise Tiers", tier_path
        ):
            created.append(tier_path)

        if any(r["category"] == "stress" for r in subset):
            stress_path = out_dir / f"{role}_{scenario}_stress{suffix}.png"
            if _plot_bar_group(
                plt, subset, tags, STRESS_ORDER, value_key, ylabel,
                f"{role} / {scenario} – Filter Stress", stress_path
            ):
                created.append(stress_path)

        oat_path = out_dir / f"{role}_{scenario}_oat{suffix}.png"
        if _plot_oat_curves(
            plt, subset, tags, value_key, ylabel,
            f"{role} / {scenario} – OAT Sensitivity (6 Linear Points)", oat_path
        ):
            created.append(oat_path)

    for role, sc_list in scenarios_by_role.items():
        overview_path = out_dir / f"{role}_overview_tiers{suffix}.png"
        if _plot_role_overview(plt, role, sc_list, grouped, tags, value_key, ylabel, overview_path):
            created.append(overview_path)

    print(f"Plotted {len(tags)} series {tags} -> {len(created)} PNG chart(s) in {out_dir}:")
    for path in created:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
