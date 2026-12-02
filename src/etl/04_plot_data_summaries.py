"""Render report-ready figures from the three macro-statistics CSV files."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CJK_FONT_FALLBACK,
    DAILY_STATS_CSV,
    D12_DAY_DATE,
    FIGURE_DPI,
    FIGURES_DIR,
    FUNNEL_STATS_CSV,
    HOURLY_STATS_CSV,
)


BEHAVIOR_COLUMNS = [
    ("pv_cnt", "浏览 (PV)", "#2563EB"),
    ("fav_cnt", "收藏", "#7C3AED"),
    ("cart_cnt", "加购", "#EA580C"),
    ("buy_cnt", "购买", "#059669"),
]


def _configure_plot_style() -> None:
    """Use project CJK font fallbacks and consistent report styling."""
    plt.rcParams["font.sans-serif"] = CJK_FONT_FALLBACK
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["grid.color"] = "#E2E8F0"
    plt.rcParams["grid.linewidth"] = 0.8
    plt.rcParams["savefig.facecolor"] = "white"


def _require_inputs() -> None:
    """Fail early if the macro-statistics tables have not been generated."""
    missing = [
        path
        for path in [DAILY_STATS_CSV, HOURLY_STATS_CSV, FUNNEL_STATS_CSV]
        if not path.is_file()
    ]
    if missing:
        missing_text = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing macro-statistics file(s): {missing_text}")


def plot_daily_behavior() -> Path:
    """Create four aligned daily event-count panels."""
    daily = pd.read_csv(DAILY_STATS_CSV, parse_dates=["date"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes_flat = axes.flatten()

    for axis, (column, label, color) in zip(axes_flat, BEHAVIOR_COLUMNS):
        axis.plot(
            daily["date"],
            daily[column],
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=3.5,
        )
        axis.axvline(
            pd.Timestamp(D12_DAY_DATE),
            color="#64748B",
            linestyle="--",
            linewidth=1.2,
        )
        axis.set_title(label, loc="left", fontsize=12, fontweight="bold")
        axis.set_ylabel("行为记录数")
        axis.grid(axis="y")
        axis.yaxis.set_major_formatter(ticker.EngFormatter(places=0))

    for axis in axes_flat[2:]:
        axis.set_xlabel("日期")
        axis.tick_params(axis="x", rotation=35)

    fig.suptitle("淘宝移动端用户每日行为量（31天）", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output = FIGURES_DIR / "daily_behavior_trends.png"
    fig.savefig(output, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_hourly_behavior() -> Path:
    """Create four aligned hourly event-count panels."""
    hourly = pd.read_csv(HOURLY_STATS_CSV)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes_flat = axes.flatten()

    for axis, (column, label, color) in zip(axes_flat, BEHAVIOR_COLUMNS):
        axis.bar(
            hourly["hour"],
            hourly[column],
            color=color,
            width=0.78,
            alpha=0.9,
        )
        axis.set_title(label, loc="left", fontsize=12, fontweight="bold")
        axis.set_ylabel("行为记录数")
        axis.set_xlim(-0.6, 23.6)
        axis.set_xticks([0, 4, 8, 12, 16, 20, 23])
        axis.grid(axis="y")
        axis.set_axisbelow(True)
        axis.yaxis.set_major_formatter(ticker.EngFormatter(places=0))

    for axis in axes_flat[2:]:
        axis.set_xlabel("小时（24小时制）")

    fig.suptitle("淘宝移动端用户分时行为量（全月按小时汇总）", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output = FIGURES_DIR / "hourly_behavior_patterns.png"
    fig.savefig(output, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_user_coverage() -> Path:
    """Plot distinct-user coverage by behavior without implying event order."""
    funnel = pd.read_csv(FUNNEL_STATS_CSV)
    overall = funnel.loc[funnel["period"].eq("overall")].set_index("step")
    step_order = ["pv", "cart_or_fav", "cart", "fav", "buy"]
    labels = ["浏览 (PV)", "收藏或加购", "加购", "收藏", "购买"]
    counts = [int(overall.loc[step, "user_cnt"]) for step in step_order]
    rates = [float(overall.loc[step, "rate_from_pv"]) for step in step_order]
    colors = ["#2563EB", "#4F46E5", "#EA580C", "#7C3AED", "#059669"]

    fig, axis = plt.subplots(figsize=(10, 5.8))
    bars = axis.barh(labels, counts, color=colors, height=0.66)
    axis.invert_yaxis()
    axis.set_xlabel("全月去重用户数（UV）")
    axis.set_title("全月各类行为覆盖的用户数", fontsize=16, fontweight="bold")
    axis.grid(axis="x")
    axis.set_axisbelow(True)
    axis.set_xlim(0, max(counts) * 1.2)

    for bar, count, rate in zip(bars, counts, rates):
        axis.text(
            count + max(counts) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,}  ({rate:.1%} of PV UV)",
            va="center",
            fontsize=10,
        )

    fig.text(
        0.5,
        0.015,
        "用户可同时出现在多个行为类别中；该图展示同月行为覆盖，不代表先后转化路径。",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    output = FIGURES_DIR / "monthly_user_behavior_coverage.png"
    fig.savefig(output, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    """Render the three figures used by the data-preparation report."""
    _require_inputs()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()
    outputs = [
        plot_daily_behavior(),
        plot_hourly_behavior(),
        plot_user_coverage(),
    ]
    for output in outputs:
        print(f"Figure written: {output}")


if __name__ == "__main__":
    main()
