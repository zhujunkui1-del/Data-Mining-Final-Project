"""Interactive Streamlit dashboard for Taobao mobile user segmentation and profiling."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import D12_DAY_DATE, D12_PREHEAT_DATE, RANDOM_STATE
from src.dashboard.data_loader import (
    FEATURE_LABELS_ZH,
    SEGMENT_STYLES_K2,
    SEGMENT_STYLES_K3,
    SIMULATOR_PRESETS,
    load_macro_data,
    load_modeling_tables,
    load_segmenter_artifact,
    load_user_workspace,
    predict_single_user,
)

PLOTLY_BASE_LAYOUT = {
    "paper_bgcolor": "rgba(0, 0, 0, 0)",
    "plot_bgcolor": "rgba(0, 0, 0, 0)",
    "font": {"family": "Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif", "size": 13},
    "margin": {"l": 30, "r": 20, "t": 48, "b": 34},
    "legend": {
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "right",
        "x": 1.0,
    },
}


def _full_width_kwargs(widget_fn: Any) -> dict[str, Any]:
    """Use modern width='stretch' or the older use_container_width parameter."""
    params = inspect.signature(widget_fn).parameters
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


def _show_chart(fig: go.Figure) -> None:
    kwargs = _full_width_kwargs(st.plotly_chart)
    params = inspect.signature(st.plotly_chart).parameters
    layout_height = getattr(fig.layout, "height", None)
    if "height" in params and isinstance(layout_height, (int, float)):
        kwargs["height"] = int(layout_height)
    st.plotly_chart(
        fig,
        theme="streamlit",
        config={"displaylogo": False},
        **kwargs,
    )


def _show_df(
    df: pd.DataFrame,
    hide_index: bool = True,
    column_config: dict[str, Any] | None = None,
) -> None:
    kwargs = _full_width_kwargs(st.dataframe)
    exact_height = min(400, (len(df) + 1) * 35 + 4)
    st.dataframe(
        df,
        hide_index=hide_index,
        height=exact_height,
        column_config=column_config,
        **kwargs,
    )


def _place_legend_below_plot(fig: go.Figure, bottom_margin: int = 135) -> None:
    """Reserve separate space for axis labels and a wrapped legend."""
    fig.update_layout(
        legend={
            "orientation": "h",
            "yref": "container",
            "yanchor": "bottom",
            "y": 0.02,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 30, "r": 20, "t": 58, "b": bottom_margin},
    )


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        header[data-testid="stHeader"] {
            background: var(--secondary-background-color);
            border-bottom: 1px solid rgba(148, 163, 184, 0.28);
            backdrop-filter: blur(8px);
        }
        header[data-testid="stHeader"]::before {
            content: "淘宝用户画像看板";
            position: absolute;
            left: 50%;
            top: 50%;
            transform: translate(-50%, -50%);
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--text-color);
            letter-spacing: 0.03em;
            pointer-events: none;
            white-space: nowrap;
        }
        [data-testid="stAppDeployButton"] { display: none; }
        section[data-testid="stSidebar"][aria-expanded="true"] {
            width: 220px !important;
            min-width: 210px !important;
            max-width: 230px !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 2.2rem;
        }
        .block-container {
            padding-top: 4.2rem;
            padding-bottom: 2.2rem;
        }
        @keyframes softFadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }
        div[data-testid="stPlotlyChart"],
        div[data-testid="stDataFrame"] {
            animation: softFadeIn 0.24s ease-out both;
        }
        div[data-testid="stMetric"] {
            background: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 10px;
            padding: 12px 16px;
            animation: softFadeIn 0.22s ease-out both;
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            border-color: rgba(37, 99, 235, 0.45);
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.12);
        }
        .page-header {
            margin: 0 0 16px 0;
            padding-bottom: 10px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.22);
            animation: softFadeIn 0.2s ease-out both;
        }
        .page-header h2 {
            margin: 0 0 4px 0;
            color: var(--text-color);
            font-size: 1.4rem;
            font-weight: 700;
        }
        .page-header p {
            margin: 0;
            color: var(--text-color);
            opacity: 0.72;
            font-size: 0.9rem;
        }
        .persona-card {
            background: var(--secondary-background-color);
            color: var(--text-color);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 12px;
            padding: 16px 18px;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
            animation: softFadeIn 0.24s ease-out both;
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        }
        .persona-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.14);
        }
        .persona-card h4 {
            color: var(--text-color);
            margin: 4px 0 8px 0;
        }
        .persona-meta {
            font-size: 0.91rem;
            color: var(--text-color);
            opacity: 0.92;
            margin: 0 0 8px 0;
            line-height: 1.6;
        }
        .persona-desc {
            font-size: 0.86rem;
            color: var(--text-color);
            opacity: 0.76;
            margin: 0;
            line-height: 1.55;
        }
        .persona-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-bottom: 8px;
        }
        div[data-testid="stButton"] > button {
            transition: transform 0.14s ease, box-shadow 0.18s ease;
        }
        div[data-testid="stButton"] > button:active {
            transform: scale(0.97);
        }
        @media (prefers-reduced-motion: reduce) {
            div[data-testid="stPlotlyChart"],
            div[data-testid="stDataFrame"],
            div[data-testid="stMetric"],
            .page-header,
            .persona-card,
            div[data-testid="stButton"] > button {
                animation: none !important;
                transition: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_banner(section_title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-header">
            <h2>{section_title}</h2>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Plotly figure builders (compute once, emit immediately with zero lag)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _build_daily_dual_fig(daily: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=daily["date"],
            y=daily["total_events"],
            name="每日总行为量",
            marker_color="#2563EB",
            opacity=0.38,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["buy_cnt"],
            name="每日购买次数",
            mode="lines+markers",
            line={"color": "#059669", "width": 2.6},
            marker={"size": 6},
        ),
        secondary_y=True,
    )
    fig.add_vline(x=D12_PREHEAT_DATE, line_dash="dot", line_color="#94A3B8")
    fig.add_vline(x=D12_DAY_DATE, line_dash="dash", line_color="#EA580C")
    fig.add_annotation(
        x=D12_DAY_DATE,
        y=float(daily["total_events"].max()),
        text="12-12 峰值",
        showarrow=True,
        arrowhead=2,
        ax=42,
        ay=-20,
        font={"color": "#EA580C", "size": 12},
    )
    fig.update_yaxes(title_text="总行为量", secondary_y=False)
    fig.update_yaxes(title_text="购买次数", secondary_y=True)
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title="12-11 蓄水拉升与 12-12 购买爆发对比",
        xaxis_title="日期",
        height=400,
    )
    _place_legend_below_plot(fig)
    return fig


@st.cache_data(show_spinner=False)
def _build_daily_anim_fig(daily: pd.DataFrame) -> go.Figure:
    dates = daily["date"].tolist()
    max_ev = float(daily["total_events"].max()) * 1.14
    max_buy = float(daily["buy_cnt"].max()) * 1.18

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=dates[:1],
            y=daily["total_events"].iloc[:1],
            name="每日总行为量",
            marker_color="#2563EB",
            opacity=0.40,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dates[:1],
            y=daily["buy_cnt"].iloc[:1],
            name="每日购买次数",
            mode="lines+markers",
            line={"color": "#059669", "width": 2.6},
            marker={"size": 6},
        ),
        secondary_y=True,
    )

    fig.frames = [
        go.Frame(
            name=dates[i],
            data=[
                go.Bar(
                    x=dates[: i + 1],
                    y=daily["total_events"].iloc[: i + 1],
                    marker_color=[
                        "#EA580C" if d == D12_DAY_DATE else "#2563EB" for d in dates[: i + 1]
                    ],
                    opacity=0.45,
                ),
                go.Scatter(
                    x=dates[: i + 1],
                    y=daily["buy_cnt"].iloc[: i + 1],
                    mode="lines+markers",
                    line={"color": "#059669", "width": 2.6},
                    marker={"size": 6},
                ),
            ],
            traces=[0, 1],
        )
        for i in range(len(dates))
    ]
    slider_steps = [
        {
            "label": d[5:],
            "method": "animate",
            "args": [
                [d],
                {
                    "mode": "immediate",
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0},
                },
            ],
        }
        for d in dates
    ]
    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=dates,
        range=[-0.5, len(dates) - 0.5],
        title_text="日期",
    )
    fig.update_yaxes(title_text="总行为量", range=[0, max_ev], secondary_y=False)
    fig.update_yaxes(title_text="购买次数", range=[0, max_buy], secondary_y=True)
    fig.update_layout(
        **{**PLOTLY_BASE_LAYOUT, "margin": {"l": 30, "r": 20, "t": 54, "b": 85}},
        title="点击左下角播放按钮，查看 31 天行为量与购买量逐日演进",
        height=450,
        showlegend=False,
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.0,
                "y": -0.22,
                "xanchor": "left",
                "yanchor": "top",
                "showactive": False,
                "buttons": [
                    {
                        "label": "▶ 播放",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 220, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 100},
                            },
                        ],
                    },
                    {
                        "label": "⏸ 暂停",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0, "redraw": False},
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0.18,
                "y": -0.18,
                "len": 0.82,
                "currentvalue": {"prefix": "当前日期：", "visible": True, "xanchor": "right"},
                "steps": slider_steps,
            }
        ],
    )
    return fig


@st.cache_data(show_spinner=False)
def _build_daily_single_fig(
    daily: pd.DataFrame, col_key: str, col_color: str, label: str
) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=daily["date"],
            y=daily[col_key],
            mode="lines+markers",
            name=label,
            line={"color": col_color, "width": 2.5},
            marker={"size": 6},
        )
    )
    fig.add_vline(x=D12_PREHEAT_DATE, line_dash="dot", line_color="#94A3B8")
    fig.add_vline(x=D12_DAY_DATE, line_dash="dash", line_color="#EA580C")
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"31 天日趋势 · {label}",
        xaxis_title="日期",
        yaxis_title=label,
        height=390,
        showlegend=False,
    )
    return fig


@st.cache_data(show_spinner=False)
def _build_hourly_fig(
    hourly: pd.DataFrame, h_col: str, h_color: str, label: str
) -> go.Figure:
    fig = px.bar(
        hourly,
        x="hour",
        y=h_col,
        color_discrete_sequence=[h_color],
        labels={"hour": "小时", h_col: label},
        title=f"全月分小时累计 · {label}，晚间 21 至 22 时达峰值",
    )
    fig.update_xaxes(dtick=2)
    fig.update_layout(**PLOTLY_BASE_LAYOUT, height=365)
    return fig


@st.cache_data(show_spinner=False)
def _build_funnel_fig(
    funnel: pd.DataFrame, period_key: str, period_label: str
) -> go.Figure:
    sub_f = funnel[funnel["period"] == period_key].copy()
    step_names = {
        "pv": "浏览",
        "cart_or_fav": "收藏或加购",
        "cart": "加购",
        "fav": "收藏",
        "buy": "购买",
    }
    sub_f["step_zh"] = sub_f["step"].map(step_names)
    fig = go.Figure(
        go.Bar(
            y=sub_f["step_zh"][::-1],
            x=sub_f["user_cnt"][::-1],
            orientation="h",
            marker_color=["#059669", "#7C3AED", "#EA580C", "#0891B2", "#2563EB"],
            text=[
                f"{int(u):,} 人 · {r * 100:.1f}%"
                for u, r in zip(sub_f["user_cnt"][::-1], sub_f["rate_from_pv"][::-1])
            ],
            textposition="outside",
        )
    )
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"去重用户覆盖 · {period_label}",
        xaxis_title="去重用户数",
        yaxis_title="",
        xaxis_range=[0, float(sub_f["user_cnt"].max()) * 1.32],
        height=365,
    )
    return fig


@st.cache_data(show_spinner=False)
def _build_radar_fig(profiles: pd.DataFrame, is_k3: bool) -> go.Figure:
    styles = SEGMENT_STYLES_K3 if is_k3 else SEGMENT_STYLES_K2
    radar_df = profiles.copy()
    radar_df["recency_buy_inv"] = 32.0 - radar_df["mean_recency_buy"]
    radar_specs = [
        ("mean_active_days", "活跃天数"),
        ("mean_total_events", "总行为量"),
        ("mean_buy_cnt", "月均购买次数"),
        ("mean_buy_share", "平均购买占比"),
        ("mean_cart_share", "平均加购占比"),
        ("mean_d12_event_ratio", "双十二占比"),
        ("recency_buy_inv", "近期购买活跃度"),
    ]
    norm_vals = pd.DataFrame(index=radar_df.index)
    for col_name, _ in radar_specs:
        cmin = float(radar_df[col_name].min())
        cmax = float(radar_df[col_name].max())
        if cmax > cmin:
            norm_vals[col_name] = 0.15 + 0.85 * (radar_df[col_name] - cmin) / (cmax - cmin)
        else:
            norm_vals[col_name] = 0.55

    theta_labels = [lbl for _, lbl in radar_specs]
    fig = go.Figure()
    for idx, row in radar_df.iterrows():
        cid = int(row["cluster"])
        meta = styles[cid]
        r_vals = [float(norm_vals.loc[idx, c]) for c, _ in radar_specs]
        fig.add_trace(
            go.Scatterpolar(
                r=r_vals + [r_vals[0]],
                theta=theta_labels + [theta_labels[0]],
                fill="toself",
                name=f"群 {cid} · {meta['short_name']}",
                line={"color": meta["color"], "width": 2.4},
                opacity=0.72,
            )
        )
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        polar={"radialaxis": {"visible": True, "range": [0, 1.05], "showticklabels": False}},
        height=420,
    )
    _place_legend_below_plot(fig)
    return fig


@st.cache_data(show_spinner=False)
def _build_pca_scatter_fig(
    users: pd.DataFrame,
    pca_var: tuple[float, float],
    seg_col: str,
    is_k3: bool,
    sample_n: int,
) -> go.Figure:
    styles = SEGMENT_STYLES_K3 if is_k3 else SEGMENT_STYLES_K2
    plot_users = (
        users.sample(n=sample_n, random_state=RANDOM_STATE) if sample_n < len(users) else users
    ).copy()
    plot_users["群名"] = plot_users[seg_col].map(
        {cid: f"群 {cid} · {styles[cid]['short_name']}" for cid in styles}
    )
    color_discrete = {
        f"群 {cid} · {styles[cid]['short_name']}": styles[cid]["color"] for cid in styles
    }
    fig = px.scatter(
        plot_users,
        x="pca_1",
        y="pca_2",
        color="群名",
        color_discrete_map=color_discrete,
        opacity=0.45,
        hover_data={
            "user_id": True,
            "active_days": True,
            "total_events": True,
            "buy_cnt": True,
            "pca_1": ":.2f",
            "pca_2": ":.2f",
        },
        labels={
            "pca_1": f"PC1 · {pca_var[0] * 100:.1f}%",
            "pca_2": f"PC2 · {pca_var[1] * 100:.1f}%",
        },
    )
    fig.update_traces(marker={"size": 5})
    fig.update_layout(**PLOTLY_BASE_LAYOUT, height=385)
    return fig


@st.cache_data(show_spinner=False)
def _build_boxplot_fig(
    users: pd.DataFrame, seg_col: str, is_k3: bool, chosen_feat: str
) -> go.Figure:
    styles = SEGMENT_STYLES_K3 if is_k3 else SEGMENT_STYLES_K2
    box_df = users[[seg_col, chosen_feat]].copy()
    hi_cap = float(box_df[chosen_feat].quantile(0.99))
    box_df["capped_val"] = box_df[chosen_feat].clip(upper=hi_cap)
    box_df["群名"] = box_df[seg_col].map(
        {cid: f"群 {cid} · {styles[cid]['short_name']}" for cid in styles}
    )
    feat_zh = FEATURE_LABELS_ZH.get(chosen_feat, chosen_feat)
    fig = px.box(
        box_df,
        x="群名",
        y="capped_val",
        color="群名",
        color_discrete_map={
            f"群 {cid} · {styles[cid]['short_name']}": styles[cid]["color"] for cid in styles
        },
        labels={"capped_val": feat_zh},
        title=f"各群「{feat_zh}」分布对比 · 纵轴按 P99 截断",
    )
    fig.update_layout(**PLOTLY_BASE_LAYOUT, showlegend=False, height=350)
    return fig


@st.cache_data(show_spinner=False)
def _build_pca_background_sample(users: pd.DataFrame) -> pd.DataFrame:
    bg = users[["pca_1", "pca_2", "segment_id"]].sample(
        n=2500, random_state=RANDOM_STATE
    ).copy()
    bg["群名"] = bg["segment_id"].map(
        {k: f"群 {k} · {SEGMENT_STYLES_K3[k]['short_name']}" for k in SEGMENT_STYLES_K3}
    )
    return bg


def _plot_pca_highlight(
    users: pd.DataFrame,
    pca_var: list[float],
    target_x: float,
    target_y: float,
    target_label: str,
    title: str,
) -> go.Figure:
    """Plot cached 2D PCA background and highlight a queried or simulated user."""
    bg = _build_pca_background_sample(users)
    fig = px.scatter(
        bg,
        x="pca_1",
        y="pca_2",
        color="群名",
        color_discrete_map={
            f"群 {k} · {SEGMENT_STYLES_K3[k]['short_name']}": SEGMENT_STYLES_K3[k]["color"]
            for k in SEGMENT_STYLES_K3
        },
        opacity=0.25,
        labels={
            "pca_1": f"PC1 · {pca_var[0] * 100:.1f}%",
            "pca_2": f"PC2 · {pca_var[1] * 100:.1f}%",
        },
        title=title,
    )
    fig.update_traces(marker={"size": 4})
    fig.add_trace(
        go.Scatter(
            x=[target_x],
            y=[target_y],
            mode="markers+text",
            name=target_label,
            text=[target_label],
            textposition="top center",
            marker={
                "color": "#DC2626",
                "size": 16,
                "symbol": "star",
                "line": {"color": "#FFFFFF", "width": 1.5},
            },
        )
    )
    fig.update_layout(**PLOTLY_BASE_LAYOUT, height=370)
    _place_legend_below_plot(fig)
    return fig


# ---------------------------------------------------------------------------
# Four main pages (compute figures first, then emit cleanly in one burst)
# ---------------------------------------------------------------------------


def render_macro_page(macro: dict[str, Any], users: pd.DataFrame) -> None:
    """Page 1: Platform-wide macro behavior trends, hourly rhythm, and period co-occurrence."""
    _render_banner(
        "平台宏观行为洞察",
        "阿里移动推荐算法数据集 · 2014-11-18 至 2014-12-18 共 31 天，完整覆盖双十二周期",
    )

    report = macro["cleaning_report"]
    daily = macro["daily"]
    hourly = macro["hourly"]
    funnel = macro["funnel"]

    buy_users = int((users["buy_cnt"] > 0).sum())
    repeat_users = int((users["buy_cnt"] >= 2).sum())
    d12_row = daily[daily["date"] == D12_DAY_DATE].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("有效行为日志", f"{report['valid_rows']:,} 条", "非法记录 0 条")
    c2.metric(
        "覆盖独立用户",
        f"{report['unique_users']:,} 人",
        f"人均 {report['valid_rows'] / report['unique_users']:.0f} 条行为",
    )
    c3.metric(
        "全月购买用户占比",
        f"{buy_users / len(users) * 100:.2f}%",
        f"复购 2 次以上占 {repeat_users / len(users) * 100:.1f}%",
    )
    c4.metric(
        "双十二当日峰值",
        f"{int(d12_row['total_events']):,} 条",
        f"当日购买 {int(d12_row['buy_cnt']):,} 次",
    )

    st.subheader("31 天行为趋势与双十二波动")
    view_mode = st.radio(
        "趋势视图",
        ["双轴叠加：总行为量与购买量", "动态播放：31 天行为演进", "单指标自由切换"],
        horizontal=True,
    )

    if view_mode.startswith("双轴"):
        fig_daily = _build_daily_dual_fig(daily)
    elif view_mode.startswith("动态播放"):
        fig_daily = _build_daily_anim_fig(daily)
    else:
        metric_map = {
            "总行为量": ("total_events", "#2563EB"),
            "浏览次数": ("pv_cnt", "#2563EB"),
            "加购次数": ("cart_cnt", "#EA580C"),
            "收藏次数": ("fav_cnt", "#7C3AED"),
            "购买次数": ("buy_cnt", "#059669"),
            "活跃用户数 UV": ("active_uv", "#0891B2"),
            "当日购买 UV 占比": ("pv_to_buy_rate", "#DC2626"),
        }
        selected_metric = st.selectbox("选择指标", list(metric_map.keys()), index=4)
        col_key, col_color = metric_map[selected_metric]
        fig_daily = _build_daily_single_fig(daily, col_key, col_color, selected_metric)
    _show_chart(fig_daily)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("24 小时活跃作息")
        hour_metric = st.radio(
            "小时指标",
            ["总行为量", "购买量", "加购量", "活跃 UV"],
            horizontal=True,
            key="hour_metric",
        )
        h_map = {
            "总行为量": ("total_events", "#2563EB"),
            "购买量": ("buy_cnt", "#059669"),
            "加购量": ("cart_cnt", "#EA580C"),
            "活跃 UV": ("active_uv", "#7C3AED"),
        }
        h_col, h_color = h_map[hour_metric]
        fig_hour = _build_hourly_fig(hourly, h_col, h_color, hour_metric)
        _show_chart(fig_hour)

    with col_right:
        st.subheader("四时期行为共现覆盖")
        period_labels = {
            "overall": "全月 31 天",
            "normal": "平日 29 天",
            "d12_preheat": "12-11 预热日",
            "d12_day": "12-12 当天",
        }
        period_key = st.selectbox(
            "观察时期",
            list(period_labels.keys()),
            format_func=lambda k: period_labels[k],
        )
        fig_funnel = _build_funnel_fig(funnel, period_key, period_labels[period_key])
        _show_chart(fig_funnel)
        st.caption("数据精度为小时且无会话编号，上图反映同期行为共现覆盖，不代表严格先后顺序。")

    with st.expander("查看数据审计摘要"):
        audit_rows = pd.DataFrame(
            [
                ("原始记录总数", f"{report['raw_rows']:,} 条"),
                ("有效记录数", f"{report['valid_rows']:,} 条，异常丢弃 0 条"),
                (
                    "用户 / 商品 / 类目去重数",
                    f"{report['unique_users']:,} / {report['unique_items']:,} / "
                    f"{report['unique_categories']:,}",
                ),
                (
                    "user_geohash 缺失",
                    f"{report['missing_counts']['user_geohash']:,} 条，占比 "
                    f"{report['missing_rates']['user_geohash'] * 100:.2f}%，按缺失保留",
                ),
                (
                    "四列复合键重复记录",
                    f"{report['exact_duplicate_rows']:,} 条，占比 "
                    f"{report['exact_duplicate_rate'] * 100:.2f}%，因小时粒度保留",
                ),
                ("时间范围", f"{report['time_min']} 至 {report['time_max']}"),
            ],
            columns=["审计项", "核验结果"],
        )
        _show_df(audit_rows)


def render_modeling_page(tables: dict[str, pd.DataFrame]) -> None:
    """Page 2: Multi-model comparison, feature sensitivity ARI, and seed stability."""
    _render_banner(
        "聚类对比与稳定性验证",
        "横向比较体量型与行为构成型特征口径、K-Means 与 GMM 算法表现，以及 10 组随机种子稳定性",
    )

    sens_m = tables["sensitivity_metrics"]
    sens_agr = tables["sensitivity_agreement"]
    seed_sum = tables["seed_summary"]
    seed_runs = tables["seed_runs"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "解释性主方案 · 行为构成型",
        "K-Means K=3",
        "轮廓系数 0.2092 · 最小群 20.1%",
    )
    c2.metric(
        "稳健对照方案 · 行为构成型",
        "K-Means K=2",
        "轮廓系数 0.2561 · 最小群 30.8%",
    )
    c3.metric(
        "K=3 跨种子 ARI",
        f"{seed_sum.loc[seed_sum['k'] == 3, 'pairwise_ari_mean'].iloc[0]:.4f}",
        "10 组随机初始化高度一致",
    )
    c4.metric("K=2 跨特征 ARI", "0.8159", "K=3 跨特征 ARI 为 0.4064")

    st.subheader("特征方案与算法评估曲线")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        selected_sets = st.multiselect(
            "筛选特征方案",
            ["behavior_mix", "volume_profile"],
            default=["behavior_mix", "volume_profile"],
            format_func=lambda x: "行为构成型" if x == "behavior_mix" else "体量型",
            placeholder="请选择特征方案",
        )
    with col_f2:
        selected_algos = st.multiselect(
            "筛选聚类算法",
            ["kmeans", "gaussian_mixture"],
            default=["kmeans", "gaussian_mixture"],
            format_func=lambda x: "K-Means" if x == "kmeans" else "高斯混合模型 GMM",
            placeholder="请选择聚类算法",
        )

    filtered = sens_m[
        sens_m["feature_set"].isin(selected_sets) & sens_m["algorithm"].isin(selected_algos)
    ].copy()
    if filtered.empty:
        st.warning("请至少选择一个特征方案和一个聚类算法。")
        return

    name_map = {
        ("behavior_mix", "kmeans"): "行为构成 · K-Means",
        ("behavior_mix", "gaussian_mixture"): "行为构成 · GMM",
        ("volume_profile", "kmeans"): "体量型 · K-Means",
        ("volume_profile", "gaussian_mixture"): "体量型 · GMM",
    }
    color_map = {
        "行为构成 · K-Means": "#2563EB",
        "行为构成 · GMM": "#60A5FA",
        "体量型 · K-Means": "#059669",
        "体量型 · GMM": "#EA580C",
    }
    filtered["series"] = [
        name_map[(fs, al)] for fs, al in zip(filtered["feature_set"], filtered["algorithm"])
    ]

    # Pre-build all 6 figures before rendering so widgets appear together cleanly
    fig_sil = px.line(
        filtered,
        x="k",
        y="silhouette_sample",
        color="series",
        markers=True,
        color_discrete_map=color_map,
        labels={"k": "聚类数 K", "silhouette_sample": "抽样轮廓系数", "series": "方案"},
        title="抽样轮廓系数 · 越高越好",
    )
    fig_sil.add_vline(x=3, line_dash="dash", line_color="#64748B")
    fig_sil.update_layout(**PLOTLY_BASE_LAYOUT, height=360)
    _place_legend_below_plot(fig_sil)

    fig_db = px.line(
        filtered,
        x="k",
        y="davies_bouldin",
        color="series",
        markers=True,
        color_discrete_map=color_map,
        labels={"k": "聚类数 K", "davies_bouldin": "DB 指数", "series": "方案"},
        title="Davies-Bouldin 指数 · 越低越好",
    )
    fig_db.add_vline(x=3, line_dash="dash", line_color="#64748B")
    fig_db.update_layout(**PLOTLY_BASE_LAYOUT, height=360)
    _place_legend_below_plot(fig_db)

    fig_ch = px.line(
        filtered,
        x="k",
        y="calinski_harabasz",
        color="series",
        markers=True,
        color_discrete_map=color_map,
        labels={"k": "聚类数 K", "calinski_harabasz": "CH 指数", "series": "方案"},
        title="Calinski-Harabasz 指数 · 越高越好",
    )
    fig_ch.add_vline(x=3, line_dash="dash", line_color="#64748B")
    fig_ch.update_layout(**PLOTLY_BASE_LAYOUT, height=360)
    _place_legend_below_plot(fig_ch)

    fig_min = px.line(
        filtered,
        x="k",
        y="smallest_cluster_share",
        color="series",
        markers=True,
        color_discrete_map=color_map,
        labels={"k": "聚类数 K", "smallest_cluster_share": "最小群体占比", "series": "方案"},
        title="最小群体用户占比 · 排查过小退化簇",
    )
    fig_min.update_yaxes(tickformat=".0%")
    fig_min.add_vline(x=3, line_dash="dash", line_color="#64748B")
    fig_min.update_layout(**PLOTLY_BASE_LAYOUT, height=360)
    _place_legend_below_plot(fig_min)

    agr_plot = sens_agr.copy()
    agr_labels = {
        "same_algorithm_different_feature_set": "同算法 · 换特征口径",
        "same_feature_set_different_algorithm": "同特征口径 · 换算法",
    }
    agr_plot["比较方式"] = agr_plot["comparison_type"].map(agr_labels)
    agr_plot["对比组合"] = agr_plot["candidate_a"] + " vs " + agr_plot["candidate_b"]
    fig_agr = px.bar(
        agr_plot,
        x="k",
        y="adjusted_rand_index",
        color="比较方式",
        barmode="group",
        hover_data=["对比组合"],
        color_discrete_sequence=["#2563EB", "#EA580C"],
        labels={"k": "聚类数 K", "adjusted_rand_index": "调整兰德指数 ARI"},
        title="跨特征与跨算法标签一致度",
    )
    fig_agr.update_layout(**PLOTLY_BASE_LAYOUT, height=380)
    _place_legend_below_plot(fig_agr)

    runs_plot = seed_runs.copy()
    runs_plot["方案"] = runs_plot["k"].map({2: "K=2 对照方案", 3: "K=3 推荐主方案"})
    runs_plot["seed_str"] = runs_plot["seed"].astype(str)
    fig_seed = px.scatter(
        runs_plot,
        x="seed_str",
        y="ari_vs_saved_candidate",
        color="方案",
        symbol="方案",
        color_discrete_map={"K=2 对照方案": "#059669", "K=3 推荐主方案": "#2563EB"},
        labels={"seed_str": "随机种子", "ari_vs_saved_candidate": "相对保存模型 ARI"},
        title="10 组随机初始化稳定性 · ARI 均高于 0.995",
    )
    fig_seed.update_traces(marker={"size": 10})
    fig_seed.update_yaxes(range=[0.99, 1.001])
    fig_seed.update_layout(**PLOTLY_BASE_LAYOUT, height=410)
    _place_legend_below_plot(fig_seed, bottom_margin=165)

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        _show_chart(fig_sil)
    with r1_c2:
        _show_chart(fig_db)

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        _show_chart(fig_ch)
    with r2_c2:
        _show_chart(fig_min)

    st.subheader("口径一致性与随机种子稳定性")
    col_a, col_b = st.columns(2)
    with col_a:
        _show_chart(fig_agr)
    with col_b:
        _show_chart(fig_seed)

    with st.expander("查看候选指标明细表"):
        display_df = filtered[
            [
                "series",
                "k",
                "silhouette_sample",
                "calinski_harabasz",
                "davies_bouldin",
                "smallest_cluster_share",
                "inertia",
                "bic",
            ]
        ].copy()
        display_df["smallest_cluster_pct"] = (display_df["smallest_cluster_share"] * 100).round(2)
        display_df = display_df.drop(columns=["smallest_cluster_share"]).rename(
            columns={
                "series": "方案",
                "k": "K",
                "silhouette_sample": "轮廓系数",
                "calinski_harabasz": "CH 指数",
                "davies_bouldin": "DB 指数",
                "smallest_cluster_pct": "最小群体占比",
                "inertia": "K-Means SSE",
                "bic": "GMM BIC",
            }
        )
        _show_df(
            display_df,
            column_config={
                "最小群体占比": st.column_config.ProgressColumn(
                    "最小群体占比", min_value=0, max_value=50, format="%.1f%%"
                ),
            },
        )


def render_persona_page(
    workspace: dict[str, Any],
    tables: dict[str, pd.DataFrame],
) -> None:
    """Page 3: User segment personas, radar chart, PCA scatter, strategies, and audience export."""
    _render_banner(
        "用户分群画像与运营策略",
        "支持切换 K=3 推荐主方案与 K=2 稳健对照方案，并提供精准运营名单筛选与导出",
    )

    scheme = st.radio(
        "分群方案",
        ["K=3 推荐主方案", "K=2 稳健对照方案"],
        horizontal=True,
    )
    is_k3 = scheme.startswith("K=3")

    users = workspace["users"].copy()
    pca_var = tuple(workspace["pca_var_ratio"])

    if is_k3:
        profiles = tables["rec_profiles"].copy().sort_values("cluster")
        seg_col = "segment_id"
        styles = SEGMENT_STYLES_K3
        selected_name_map = {
            cid: info["name"] for cid, info in SEGMENT_STYLES_K3.items()
        }
        audience_presets = {
            "高潜待转化：群 2 已加购或收藏但未购买": (
                "unconverted",
                2,
                "audience_high_potential_unconverted_k3.csv",
            ),
            "大促活跃客：群 1 双十二行为占比超 20%": (
                "d12_active",
                1,
                "audience_d12_focused_buyers_k3.csv",
            ),
        }
    else:
        sens_p = tables["sensitivity_profiles"]
        profiles = (
            sens_p[
                (sens_p["feature_set"] == "behavior_mix")
                & (sens_p["algorithm"] == "kmeans")
                & (sens_p["k"] == 2)
            ]
            .copy()
            .sort_values("cluster")
        )
        profiles["segment_name"] = profiles["cluster"].map(
            {cid: info["name"] for cid, info in SEGMENT_STYLES_K2.items()}
        )
        seg_col = "segment_k2_id"
        styles = SEGMENT_STYLES_K2
        selected_name_map = {
            cid: info["name"] for cid, info in SEGMENT_STYLES_K2.items()
        }
        audience_presets = {
            "低活跃待转化：群 1 已加购或收藏但未购买": (
                "unconverted",
                1,
                "audience_low_activity_unconverted_k2.csv",
            ),
            "高活跃大促客：群 0 双十二行为占比超 20%": (
                "d12_active",
                0,
                "audience_high_activity_d12_k2.csv",
            ),
        }
    selected_name_col = "selected_segment_name"
    users[selected_name_col] = users[seg_col].map(selected_name_map)

    cols = st.columns(len(profiles))
    for col, (_, row) in zip(cols, profiles.iterrows()):
        cid = int(row["cluster"])
        meta = styles[cid]
        with col:
            st.markdown(
                f"""
                <div class="persona-card" style="border-top: 4px solid {meta['color']};">
                    <span class="persona-badge"
                          style="background:{meta['color']}24; color:{meta['color']};">
                        群 {cid} · {meta['tag']}
                    </span>
                    <h4>{row['segment_name']}</h4>
                    <p class="persona-meta">
                        <b>人数</b>：{int(row['users']):,} 人 · 占比 <b>{row['share'] * 100:.2f}%</b><br>
                        <b>购买用户占比</b>：{row['buyer_share'] * 100:.2f}%<br>
                        <b>月均总行为</b>：{row['mean_total_events']:.1f} 次 &nbsp;|&nbsp;
                        <b>月均购买</b>：{row['mean_buy_cnt']:.2f} 次<br>
                        <b>平均购买占比</b>：{row['mean_buy_share'] * 100:.2f}% &nbsp;|&nbsp;
                        <b>双十二占比</b>：{row['mean_d12_event_ratio'] * 100:.2f}%
                    </p>
                    <p class="persona-desc">{meta['summary']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")
    left_col, right_col = st.columns(2)
    fig_radar = _build_radar_fig(profiles, is_k3)
    with left_col:
        st.subheader("多维特征雷达图")
        _show_chart(fig_radar)

    with right_col:
        st.subheader("PCA 二维分群分布")
        sample_n = st.slider("散点抽样人数", 1000, 10000, 4000, step=1000)
        fig_pca = _build_pca_scatter_fig(users, pca_var, seg_col, is_k3, sample_n)
        _show_chart(fig_pca)
        st.caption(
            "每个点代表一位用户，颜色表示所属群。PC1 和 PC2 是 16 个标准化行为特征"
            "组合得到的前两个主成分，轴上的百分比表示各自解释的特征方差比例。"
        )

    st.subheader("单指标跨群分布对比")
    inspect_features = [
        "active_days",
        "total_events",
        "buy_cnt",
        "buy_share",
        "cart_share",
        "recency_buy",
        "unique_categories",
        "d12_event_ratio",
        "night_ratio",
        "top1_cat_ratio",
    ]
    chosen_feat = st.selectbox(
        "选择特征",
        inspect_features,
        format_func=lambda c: FEATURE_LABELS_ZH.get(c, c),
    )
    fig_box = _build_boxplot_fig(users, seg_col, is_k3, chosen_feat)
    _show_chart(fig_box)

    st.subheader("差异化运营策略与汇总表")
    for _, row in profiles.iterrows():
        cid = int(row["cluster"])
        meta = styles[cid]
        st.info(f"**群 {cid} · {row['segment_name']}**：{meta['strategy']}")

    table_view = pd.DataFrame(
        {
            "群号": profiles["cluster"].astype(int),
            "群体名称": profiles["segment_name"],
            "用户数": profiles["users"].astype(int),
            "用户占比": (profiles["share"] * 100).round(2),
            "购买用户占比": (profiles["buyer_share"] * 100).round(2),
            "平均活跃天数": profiles["mean_active_days"].round(2),
            "平均总行为": profiles["mean_total_events"].round(1),
            "平均购买次数": profiles["mean_buy_cnt"].round(2),
            "平均购买占比": (profiles["mean_buy_share"] * 100).round(2),
            "双十二占比": (profiles["mean_d12_event_ratio"] * 100).round(2),
        }
    )
    _show_df(
        table_view,
        column_config={
            "用户占比": st.column_config.ProgressColumn(
                "用户占比", min_value=0, max_value=100, format="%.1f%%"
            ),
            "购买用户占比": st.column_config.ProgressColumn(
                "购买用户占比", min_value=0, max_value=100, format="%.1f%%"
            ),
        },
    )
    st.download_button(
        "下载当前分群画像汇总表 CSV",
        data=table_view.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"segment_profiles_{'k3' if is_k3 else 'k2'}.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("精准运营名单筛选与导出")
    st.caption("按群体与行为条件圈选目标用户，直接导出 CSV 供业务触达。")

    preset_choice = st.radio(
        "快捷圈选模板",
        ["自定义筛选", *audience_presets],
        horizontal=True,
        key=f"audience_presets_{'k3' if is_k3 else 'k2'}",
    )

    preset_config = audience_presets.get(preset_choice)
    if preset_config is not None:
        preset_kind, preset_segment_id, export_filename = preset_config
        selected_segment = users[seg_col] == preset_segment_id
        if preset_kind == "unconverted":
            target_df = users[
                selected_segment
                & (users["buy_cnt"] == 0)
                & ((users["cart_cnt"] + users["fav_cnt"]) >= 5)
            ].copy()
        else:
            target_df = users[
                selected_segment & (users["d12_event_ratio"] >= 0.20)
            ].copy()
    else:
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            sel_segs = st.multiselect(
                "目标群体",
                sorted(styles.keys()),
                default=sorted(styles.keys()),
                format_func=lambda cid: f"群 {cid} · {styles[cid]['short_name']}",
                placeholder="请选择群体",
            )
        with f2:
            buy_filter = st.selectbox("购买状态", ["全部", "仅已购买", "仅未购买"])
        with f3:
            min_intent = st.slider("最低加购+收藏次数", 0, 100, 0)
        with f4:
            min_days = st.slider("最低活跃天数", 1, 31, 1)

        mask = (
            users[seg_col].isin(sel_segs)
            & ((users["cart_cnt"] + users["fav_cnt"]) >= min_intent)
            & (users["active_days"] >= min_days)
        )
        if buy_filter == "仅已购买":
            mask = mask & (users["buy_cnt"] > 0)
        elif buy_filter == "仅未购买":
            mask = mask & (users["buy_cnt"] == 0)
        target_df = users[mask].copy()
        export_filename = "audience_custom_export.csv"

    m1, m2, m3 = st.columns(3)
    m1.metric("命中用户数", f"{len(target_df):,} 人", f"占全站 {len(target_df) / len(users) * 100:.2f}%")
    m2.metric(
        "命中群体均加购+收藏",
        f"{(target_df['cart_cnt'] + target_df['fav_cnt']).mean():.1f} 次"
        if not target_df.empty
        else "0 次",
    )
    m3.metric(
        "命中群体均购买次数",
        f"{target_df['buy_cnt'].mean():.2f} 次" if not target_df.empty else "0 次",
    )

    if not target_df.empty:
        preview_cols = [
            "user_id",
            seg_col,
            selected_name_col,
            "active_days",
            "total_events",
            "cart_cnt",
            "fav_cnt",
            "buy_cnt",
            "d12_event_ratio",
        ]
        export_df = target_df[preview_cols].rename(
            columns={seg_col: "segment_id", selected_name_col: "segment_name"}
        )
        preview = (
            export_df
            .sort_values(by=["cart_cnt", "total_events"], ascending=False)
            .head(50)
            .rename(
                columns={
                    "user_id": "用户 ID",
                    "segment_name": "所属群体",
                    "active_days": "活跃天数",
                    "total_events": "总行为数",
                    "cart_cnt": "加购次数",
                    "fav_cnt": "收藏次数",
                    "buy_cnt": "购买次数",
                    "d12_event_ratio": "双十二占比",
                }
            )
        )
        _show_df(preview)
        st.download_button(
            f"导出全部 {len(target_df):,} 名目标用户名单 CSV",
            data=export_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=export_filename,
            mime="text/csv",
        )
    else:
        st.warning("当前筛选条件下无命中用户，请适当放宽阈值。")


def render_user_lookup_page(
    workspace: dict[str, Any],
    artifact: dict[str, Any],
) -> None:
    """Page 4: Single real-user lookup and live interactive segment simulator."""
    _render_banner(
        "单用户查询与实时分群预测",
        "检索 10,000 名真实用户的个体画像，或通过滑块与人设预设实时调用聚类模型预测分群",
    )

    users = workspace["users"]
    pca = workspace["pca"]
    pca_var = workspace["pca_var_ratio"]

    # Use explicit mode switcher instead of st.tabs to prevent hidden-tab table/chart squishing
    sub_mode = st.radio(
        "操作模式",
        ["真实用户档案查询", "模拟新用户实时预测"],
        horizontal=True,
        key="page4_mode",
    )

    if sub_mode == "真实用户档案查询":
        if "uid_input" not in st.session_state:
            st.session_state["uid_input"] = str(users["user_id"].iloc[0])

        def _pick_random_uid(seg_id: int) -> None:
            counter = int(st.session_state.get("random_uid_pick_counter", 0))
            seed = RANDOM_STATE + counter
            st.session_state["random_uid_pick_counter"] = counter + 1
            st.session_state["uid_input"] = str(
                users.loc[users["segment_id"] == seg_id, "user_id"]
                .sample(n=1, random_state=seed)
                .iloc[0]
            )

        c_input, c_btn0, c_btn1, c_btn2 = st.columns([3, 1.2, 1.2, 1.2])
        with c_btn0:
            st.button("随机抽群 0", on_click=_pick_random_uid, args=(0,))
        with c_btn1:
            st.button("随机抽群 1", on_click=_pick_random_uid, args=(1,))
        with c_btn2:
            st.button("随机抽群 2", on_click=_pick_random_uid, args=(2,))
        with c_input:
            uid_query = st.text_input(
                "输入用户 ID",
                key="uid_input",
                placeholder="例如 100001878",
            ).strip()

        matched = users[users["user_id"] == uid_query]
        if matched.empty:
            st.warning(f"未找到用户 ID `{uid_query}`，请重新输入或点击右侧随机抽样。")
            return

        u = matched.iloc[0]
        cid = int(u["segment_id"])
        meta = SEGMENT_STYLES_K3[cid]

        # Pre-compute percentile table and both figures before rendering
        cmp_metrics = [
            ("active_days", "活跃天数"),
            ("total_events", "总行为次数"),
            ("buy_cnt", "购买次数"),
            ("buy_share", "购买占比"),
            ("cart_share", "加购占比"),
            ("unique_categories", "交互类目数"),
            ("d12_event_ratio", "双十二占比"),
            ("night_ratio", "夜间占比"),
        ]
        pct_rows = []
        for feat, lbl in cmp_metrics:
            pct = float((users[feat] <= u[feat]).mean() * 100)
            pct_rows.append(
                {
                    "指标": lbl,
                    "当前用户": round(float(u[feat]), 4),
                    "全站中位数": round(float(users[feat].median()), 4),
                    "全站分位": round(pct, 1),
                }
            )
        pct_df = pd.DataFrame(pct_rows)
        fig_pct = px.bar(
            pct_df,
            y="指标",
            x="全站分位",
            orientation="h",
            color_discrete_sequence=[meta["color"]],
            text="全站分位",
            title="个体指标在全站 10,000 人中的分位排名",
        )
        fig_pct.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_pct.update_xaxes(range=[0, 114])
        fig_pct.update_layout(**PLOTLY_BASE_LAYOUT, height=370)

        fig_loc = _plot_pca_highlight(
            users,
            pca_var,
            float(u["pca_1"]),
            float(u["pca_2"]),
            f"用户 {u['user_id']}",
            "该用户在 PCA 空间中的落点",
        )

        st.markdown(
            f"""
                <div class="persona-card"
                     style="border-left: 6px solid {meta['color']}; margin-bottom:14px;">
                    <span class="persona-badge"
                          style="background:{meta['color']}24; color:{meta['color']};">
                    归属群体 · 群 {cid} · {u['segment_name']}
                </span>
                <p class="persona-meta">
                    <b>用户 ID</b>：{u['user_id']} &nbsp;|&nbsp;
                    <b>活跃天数</b>：{int(u['active_days'])} / 31 天 &nbsp;|&nbsp;
                    <b>总行为</b>：{int(u['total_events']):,} 次 &nbsp;|&nbsp;
                    <b>购买</b>：{int(u['buy_cnt'])} 次
                </p>
                <p class="persona-desc"><b>建议触达策略</b>：{meta['strategy']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_l, col_r = st.columns(2)
        with col_l:
            _show_chart(fig_pct)
        with col_r:
            _show_chart(fig_loc)

        _show_df(
            pct_df,
            column_config={
                "全站分位": st.column_config.ProgressColumn(
                    "全站分位", min_value=0, max_value=100, format="%.1f%%"
                ),
            },
        )
        return

    # Mode 2: Live interactive user simulator
    default_preset = SIMULATOR_PRESETS["轻量高购占比客"]
    for key, val in default_preset.items():
        if key not in st.session_state:
            st.session_state[key] = val

    def _apply_preset(preset_name: str) -> None:
        for key, val in SIMULATOR_PRESETS[preset_name].items():
            st.session_state[key] = val
        st.session_state["pending_preset_toast"] = preset_name

    st.caption("点击下方预设可一键体验三类典型人设，也可手动调节任意滑块观察模型与红星落点变化。")
    p_cols = st.columns(len(SIMULATOR_PRESETS))
    for col, preset_name in zip(p_cols, SIMULATOR_PRESETS):
        with col:
            st.button(
                f"预设 · {preset_name}",
                on_click=_apply_preset,
                args=(preset_name,),
                **_full_width_kwargs(st.button),
            )

    s1, s2, s3 = st.columns(3)
    with s1:
        sim_active_days = st.slider("月活跃天数", 1, 31, key="sim_active_days")
        sim_pv = st.slider("浏览次数", 1, 5000, step=10, key="sim_pv")
        sim_fav = st.slider("收藏次数", 0, 200, key="sim_fav")
        sim_cart = st.slider("加购次数", 0, 200, key="sim_cart")
        sim_buy = st.slider("购买次数", 0, 100, key="sim_buy")
    with s2:
        max_buy_days = min(sim_active_days, max(sim_buy, 0))
        if max_buy_days <= 0:
            sim_buy_days = 0
        else:
            cur_bd = min(int(st.session_state["sim_buy_days"]), max_buy_days)
            st.session_state["sim_buy_days"] = cur_bd
            sim_buy_days = st.slider("购买天数", 0, max_buy_days, key="sim_buy_days")
        sim_rec_active = st.slider("最近活跃间隔天数", 0, 30, key="sim_rec_active")
        if sim_buy == 0:
            sim_rec_buy = 32
        else:
            cur_rb = min(int(st.session_state["sim_rec_buy"]), 30)
            st.session_state["sim_rec_buy"] = cur_rb
            sim_rec_buy = st.slider("最近购买间隔天数", 0, 30, key="sim_rec_buy")
        sim_items = st.slider("交互商品数", 1, 2000, step=10, key="sim_items")
        sim_cats = st.slider("交互类目数", 1, 400, step=5, key="sim_cats")
    with s3:
        max_buy_cats = min(sim_cats, sim_buy)
        if max_buy_cats <= 1:
            sim_buy_cats = max_buy_cats
        else:
            cur_bc = max(1, min(int(st.session_state["sim_buy_cats"]), max_buy_cats))
            st.session_state["sim_buy_cats"] = cur_bc
            sim_buy_cats = st.slider("购买类目数", 1, max_buy_cats, key="sim_buy_cats")
        sim_top1_cat = st.slider("主类目集中度", 0.03, 1.0, step=0.01, key="sim_top1_cat")
        sim_night = st.slider("夜间行为占比", 0.0, 1.0, step=0.01, key="sim_night")
        sim_weekend = st.slider("周末行为占比", 0.0, 1.0, step=0.01, key="sim_weekend")
        sim_d12_ev = st.slider("双十二行为占比", 0.0, 1.0, step=0.01, key="sim_d12_ev")
        sim_d12_buy = (
            0.0
            if sim_buy == 0
            else st.slider("双十二购买占比", 0.0, 1.0, step=0.01, key="sim_d12_buy")
        )
        sim_geo = st.slider("开启定位占比", 0.0, 1.0, step=0.01, key="sim_geo")

    total_ev = sim_pv + sim_fav + sim_cart + sim_buy
    raw_input = {
        "total_events": float(total_ev),
        "active_days": float(sim_active_days),
        "pv_cnt": float(sim_pv),
        "fav_cnt": float(sim_fav),
        "cart_cnt": float(sim_cart),
        "buy_cnt": float(sim_buy),
        "buy_days": float(sim_buy_days),
        "recency_active": float(sim_rec_active),
        "recency_buy": float(sim_rec_buy),
        "unique_items": float(sim_items),
        "unique_categories": float(sim_cats),
        "buy_categories": float(sim_buy_cats),
        "top1_cat_ratio": float(sim_top1_cat),
        "night_ratio": float(sim_night),
        "weekend_ratio": float(sim_weekend),
        "d12_event_ratio": float(sim_d12_ev),
        "d12_buy_ratio": float(sim_d12_buy),
        "geohash_ratio": float(sim_geo),
    }
    pred = predict_single_user(raw_input, artifact, pca)
    p_cid = pred["segment_id"]
    p_meta = SEGMENT_STYLES_K3[p_cid]

    pending_preset = st.session_state.pop("pending_preset_toast", None)
    if pending_preset:
        st.toast(f"已切换预设「{pending_preset}」→ 归类为群 {p_cid} · {pred['segment_name']}")

    dist_rows = pd.DataFrame(
        [
            {
                "群体": f"群 {cid} · {SEGMENT_STYLES_K3[cid]['short_name']}",
                "质心距离": round(pred["distances"][cid], 3),
                "相对贴近度": round(pred["proximity_scores"][cid] * 100, 1),
            }
            for cid in sorted(SEGMENT_STYLES_K3)
        ]
    )
    fig_sim_pca = _plot_pca_highlight(
        users,
        pca_var,
        pred["pca_1"],
        pred["pca_2"],
        "模拟新用户",
        "模拟用户在 PCA 空间中的实时落点",
    )

    st.markdown(
        f"""
        <div class="persona-card"
             style="border-left: 6px solid {p_meta['color']}; margin:10px 0 14px 0;">
            <span class="persona-badge"
                  style="background:{p_meta['color']}24; color:{p_meta['color']};">
                实时预测结果 · 群 {p_cid} · {pred['segment_name']}
            </span>
            <p class="persona-meta">
                模拟总行为 <b>{total_ev:,}</b> 次 · 购买占比 <b>{sim_buy / max(total_ev, 1) * 100:.2f}%</b> ·
                加购占比 <b>{sim_cart / max(total_ev, 1) * 100:.2f}%</b>
            </p>
            <p class="persona-desc"><b>建议触达策略</b>：{p_meta['strategy']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    res_l, res_r = st.columns([1.15, 1.35])
    with res_l:
        _show_df(
            dist_rows,
            column_config={
                "相对贴近度": st.column_config.ProgressColumn(
                    "相对贴近度", min_value=0, max_value=100, format="%.1f%%"
                ),
            },
        )
        st.caption("质心距离越小、贴近度越高，代表模拟用户越接近该群体中心。")
    with res_r:
        _show_chart(fig_sim_pca)


def main() -> None:
    """Configure page chrome, load cached data/model, and route via native st.navigation."""
    st.set_page_config(
        page_title="淘宝用户画像看板",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    try:
        macro = load_macro_data()
        tables = load_modeling_tables()
        artifact = load_segmenter_artifact()
        workspace = load_user_workspace()
    except FileNotFoundError as exc:
        st.error(f"初始化失败：{exc}\n\n请先运行 src/etl 与 src/models 脚本生成数据与模型。")
        st.stop()

    def _page_macro() -> None:
        render_macro_page(macro, workspace["users"])

    def _page_modeling() -> None:
        render_modeling_page(tables)

    def _page_persona() -> None:
        render_persona_page(workspace, tables)

    def _page_lookup() -> None:
        render_user_lookup_page(workspace, artifact)

    current_page = st.navigation(
        [
            st.Page(_page_macro, title="平台宏观洞察", url_path="macro", default=True),
            st.Page(_page_modeling, title="聚类对比与稳定性", url_path="modeling"),
            st.Page(_page_persona, title="用户分群与策略", url_path="persona"),
            st.Page(_page_lookup, title="单用户查询与预测", url_path="lookup"),
        ],
        position="sidebar",
    )

    with st.sidebar:
        st.divider()
        st.caption("10,000 用户 · 31 天日志\n主方案：K-Means K=3")

    current_page.run()


if __name__ == "__main__":
    main()
