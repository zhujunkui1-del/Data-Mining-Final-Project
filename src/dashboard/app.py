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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import D12_DAY_DATE, D12_PREHEAT_DATE
from src.dashboard.data_loader import (
    FEATURE_LABELS_ZH,
    SEGMENT_STYLES_K2,
    SEGMENT_STYLES_K3,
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
    "margin": {"l": 30, "r": 20, "t": 50, "b": 35},
    "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
}


def _full_width_kwargs(widget_fn: Any) -> dict[str, Any]:
    """Return modern width='stretch' on Streamlit >=1.50, or use_container_width on older versions."""
    params = inspect.signature(widget_fn).parameters
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


def _show_chart(fig: go.Figure) -> None:
    st.plotly_chart(
        fig,
        theme="streamlit",
        config={"displaylogo": False},
        **_full_width_kwargs(st.plotly_chart),
    )


def _show_df(df: pd.DataFrame, hide_index: bool = True) -> None:
    kwargs = _full_width_kwargs(st.dataframe)
    st.dataframe(df, hide_index=hide_index, **kwargs)


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        [data-testid="stAppDeployButton"] { display: none; }
        div[data-testid="stMetric"] {
            background: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 10px;
            padding: 12px 16px;
        }
        .persona-card {
            background: var(--secondary-background-color);
            color: var(--text-color);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 12px;
            padding: 16px 18px;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
        }
        .persona-card h4 {
            color: var(--text-color);
            margin: 4px 0 8px 0;
        }
        .persona-meta {
            font-size: 0.92rem;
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
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_macro_page(macro: dict[str, Any], users: pd.DataFrame) -> None:
    """Page 1: Platform-wide macro behavior trends, hourly rhythm, and period co-occurrence."""
    st.header("平台宏观行为洞察")
    st.caption(
        "数据来源：阿里云天池阿里移动推荐算法数据集（2014-11-18 至 2014-12-18，共 31 天，涵盖双十二周期）。"
    )

    report = macro["cleaning_report"]
    daily = macro["daily"].copy()
    hourly = macro["hourly"].copy()
    funnel = macro["funnel"].copy()

    buy_users = int((users["buy_cnt"] > 0).sum())
    repeat_users = int((users["buy_cnt"] >= 2).sum())
    d12_row = daily[daily["date"] == D12_DAY_DATE].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("原始有效行为日志", f"{report['valid_rows']:,} 条", "非法记录 0 条")
    c2.metric("覆盖独立用户数", f"{report['unique_users']:,} 人", f"人均 {report['valid_rows']/report['unique_users']:.0f} 条行为")
    c3.metric("全月购买用户占比", f"{buy_users / len(users) * 100:.2f}%", f"复购(>=2次) {repeat_users / len(users) * 100:.1f}%")
    c4.metric("双十二当日行为峰值", f"{int(d12_row['total_events']):,} 条", f"当日购买 {int(d12_row['buy_cnt']):,} 次")

    st.subheader("1. 31 天每日行为量与双十二波动")
    metric_map = {
        "总行为记录数": ("total_events", "#2563EB"),
        "浏览记录数 (PV)": ("pv_cnt", "#2563EB"),
        "加购记录数": ("cart_cnt", "#EA580C"),
        "收藏记录数": ("fav_cnt", "#7C3AED"),
        "购买记录数": ("buy_cnt", "#059669"),
        "当日活跃用户数 (UV)": ("active_uv", "#0891B2"),
        "当日购买 UV / 浏览 UV": ("pv_to_buy_rate", "#DC2626"),
    }
    selected_metric = st.selectbox("选择日趋势展示指标", list(metric_map.keys()), index=4)
    col_key, col_color = metric_map[selected_metric]

    fig_daily = go.Figure()
    fig_daily.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily[col_key],
            mode="lines+markers",
            name=selected_metric,
            line={"color": col_color, "width": 2.5},
            marker={"size": 6},
        )
    )
    fig_daily.add_vline(x=D12_PREHEAT_DATE, line_dash="dot", line_color="#94A3B8")
    fig_daily.add_vline(x=D12_DAY_DATE, line_dash="dash", line_color="#EA580C")
    fig_daily.add_annotation(
        x=D12_DAY_DATE,
        y=float(daily[col_key].max()),
        text="双十二 (12-12)",
        showarrow=True,
        arrowhead=2,
        ax=40,
        ay=-25,
        font={"color": "#EA580C", "size": 12},
    )
    fig_daily.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"31 天每日趋势：{selected_metric}",
        xaxis_title="日期",
        yaxis_title=selected_metric,
        height=390,
    )
    _show_chart(fig_daily)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("2. 24 小时活跃作息分布")
        hour_metric = st.radio(
            "小时视图指标",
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
        fig_hour = px.bar(
            hourly,
            x="hour",
            y=h_col,
            color_discrete_sequence=[h_color],
            labels={"hour": "小时 (0-23时)", h_col: hour_metric},
            title=f"全月分小时累计：{hour_metric}（21–22 时达晚间高峰）",
        )
        fig_hour.update_xaxes(dtick=2)
        fig_hour.update_layout(**PLOTLY_BASE_LAYOUT, height=370)
        _show_chart(fig_hour)

    with col_right:
        st.subheader("3. 四时期行为共现用户覆盖")
        period_labels = {
            "overall": "全月汇总 (31天)",
            "normal": "平日汇总 (不含12-11/12-12)",
            "d12_preheat": "双十二预热日 (12-11)",
            "d12_day": "双十二当天 (12-12)",
        }
        period_key = st.selectbox(
            "选择观察时期",
            list(period_labels.keys()),
            format_func=lambda k: period_labels[k],
        )
        sub_f = funnel[funnel["period"] == period_key].copy()
        step_names = {
            "pv": "浏览 (PV)",
            "cart_or_fav": "收藏或加购 (并集)",
            "cart": "加购 (Cart)",
            "fav": "收藏 (Fav)",
            "buy": "购买 (Buy)",
        }
        sub_f["step_zh"] = sub_f["step"].map(step_names)
        fig_funnel = go.Figure(
            go.Bar(
                y=sub_f["step_zh"][::-1],
                x=sub_f["user_cnt"][::-1],
                orientation="h",
                marker_color=["#059669", "#7C3AED", "#EA580C", "#0891B2", "#2563EB"],
                text=[
                    f"{int(u):,} 人 ({r*100:.1f}%)"
                    for u, r in zip(sub_f["user_cnt"][::-1], sub_f["rate_from_pv"][::-1])
                ],
                textposition="outside",
            )
        )
        fig_funnel.update_layout(
            **PLOTLY_BASE_LAYOUT,
            title=f"去重用户覆盖对比：{period_labels[period_key]}",
            xaxis_title="去重用户数 (UV)",
            yaxis_title="",
            xaxis_range=[0, float(sub_f["user_cnt"].max()) * 1.28],
            height=370,
        )
        _show_chart(fig_funnel)
        st.caption(
            "口径说明：原始日志时间为小时级且不含会话或订单号，图中反映同一时期内的行为共现用户覆盖，不表示严格事件先后顺序。"
        )

    with st.expander("查看原始日志数据审计摘要（cleaning_report.json）"):
        audit_rows = pd.DataFrame(
            [
                ("原始记录总数", f"{report['raw_rows']:,}"),
                ("字段校验通过行数", f"{report['valid_rows']:,}（非法行 0）"),
                ("独立用户 / 商品 / 类目", f"{report['unique_users']:,} / {report['unique_items']:,} / {report['unique_categories']:,}"),
                ("user_geohash 缺失", f"{report['missing_counts']['user_geohash']:,} 条 ({report['missing_rates']['user_geohash']*100:.2f}%)，按缺失保留不删行"),
                ("四列复合键重复记录", f"{report['exact_duplicate_rows']:,} 条 ({report['exact_duplicate_rate']*100:.2f}%)，因小时级精度保留"),
                ("时间跨度", f"{report['time_min']} 至 {report['time_max']}"),
            ],
            columns=["审计项", "核验结果"],
        )
        _show_df(audit_rows)


def render_modeling_page(tables: dict[str, pd.DataFrame]) -> None:
    """Page 2: Multi-model comparison, feature sensitivity ARI, and seed stability."""
    st.header("聚类建模对比与稳定性验证")
    st.caption(
        "对比体量型（volume_profile）与行为构成型（behavior_mix）两套特征口径，以及 K-Means 与对角协方差 GMM 在 K=2..8 上的表现。"
    )

    sens_m = tables["sensitivity_metrics"].copy()
    sens_agr = tables["sensitivity_agreement"].copy()
    seed_sum = tables["seed_summary"].copy()
    seed_runs = tables["seed_runs"].copy()

    # Highlight headline conclusions aligned with modeling_results_draft.md
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("推荐解释性主方案", "行为构成 K-Means (K=3)", "轮廓系数 0.2092 · 最小群 20.1%")
    c2.metric("高指标对照方案", "行为构成 K-Means (K=2)", "轮廓系数 0.2561 · 最小群 30.8%")
    c3.metric("K=3 跨种子稳定性 ARI", f"{seed_sum.loc[seed_sum['k']==3, 'pairwise_ari_mean'].iloc[0]:.4f}", "10 组随机种子极度稳定")
    c4.metric("K=2 跨特征一致度 ARI", "0.8159", "K=3 跨特征 ARI 为 0.4064")

    st.subheader("1. 特征方案 × 聚类算法评估曲线 (K = 2..8)")
    col_f1, col_f2 = st.columns([2, 2])
    with col_f1:
        selected_sets = st.multiselect(
            "选择特征方案",
            ["behavior_mix", "volume_profile"],
            default=["behavior_mix", "volume_profile"],
            format_func=lambda x: "行为构成型 (behavior_mix)" if x == "behavior_mix" else "体量型 (volume_profile)",
            placeholder="请选择特征方案",
        )
    with col_f2:
        selected_algos = st.multiselect(
            "选择聚类算法",
            ["kmeans", "gaussian_mixture"],
            default=["kmeans", "gaussian_mixture"],
            format_func=lambda x: "K-Means" if x == "kmeans" else "高斯混合模型 (GMM)",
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

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        fig_sil = px.line(
            filtered,
            x="k",
            y="silhouette_sample",
            color="series",
            markers=True,
            color_discrete_map=color_map,
            labels={"k": "聚类数 K", "silhouette_sample": "抽样轮廓系数", "series": "候选方案"},
            title="抽样轮廓系数（越高分离度越好）",
        )
        fig_sil.add_vline(x=3, line_dash="dash", line_color="#64748B")
        fig_sil.update_layout(**PLOTLY_BASE_LAYOUT, height=340)
        _show_chart(fig_sil)

    with r1_c2:
        fig_db = px.line(
            filtered,
            x="k",
            y="davies_bouldin",
            color="series",
            markers=True,
            color_discrete_map=color_map,
            labels={"k": "聚类数 K", "davies_bouldin": "Davies-Bouldin 指数", "series": "候选方案"},
            title="DBI 指数（越低簇内越紧凑）",
        )
        fig_db.add_vline(x=3, line_dash="dash", line_color="#64748B")
        fig_db.update_layout(**PLOTLY_BASE_LAYOUT, height=340)
        _show_chart(fig_db)

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        fig_ch = px.line(
            filtered,
            x="k",
            y="calinski_harabasz",
            color="series",
            markers=True,
            color_discrete_map=color_map,
            labels={"k": "聚类数 K", "calinski_harabasz": "Calinski-Harabasz 指数", "series": "候选方案"},
            title="CH 指数（越高簇间区分越强）",
        )
        fig_ch.add_vline(x=3, line_dash="dash", line_color="#64748B")
        fig_ch.update_layout(**PLOTLY_BASE_LAYOUT, height=340)
        _show_chart(fig_ch)

    with r2_c2:
        fig_min = px.line(
            filtered,
            x="k",
            y="smallest_cluster_share",
            color="series",
            markers=True,
            color_discrete_map=color_map,
            labels={"k": "聚类数 K", "smallest_cluster_share": "最小群体占比", "series": "候选方案"},
            title="最小簇用户占比（排查退化微群）",
        )
        fig_min.update_yaxes(tickformat=".0%")
        fig_min.add_vline(x=3, line_dash="dash", line_color="#64748B")
        fig_min.update_layout(**PLOTLY_BASE_LAYOUT, height=340)
        _show_chart(fig_min)

    st.subheader("2. 方案敏感性（ARI 一致性）与随机种子稳定性")
    col_a, col_b = st.columns(2)
    with col_a:
        agr_plot = sens_agr.copy()
        agr_labels = {
            "same_algorithm_different_feature_set": "同算法 · 不同特征口径",
            "same_feature_set_different_algorithm": "同特征口径 · 不同算法",
        }
        agr_plot["比较维度"] = agr_plot["comparison_type"].map(agr_labels)
        agr_plot["对比组合"] = agr_plot["candidate_a"] + " vs " + agr_plot["candidate_b"]
        fig_agr = px.bar(
            agr_plot,
            x="k",
            y="adjusted_rand_index",
            color="比较维度",
            barmode="group",
            hover_data=["对比组合"],
            color_discrete_sequence=["#2563EB", "#EA580C"],
            labels={"k": "聚类数 K", "adjusted_rand_index": "调整兰德指数 (ARI)"},
            title="跨特征口径与跨算法标签一致性 (ARI)",
        )
        fig_agr.update_layout(**PLOTLY_BASE_LAYOUT, height=360)
        _show_chart(fig_agr)

    with col_b:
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
            labels={"seed_str": "随机种子 (Seed)", "ari_vs_saved_candidate": "相对已保存模型 ARI"},
            title="10 组随机初始化稳定性复核（ARI 均 > 0.995）",
        )
        fig_seed.update_traces(marker={"size": 10})
        fig_seed.update_yaxes(range=[0.99, 1.001])
        fig_seed.update_layout(**PLOTLY_BASE_LAYOUT, height=360)
        _show_chart(fig_seed)

    with st.expander("查看完整候选指标明细表"):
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
        ].rename(
            columns={
                "series": "方案",
                "k": "K",
                "silhouette_sample": "抽样轮廓系数",
                "calinski_harabasz": "CH 指数",
                "davies_bouldin": "DB 指数",
                "smallest_cluster_share": "最小群占比",
                "inertia": "K-Means SSE",
                "bic": "GMM BIC",
            }
        )
        _show_df(display_df)


def render_persona_page(
    workspace: dict[str, Any],
    tables: dict[str, pd.DataFrame],
) -> None:
    """Page 3: User segment personas, radar chart, PCA scatter, distribution & strategies."""
    st.header("用户分群画像与精细化运营策略")

    scheme = st.radio(
        "切换展示分群方案",
        ["K=3 推荐主方案（行为构成 K-Means）", "K=2 稳健对照方案（行为构成 K-Means）"],
        horizontal=True,
    )
    is_k3 = scheme.startswith("K=3")

    users = workspace["users"].copy()
    pca_var = workspace["pca_var_ratio"]

    if is_k3:
        profiles = tables["rec_profiles"].copy().sort_values("cluster")
        seg_col = "segment_id"
        styles = SEGMENT_STYLES_K3
        st.caption(
            "说明：下述行为占比均按“先计算单用户行为占比，再在群内取平均”的口径汇总，与课程论文建模结果保持一致。"
        )
    else:
        sens_p = tables["sensitivity_profiles"]
        profiles = sens_p[
            (sens_p["feature_set"] == "behavior_mix")
            & (sens_p["algorithm"] == "kmeans")
            & (sens_p["k"] == 2)
        ].copy().sort_values("cluster")
        profiles["segment_name"] = profiles["cluster"].map(
            {cid: info["name"] for cid, info in SEGMENT_STYLES_K2.items()}
        )
        seg_col = "segment_k2_id"
        styles = SEGMENT_STYLES_K2

    # Top persona cards
    cols = st.columns(len(profiles))
    for col, (_, row) in zip(cols, profiles.iterrows()):
        cid = int(row["cluster"])
        meta = styles[cid]
        with col:
            st.markdown(
                f"""
                <div class="persona-card" style="border-top: 4px solid {meta['color']};">
                    <span class="persona-badge" style="background:{meta['color']}24; color:{meta['color']};">
                        群 {cid} · {meta['tag']}
                    </span>
                    <h4>{row['segment_name']}</h4>
                    <p class="persona-meta">
                        <b>用户数</b>：{int(row['users']):,} 人（<b>{row['share']*100:.2f}%</b>）<br>
                        <b>购买用户占比</b>：{row['buyer_share']*100:.2f}%<br>
                        <b>月均总行为</b>：{row['mean_total_events']:.1f} 次 &nbsp;|&nbsp;
                        <b>月均购买</b>：{row['mean_buy_cnt']:.2f} 次<br>
                        <b>用户平均购买占比</b>：{row['mean_buy_share']*100:.2f}% &nbsp;|&nbsp;
                        <b>双十二行为占比</b>：{row['mean_d12_event_ratio']*100:.2f}%
                    </p>
                    <p class="persona-desc">{meta['summary']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")
    left_col, right_col = st.columns(2)

    # Radar chart
    with left_col:
        st.subheader("1. 各群体多维特征雷达图（组间归一化）")
        radar_df = profiles.copy()
        radar_df["recency_buy_inv"] = 32.0 - radar_df["mean_recency_buy"]
        radar_specs = [
            ("mean_active_days", "活跃天数"),
            ("mean_total_events", "总行为量"),
            ("mean_buy_cnt", "月均购买次数"),
            ("mean_buy_share", "用户平均购买占比"),
            ("mean_cart_share", "用户平均加购占比"),
            ("mean_d12_event_ratio", "双十二行为占比"),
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
        fig_radar = go.Figure()
        for idx, row in radar_df.iterrows():
            cid = int(row["cluster"])
            meta = styles[cid]
            r_vals = [float(norm_vals.loc[idx, c]) for c, _ in radar_specs]
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=r_vals + [r_vals[0]],
                    theta=theta_labels + [theta_labels[0]],
                    fill="toself",
                    name=f"群 {cid}：{meta['short_name']}",
                    line={"color": meta["color"], "width": 2.4},
                    opacity=0.72,
                )
            )
        fig_radar.update_layout(
            **PLOTLY_BASE_LAYOUT,
            polar={"radialaxis": {"visible": True, "range": [0, 1.05], "showticklabels": False}},
            height=430,
        )
        _show_chart(fig_radar)

    # PCA 2D scatter
    with right_col:
        st.subheader("2. PCA 二维降维用户分布")
        sample_n = st.slider("散点抽样展示人数（全量 10,000 人）", 1000, 10000, 4000, step=1000)
        plot_users = (
            users.sample(n=sample_n, random_state=42) if sample_n < len(users) else users
        ).copy()
        plot_users["群名"] = plot_users[seg_col].map(
            {cid: f"群 {cid}：{styles[cid]['short_name']}" for cid in styles}
        )
        color_discrete = {
            f"群 {cid}：{styles[cid]['short_name']}": styles[cid]["color"] for cid in styles
        }
        fig_pca = px.scatter(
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
                "pca_1": f"PC1 ({pca_var[0]*100:.1f}%)",
                "pca_2": f"PC2 ({pca_var[1]*100:.1f}%)",
            },
        )
        fig_pca.update_traces(marker={"size": 5})
        fig_pca.update_layout(**PLOTLY_BASE_LAYOUT, height=390)
        _show_chart(fig_pca)

    st.subheader("3. 任选特征查看各群真实分布差异")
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
        "选择特征维度",
        inspect_features,
        format_func=lambda c: f"{FEATURE_LABELS_ZH.get(c, c)} ({c})",
    )
    box_df = users.copy()
    hi_cap = float(box_df[chosen_feat].quantile(0.99))
    box_df["capped_val"] = box_df[chosen_feat].clip(upper=hi_cap)
    box_df["群名"] = box_df[seg_col].map(
        {cid: f"群 {cid}：{styles[cid]['short_name']}" for cid in styles}
    )
    fig_box = px.box(
        box_df,
        x="群名",
        y="capped_val",
        color="群名",
        color_discrete_map={
            f"群 {cid}：{styles[cid]['short_name']}": styles[cid]["color"] for cid in styles
        },
        labels={"capped_val": f"{FEATURE_LABELS_ZH.get(chosen_feat, chosen_feat)}（P99截断展示）"},
        title=f"各群在「{FEATURE_LABELS_ZH.get(chosen_feat, chosen_feat)}」上的分布对比",
    )
    fig_box.update_layout(**PLOTLY_BASE_LAYOUT, showlegend=False, height=360)
    _show_chart(fig_box)

    st.subheader("4. 差异化运营策略与画像明细表")
    for _, row in profiles.iterrows():
        cid = int(row["cluster"])
        meta = styles[cid]
        st.info(f"**群 {cid} · {row['segment_name']}（{int(row['users']):,}人，{row['share']*100:.1f}%）**：{meta['strategy']}")

    export_cols = [
        "cluster",
        "segment_name",
        "users",
        "share",
        "buyer_share",
        "mean_active_days",
        "mean_total_events",
        "mean_buy_cnt",
        "mean_recency_buy",
        "mean_pv_share",
        "mean_fav_share",
        "mean_cart_share",
        "mean_buy_share",
        "mean_d12_event_ratio",
    ]
    table_view = profiles[export_cols].rename(
        columns={
            "cluster": "群号",
            "segment_name": "群体名称",
            "users": "用户数",
            "share": "占比",
            "buyer_share": "购买用户占比",
            "mean_active_days": "平均活跃天数",
            "mean_total_events": "平均总行为数",
            "mean_buy_cnt": "平均购买次数",
            "mean_recency_buy": "平均最近购买间隔",
            "mean_pv_share": "平均浏览占比",
            "mean_fav_share": "平均收藏占比",
            "mean_cart_share": "平均加购占比",
            "mean_buy_share": "平均购买占比",
            "mean_d12_event_ratio": "双十二行为占比",
        }
    )
    _show_df(table_view)
    csv_bytes = table_view.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "下载当前分群画像汇总表 (CSV)",
        data=csv_bytes,
        file_name=f"segment_profiles_{'k3' if is_k3 else 'k2'}.csv",
        mime="text/csv",
    )


def render_user_lookup_page(
    workspace: dict[str, Any],
    artifact: dict[str, Any],
) -> None:
    """Page 4: Single real-user lookup and live interactive segment simulator."""
    st.header("单用户画像查询与实时分群预测")
    users = workspace["users"]
    pca = workspace["pca"]
    pca_var = workspace["pca_var_ratio"]

    tab_lookup, tab_sim = st.tabs(["真实用户档案查询", "模拟新用户实时分群预测"])

    with tab_lookup:
        if "uid_input" not in st.session_state:
            st.session_state["uid_input"] = str(users["user_id"].iloc[0])

        def _pick_random_uid(seg_id: int) -> None:
            st.session_state["uid_input"] = str(
                users[users["segment_id"] == seg_id]["user_id"].sample(1).iloc[0]
            )

        c_input, c_btn0, c_btn1, c_btn2 = st.columns([3, 1.2, 1.2, 1.2])
        with c_btn0:
            st.button("随机抽群0用户", on_click=_pick_random_uid, args=(0,))
        with c_btn1:
            st.button("随机抽群1用户", on_click=_pick_random_uid, args=(1,))
        with c_btn2:
            st.button("随机抽群2用户", on_click=_pick_random_uid, args=(2,))
        with c_input:
            uid_query = st.text_input(
                "输入用户 ID（或点击右侧按钮随机抽样演示）",
                key="uid_input",
                placeholder="请输入用户 ID，例如 100001878",
            ).strip()

        matched = users[users["user_id"] == uid_query]
        if matched.empty:
            st.warning(f"未找到用户 ID `{uid_query}`，请核对后重试或使用上方随机抽样按钮。")
        else:
            u = matched.iloc[0]
            cid = int(u["segment_id"])
            meta = SEGMENT_STYLES_K3[cid]

            st.markdown(
                f"""
                <div class="persona-card" style="border-left: 6px solid {meta['color']}; margin-bottom:14px;">
                    <span class="persona-badge" style="background:{meta['color']}24; color:{meta['color']};">
                        推荐主方案归属：群 {cid} · {u['segment_name']}
                    </span>
                    <p class="persona-meta">
                        <b>用户 ID</b>：{u['user_id']} &nbsp;|&nbsp;
                        <b>活跃天数</b>：{int(u['active_days'])} / 31 天 &nbsp;|&nbsp;
                        <b>总行为数</b>：{int(u['total_events']):,} 次 &nbsp;|&nbsp;
                        <b>购买次数</b>：{int(u['buy_cnt'])} 次
                    </p>
                    <p class="persona-desc">
                        <b>建议触达策略</b>：{meta['strategy']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_l, col_r = st.columns(2)
            with col_l:
                # Percentile comparison vs entire 10,000 user base
                cmp_metrics = [
                    ("active_days", "活跃天数"),
                    ("total_events", "总行为次数"),
                    ("buy_cnt", "购买次数"),
                    ("buy_share", "购买行为占比"),
                    ("cart_share", "加购行为占比"),
                    ("unique_categories", "交互类目数"),
                    ("d12_event_ratio", "双十二行为占比"),
                    ("night_ratio", "夜间行为占比"),
                ]
                pct_rows = []
                for feat, lbl in cmp_metrics:
                    pct = float((users[feat] <= u[feat]).mean() * 100)
                    pct_rows.append(
                        {
                            "指标": lbl,
                            "当前用户": round(float(u[feat]), 4),
                            "全站中位数": round(float(users[feat].median()), 4),
                            "全站分位 (%)": round(pct, 1),
                        }
                    )
                pct_df = pd.DataFrame(pct_rows)
                fig_pct = px.bar(
                    pct_df,
                    y="指标",
                    x="全站分位 (%)",
                    orientation="h",
                    color_discrete_sequence=[meta["color"]],
                    text="全站分位 (%)",
                    title="该用户核心指标在全站 10,000 人中的百分位排名",
                )
                fig_pct.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_pct.update_xaxes(range=[0, 112])
                fig_pct.update_layout(**PLOTLY_BASE_LAYOUT, height=370)
                _show_chart(fig_pct)

            with col_r:
                # Highlight this user on PCA background
                bg = users.sample(n=2500, random_state=42).copy()
                bg["群名"] = bg["segment_id"].map(
                    {k: f"群 {k}：{SEGMENT_STYLES_K3[k]['short_name']}" for k in SEGMENT_STYLES_K3}
                )
                fig_loc = px.scatter(
                    bg,
                    x="pca_1",
                    y="pca_2",
                    color="群名",
                    color_discrete_map={
                        f"群 {k}：{SEGMENT_STYLES_K3[k]['short_name']}": SEGMENT_STYLES_K3[k]["color"]
                        for k in SEGMENT_STYLES_K3
                    },
                    opacity=0.25,
                    labels={
                        "pca_1": f"PC1 ({pca_var[0]*100:.1f}%)",
                        "pca_2": f"PC2 ({pca_var[1]*100:.1f}%)",
                    },
                    title="当前用户在 PCA 降维空间中的位置（红星标出）",
                )
                fig_loc.update_traces(marker={"size": 4})
                fig_loc.add_trace(
                    go.Scatter(
                        x=[float(u["pca_1"])],
                        y=[float(u["pca_2"])],
                        mode="markers+text",
                        name="当前查询用户",
                        text=[f"用户 {u['user_id']}"],
                        textposition="top center",
                        marker={
                            "color": "#DC2626",
                            "size": 16,
                            "symbol": "star",
                            "line": {"color": "#FFFFFF", "width": 1.5},
                        },
                    )
                )
                fig_loc.update_layout(**PLOTLY_BASE_LAYOUT, height=370)
                _show_chart(fig_loc)

            _show_df(pct_df)

    with tab_sim:
        st.caption(
            "调整下方模拟用户的 31 天行为参数，实时调用 `models/recommended_user_segmenter.joblib` 预测所属人群。"
        )
        s1, s2, s3 = st.columns(3)
        with s1:
            sim_active_days = st.slider("月活跃天数", 1, 31, 15)
            sim_pv = st.slider("浏览次数 (pv_cnt)", 1, 5000, 350, step=10)
            sim_fav = st.slider("收藏次数 (fav_cnt)", 0, 200, 8)
            sim_cart = st.slider("加购次数 (cart_cnt)", 0, 200, 15)
            sim_buy = st.slider("购买次数 (buy_cnt)", 0, 100, 8)
        with s2:
            max_buy_days = min(sim_active_days, max(sim_buy, 0))
            sim_buy_days = st.slider(
                "产生购买天数 (buy_days)",
                0,
                max(1, max_buy_days),
                min(4, max_buy_days),
            )
            if sim_buy == 0:
                sim_buy_days = 0
            sim_rec_active = st.slider("最近活跃距今天数", 0, 30, 2)
            sim_rec_buy = (
                32 if sim_buy == 0 else st.slider("最近购买距今天数", 0, 30, 5)
            )
            sim_items = st.slider("交互去重商品数", 1, 2000, 140, step=10)
            sim_cats = st.slider("交互去重类目数", 1, 400, 40, step=5)
        with s3:
            max_buy_cats = min(sim_cats, sim_buy)
            if max_buy_cats <= 1:
                sim_buy_cats = max_buy_cats
            else:
                sim_buy_cats = st.slider(
                    "购买去重类目数", 1, max_buy_cats, min(4, max_buy_cats)
                )
            sim_top1_cat = st.slider("主类目集中度", 0.03, 1.0, 0.18, step=0.01)
            sim_night = st.slider("夜间(22–02时)行为占比", 0.0, 1.0, 0.22, step=0.01)
            sim_weekend = st.slider("周末行为占比", 0.0, 1.0, 0.26, step=0.01)
            sim_d12_ev = st.slider("双十二行为占比", 0.0, 1.0, 0.12, step=0.01)
            sim_d12_buy = 0.0 if sim_buy == 0 else st.slider("双十二购买占比", 0.0, 1.0, 0.15, step=0.01)
            sim_geo = st.slider("开启定位占比", 0.0, 1.0, 0.30, step=0.01)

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

        st.markdown(
            f"""
            <div class="persona-card" style="border-left: 6px solid {p_meta['color']}; margin-top:10px;">
                <span class="persona-badge" style="background:{p_meta['color']}24; color:{p_meta['color']};">
                    实时模型预测结果：群 {p_cid} · {pred['segment_name']}
                </span>
                <p class="persona-meta">
                    模拟总行为 <b>{total_ev:,}</b> 次 · 购买占比 <b>{sim_buy/max(total_ev,1)*100:.2f}%</b> ·
                    加购占比 <b>{sim_cart/max(total_ev,1)*100:.2f}%</b>
                </p>
                <p class="persona-desc">
                    <b>对应运营策略</b>：{p_meta['strategy']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        dist_rows = pd.DataFrame(
            [
                {
                    "群体": f"群 {cid}：{SEGMENT_STYLES_K3[cid]['name']}",
                    "标准化特征空间欧氏距离（越小越接近）": round(pred["distances"][cid], 3),
                    "相对贴近度": round(pred["proximity_scores"][cid] * 100, 1),
                }
                for cid in sorted(SEGMENT_STYLES_K3)
            ]
        )
        _show_df(dist_rows)


def main() -> None:
    """Configure page chrome, load cached data/model, and route sidebar navigation."""
    st.set_page_config(
        page_title="淘宝移动端用户行为分群与画像分析看板",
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
        st.error(f"初始化失败：{exc}\n\n请确认已先运行 `src/etl/` 和 `src/models/` 产出数据与模型文件。")
        st.stop()

    with st.sidebar:
        st.title("淘宝用户画像系统")
        st.caption("数据挖掘课程设计 · 交互分析看板")
        page = st.radio(
            "功能导航",
            [
                "1. 平台宏观行为洞察",
                "2. 聚类对比与稳定性验证",
                "3. 用户分群画像与策略",
                "4. 单用户查询与实时预测",
            ],
        )
        st.divider()
        st.markdown(
            """
            **模型口径速览**
            - 数据源：天池阿里移动推荐 (#46)
            - 观察窗：`2014-11-18 ~ 12-18`
            - 样本规模：10,000 名用户 / 1,226 万条行为
            - 主推荐模型：行为构成型 K-Means (`K=3`)
            - 对照模型：行为构成型 K-Means (`K=2`)
            """
        )

    if page.startswith("1."):
        render_macro_page(macro, workspace["users"])
    elif page.startswith("2."):
        render_modeling_page(tables)
    elif page.startswith("3."):
        render_persona_page(workspace, tables)
    else:
        render_user_lookup_page(workspace, artifact)


if __name__ == "__main__":
    main()
