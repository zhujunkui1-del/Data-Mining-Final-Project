"""Data loading, PCA projection, and online inference utilities for the Streamlit dashboard."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.exceptions import InconsistentVersionWarning

from src.config import (
    CLEANING_REPORT_JSON,
    DAILY_STATS_CSV,
    FUNNEL_STATS_CSV,
    HOURLY_STATS_CSV,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    USER_FEATURES_CSV,
)

# Exact 16 behavior-mix features used by models/recommended_user_segmenter.joblib
BEHAVIOR_MIX_FEATURES: list[str] = [
    "fav_share",
    "cart_share",
    "buy_share",
    "active_day_share",
    "buy_days_per_active_day",
    "recency_active_share",
    "recency_buy_share",
    "unique_items_log1p",
    "unique_categories_log1p",
    "buy_categories_log1p",
    "top1_cat_ratio",
    "night_ratio",
    "weekend_ratio",
    "d12_event_ratio",
    "d12_buy_ratio",
    "geohash_ratio",
]

SEGMENT_STYLES_K3: dict[int, dict[str, str]] = {
    0: {
        "name": "高活跃高购买频次",
        "short_name": "高活跃高购买",
        "color": "#2563EB",
        "tag": "高频活跃 · 广泛探索 · 稳定购买",
        "summary": (
            "平台规模最大的主力人群，月均活跃 25.4 天、购买 17.3 次，"
            "交互类目最广且近期复购间隔最短，购买用户占比达 99.88%。"
        ),
        "strategy": (
            "以会员留存与跨类目拓展为核心，通过新品优先触达和搭配推荐提升黏性，"
            "减少无差别低价券消耗。"
        ),
    },
    1: {
        "name": "活跃量较低但购买占比较高",
        "short_name": "低活跃高购占比",
        "color": "#059669",
        "tag": "轻量浏览 · 高购买占比 · 双十二集中",
        "summary": (
            "月均活跃 13.1 天、总行为 299 次，但全部产生过购买，购买行为占比 3.21% 居三群之首，"
            "双十二期间行为占比 14.80% 显著偏高。"
        ),
        "strategy": (
            "缩短搜索加购到下单路径，优化精准检索排序与常购复购提醒，"
            "在大促前置期定向推送清仓与满减清单。"
        ),
    },
    2: {
        "name": "浏览为主且购买参与较低",
        "short_name": "浏览为主低购",
        "color": "#64748B",
        "tag": "高浏览占比 · 低购买参与 · 间隔偏长",
        "summary": (
            "月均行为 386 次但浏览占比高达 96.34%，仅 44.90% 有购买记录，"
            "月均购买 0.92 次，最近一次购买间隔平均达 26.1 天。"
        ),
        "strategy": (
            "优先激活已有加购或收藏记录的高潜子集，通过降价提醒与首单券促转化，"
            "对纯浏览低活跃用户控制投放成本。"
        ),
    },
}

SEGMENT_STYLES_K2: dict[int, dict[str, str]] = {
    0: {
        "name": "高活跃购买群",
        "short_name": "高活跃购买群",
        "color": "#2563EB",
        "tag": "高频活跃 · 广泛探索 · 持续购买",
        "summary": "K=2 稳健对照方案中的高活跃主力群体，活跃天数与购买频次显著领先。",
        "strategy": "以会员留存、复购承接与跨类目推荐为主。",
    },
    1: {
        "name": "较低活跃与弱购买群",
        "short_name": "低活跃弱购买群",
        "color": "#EA580C",
        "tag": "中低活跃 · 购买参与偏弱",
        "summary": "K=2 稳健对照方案中的中低活跃群体，涵盖轻度购买与浏览为主两类用户。",
        "strategy": "区分已加购未买与纯浏览用户，实施分级触达与促活。",
    },
}

FEATURE_LABELS_ZH: dict[str, str] = {
    "total_events": "总行为次数",
    "active_days": "活跃天数",
    "avg_daily_events": "日均行为数",
    "recency_active": "最近活跃间隔",
    "pv_cnt": "浏览次数",
    "fav_cnt": "收藏次数",
    "cart_cnt": "加购次数",
    "buy_cnt": "购买次数",
    "buy_days": "购买天数",
    "has_buy": "是否购买",
    "recency_buy": "最近购买间隔",
    "pv_to_buy_rate": "浏览购买次数比",
    "cart_fav_ratio": "加购收藏占比",
    "intent_to_buy_rate": "意向购买次数比",
    "unique_items": "交互商品数",
    "unique_categories": "交互类目数",
    "buy_categories": "购买类目数",
    "top1_cat_ratio": "主类目集中度",
    "night_ratio": "夜间行为占比",
    "weekend_ratio": "周末行为占比",
    "d12_event_ratio": "双十二行为占比",
    "d12_buy_ratio": "双十二购买占比",
    "geohash_ratio": "开启定位占比",
    "pv_share": "浏览占比",
    "fav_share": "收藏占比",
    "cart_share": "加购占比",
    "buy_share": "购买占比",
}

SIMULATOR_PRESETS: dict[str, dict[str, int | float]] = {
    "高频核心买家": {
        "sim_active_days": 27,
        "sim_pv": 1800,
        "sim_fav": 35,
        "sim_cart": 55,
        "sim_buy": 20,
        "sim_buy_days": 8,
        "sim_rec_active": 0,
        "sim_rec_buy": 3,
        "sim_items": 700,
        "sim_cats": 130,
        "sim_buy_cats": 12,
        "sim_top1_cat": 0.12,
        "sim_night": 0.23,
        "sim_weekend": 0.26,
        "sim_d12_ev": 0.10,
        "sim_d12_buy": 0.12,
        "sim_geo": 0.35,
    },
    "轻量高购占比客": {
        "sim_active_days": 12,
        "sim_pv": 240,
        "sim_fav": 3,
        "sim_cart": 12,
        "sim_buy": 10,
        "sim_buy_days": 4,
        "sim_rec_active": 2,
        "sim_rec_buy": 4,
        "sim_items": 90,
        "sim_cats": 28,
        "sim_buy_cats": 6,
        "sim_top1_cat": 0.24,
        "sim_night": 0.19,
        "sim_weekend": 0.23,
        "sim_d12_ev": 0.18,
        "sim_d12_buy": 0.25,
        "sim_geo": 0.32,
    },
    "浏览为主观望客": {
        "sim_active_days": 11,
        "sim_pv": 420,
        "sim_fav": 8,
        "sim_cart": 6,
        "sim_buy": 0,
        "sim_buy_days": 0,
        "sim_rec_active": 4,
        "sim_rec_buy": 32,
        "sim_items": 170,
        "sim_cats": 42,
        "sim_buy_cats": 0,
        "sim_top1_cat": 0.20,
        "sim_night": 0.24,
        "sim_weekend": 0.27,
        "sim_d12_ev": 0.06,
        "sim_d12_buy": 0.0,
        "sim_geo": 0.28,
    },
}


def build_behavior_mix_features(user_features: pd.DataFrame) -> pd.DataFrame:
    """Build the exact 16 behavior-mix features expected by recommended_user_segmenter."""
    total_events = user_features["total_events"].clip(lower=1)
    active_days = user_features["active_days"].clip(lower=1)
    features = pd.DataFrame(
        {
            "fav_share": user_features["fav_cnt"] / total_events,
            "cart_share": user_features["cart_cnt"] / total_events,
            "buy_share": user_features["buy_cnt"] / total_events,
            "active_day_share": user_features["active_days"] / 31.0,
            "buy_days_per_active_day": user_features["buy_days"] / active_days,
            "recency_active_share": user_features["recency_active"] / 30.0,
            "recency_buy_share": user_features["recency_buy"] / 32.0,
            "unique_items_log1p": np.log1p(user_features["unique_items"].clip(lower=0)),
            "unique_categories_log1p": np.log1p(
                user_features["unique_categories"].clip(lower=0)
            ),
            "buy_categories_log1p": np.log1p(user_features["buy_categories"].clip(lower=0)),
            "top1_cat_ratio": user_features["top1_cat_ratio"],
            "night_ratio": user_features["night_ratio"],
            "weekend_ratio": user_features["weekend_ratio"],
            "d12_event_ratio": user_features["d12_event_ratio"],
            "d12_buy_ratio": user_features["d12_buy_ratio"],
            "geohash_ratio": user_features["geohash_ratio"],
        },
        index=user_features.index,
    )
    return features[BEHAVIOR_MIX_FEATURES].apply(pd.to_numeric, errors="coerce")


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"缺少必要数据或模型文件: {path}")
    return path


@st.cache_data(show_spinner=False)
def load_macro_data() -> dict[str, Any]:
    """Load cleaning audit report and macro daily/hourly/funnel tables."""
    cleaning_report = json.loads(
        _require_file(CLEANING_REPORT_JSON).read_text(encoding="utf-8")
    )
    daily = pd.read_csv(_require_file(DAILY_STATS_CSV), encoding="utf-8")
    hourly = pd.read_csv(_require_file(HOURLY_STATS_CSV), encoding="utf-8")
    funnel = pd.read_csv(_require_file(FUNNEL_STATS_CSV), encoding="utf-8")
    return {
        "cleaning_report": cleaning_report,
        "daily": daily,
        "hourly": hourly,
        "funnel": funnel,
    }


@st.cache_data(show_spinner=False)
def load_modeling_tables() -> dict[str, pd.DataFrame]:
    """Load all benchmark, sensitivity, stability, and recommended segment tables."""
    return {
        "cluster_metrics": pd.read_csv(
            _require_file(TABLES_DIR / "cluster_metrics.csv"), encoding="utf-8"
        ),
        "sensitivity_metrics": pd.read_csv(
            _require_file(TABLES_DIR / "feature_sensitivity_metrics.csv"), encoding="utf-8"
        ),
        "sensitivity_agreement": pd.read_csv(
            _require_file(TABLES_DIR / "feature_sensitivity_agreement.csv"), encoding="utf-8"
        ),
        "sensitivity_profiles": pd.read_csv(
            _require_file(TABLES_DIR / "feature_sensitivity_profiles.csv"), encoding="utf-8"
        ),
        "sensitivity_assignments": pd.read_csv(
            _require_file(TABLES_DIR / "feature_sensitivity_assignments.csv"),
            dtype={"user_id": "string"},
            encoding="utf-8",
        ),
        "seed_summary": pd.read_csv(
            _require_file(TABLES_DIR / "cluster_seed_stability_summary.csv"), encoding="utf-8"
        ),
        "seed_runs": pd.read_csv(
            _require_file(TABLES_DIR / "cluster_seed_stability_runs.csv"), encoding="utf-8"
        ),
        "rec_profiles": pd.read_csv(
            _require_file(TABLES_DIR / "recommended_segment_profiles.csv"), encoding="utf-8"
        ),
        "rec_assignments": pd.read_csv(
            _require_file(TABLES_DIR / "recommended_segment_assignments.csv"),
            dtype={"user_id": "string"},
            encoding="utf-8",
        ),
    }


@st.cache_resource(show_spinner=False)
def load_segmenter_artifact() -> dict[str, Any]:
    """Load persisted recommended K=3 behavior-mix KMeans model bundle."""
    model_path = _require_file(MODELS_DIR / "recommended_user_segmenter.joblib")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
        return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_user_workspace() -> dict[str, Any]:
    """Merge user features with K=3 and K=2 labels and compute 2D PCA coordinates."""
    users = pd.read_csv(
        _require_file(USER_FEATURES_CSV),
        dtype={"user_id": "string"},
        encoding="utf-8-sig",
    )
    tables = load_modeling_tables()
    rec_ass = tables["rec_assignments"]
    sens_ass = tables["sensitivity_assignments"][["user_id", "behavior_mix_kmeans_k2"]]

    merged = users.merge(rec_ass, on="user_id", how="inner").merge(
        sens_ass, on="user_id", how="inner"
    )
    merged = merged.rename(columns={"behavior_mix_kmeans_k2": "segment_k2_id"})

    # Add per-user behavior shares for intuitive profiling & radar comparison
    denom = merged["total_events"].clip(lower=1)
    merged["pv_share"] = merged["pv_cnt"] / denom
    merged["fav_share"] = merged["fav_cnt"] / denom
    merged["cart_share"] = merged["cart_cnt"] / denom
    merged["buy_share"] = merged["buy_cnt"] / denom

    # Fit 2D PCA on the standardized 16 behavior-mix features used by the model
    artifact = load_segmenter_artifact()
    feat_frame = build_behavior_mix_features(merged)
    imputation = pd.Series(artifact["imputation_values"])
    feat_frame = feat_frame.fillna(imputation)
    x_scaled = artifact["scaler"].transform(feat_frame)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(x_scaled)
    merged["pca_1"] = coords[:, 0]
    merged["pca_2"] = coords[:, 1]

    return {
        "users": merged,
        "pca": pca,
        "pca_var_ratio": [float(v) for v in pca.explained_variance_ratio_],
    }


def predict_single_user(
    raw_input: dict[str, float],
    artifact: dict[str, Any],
    pca: PCA,
) -> dict[str, Any]:
    """Predict K=3 segment, centroid distances, and 2D PCA coordinates for one user."""
    df_one = pd.DataFrame([raw_input])
    feat_frame = build_behavior_mix_features(df_one)
    imputation = pd.Series(artifact["imputation_values"])
    feat_frame = feat_frame.fillna(imputation)

    x_scaled = artifact["scaler"].transform(feat_frame)
    model = artifact["model"]
    label_mapping = artifact["label_mapping"]
    segment_names = artifact["segment_names"]

    raw_label = int(model.predict(x_scaled)[0])
    segment_id = int(label_mapping[raw_label])
    segment_name = str(segment_names[segment_id])

    # Compute Euclidean distances to all K=3 centroids mapped to business segment IDs
    raw_dists = np.linalg.norm(model.cluster_centers_ - x_scaled[0], axis=1)
    mapped_dists = {
        int(label_mapping[raw_idx]): float(dist) for raw_idx, dist in enumerate(raw_dists)
    }
    inv_weights = {cid: 1.0 / (d + 1e-6) for cid, d in mapped_dists.items()}
    total_w = sum(inv_weights.values())
    proximity_scores = {cid: w / total_w for cid, w in inv_weights.items()}

    pca_xy = pca.transform(x_scaled)[0]
    return {
        "segment_id": segment_id,
        "segment_name": segment_name,
        "distances": mapped_dists,
        "proximity_scores": proximity_scores,
        "pca_1": float(pca_xy[0]),
        "pca_2": float(pca_xy[1]),
    }
