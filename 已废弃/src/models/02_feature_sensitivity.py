"""Compare volume-based and behavior-mix feature sets for user clustering.

This sensitivity analysis checks whether the first baseline mostly separates
users by activity volume or also finds clusters with distinct behavior mixes.
It reports candidate metrics and profiles without selecting a final model.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CANDIDATE_K_RANGE,
    CJK_FONT_FALLBACK,
    FIGURE_DPI,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    USER_FEATURES_CSV,
)


VOLUME_FEATURES = [
    "pv_cnt",
    "fav_cnt",
    "cart_cnt",
    "buy_cnt",
    "active_days",
    "buy_days",
    "unique_items",
    "unique_categories",
    "buy_categories",
    "recency_active",
    "recency_buy",
    "pv_to_buy_rate",
    "cart_fav_ratio",
    "intent_to_buy_rate",
    "top1_cat_ratio",
    "night_ratio",
    "weekend_ratio",
    "d12_event_ratio",
    "d12_buy_ratio",
    "geohash_ratio",
]
VOLUME_LOG_FEATURES = [
    "pv_cnt",
    "fav_cnt",
    "cart_cnt",
    "buy_cnt",
    "active_days",
    "buy_days",
    "unique_items",
    "unique_categories",
    "buy_categories",
    "intent_to_buy_rate",
]
MIX_FEATURES = [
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
SILHOUETTE_SAMPLE_SIZE = 1_000
PROFILE_COLUMNS = [
    "total_events",
    "active_days",
    "pv_cnt",
    "fav_cnt",
    "cart_cnt",
    "buy_cnt",
    "buy_days",
    "recency_active",
    "recency_buy",
    "unique_items",
    "unique_categories",
    "buy_categories",
    "cart_fav_ratio",
    "night_ratio",
    "weekend_ratio",
    "d12_event_ratio",
    "geohash_ratio",
]


def _prepare_matrix(
    frame: pd.DataFrame,
    feature_set: str,
) -> tuple[np.ndarray, StandardScaler, list[str], list[str]]:
    """Build and standardize one of the two candidate feature sets."""
    if feature_set == "volume_profile":
        features = frame[VOLUME_FEATURES].apply(pd.to_numeric, errors="coerce")
        log_features = VOLUME_LOG_FEATURES
    elif feature_set == "behavior_mix":
        denominator = frame["total_events"].clip(lower=1)
        active_days_denominator = frame["active_days"].clip(lower=1)
        features = pd.DataFrame(
            {
                "fav_share": frame["fav_cnt"] / denominator,
                "cart_share": frame["cart_cnt"] / denominator,
                "buy_share": frame["buy_cnt"] / denominator,
                "active_day_share": frame["active_days"] / 31,
                "buy_days_per_active_day": frame["buy_days"] / active_days_denominator,
                "recency_active_share": frame["recency_active"] / 30,
                "recency_buy_share": frame["recency_buy"] / 32,
                "unique_items_log1p": np.log1p(frame["unique_items"]),
                "unique_categories_log1p": np.log1p(frame["unique_categories"]),
                "buy_categories_log1p": np.log1p(frame["buy_categories"]),
                "top1_cat_ratio": frame["top1_cat_ratio"],
                "night_ratio": frame["night_ratio"],
                "weekend_ratio": frame["weekend_ratio"],
                "d12_event_ratio": frame["d12_event_ratio"],
                "d12_buy_ratio": frame["d12_buy_ratio"],
                "geohash_ratio": frame["geohash_ratio"],
            }
        )
        features = features[MIX_FEATURES].apply(pd.to_numeric, errors="coerce")
        log_features = []
    else:
        raise ValueError(f"Unknown feature_set: {feature_set}")

    medians = features.median()
    features = features.fillna(medians)
    if features.isna().any().any():
        raise ValueError(f"Feature set {feature_set} still contains missing values")
    for column in log_features:
        if (features[column] < 0).any():
            raise ValueError(f"Feature {column} contains negative values")
        features[column] = np.log1p(features[column])

    scaler = StandardScaler()
    return scaler.fit_transform(features), scaler, list(features.columns), log_features


def _remap_labels(labels: np.ndarray, raw: pd.DataFrame) -> tuple[np.ndarray, dict[int, int]]:
    """Keep cluster IDs stable by sorting clusters on mean purchases."""
    summaries = []
    for cluster in np.unique(labels):
        subset = raw.loc[labels == cluster]
        summaries.append(
            (
                int(cluster),
                float(subset["buy_cnt"].mean()),
                float(subset["total_events"].mean()),
            )
        )
    ordered = sorted(summaries, key=lambda row: (-row[1], -row[2], row[0]))
    mapping = {old: new for new, (old, _, _) in enumerate(ordered)}
    return np.asarray([mapping[int(value)] for value in labels], dtype=np.int16), mapping


def _metrics(matrix: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Return a small set of internal metrics for one fitted candidate."""
    found = int(np.unique(labels).size)
    if 2 <= found < len(labels):
        try:
            silhouette = float(
                silhouette_score(
                    matrix,
                    labels,
                    sample_size=min(SILHOUETTE_SAMPLE_SIZE, len(labels)),
                    random_state=RANDOM_STATE,
                )
            )
        except ValueError:
            silhouette = float("nan")
        ch = float(calinski_harabasz_score(matrix, labels))
        db = float(davies_bouldin_score(matrix, labels))
    else:
        silhouette = float("nan")
        ch = float("nan")
        db = float("nan")
    sizes = pd.Series(labels).value_counts()
    return {
        "n_clusters_found": found,
        "silhouette_sample": silhouette,
        "calinski_harabasz": ch,
        "davies_bouldin": db,
        "smallest_cluster_users": int(sizes.min()),
        "smallest_cluster_share": float(sizes.min() / len(labels)),
    }


def _profiles(
    raw: pd.DataFrame,
    labels: np.ndarray,
    feature_set: str,
    algorithm: str,
    k: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cluster in sorted(np.unique(labels)):
        subset = raw.loc[labels == cluster]
        row: dict[str, Any] = {
            "feature_set": feature_set,
            "algorithm": algorithm,
            "k": k,
            "cluster": int(cluster),
            "users": int(len(subset)),
            "share": float(len(subset) / len(raw)),
            "buyer_share": float((subset["buy_cnt"] > 0).mean()),
        }
        for column in PROFILE_COLUMNS:
            row[f"mean_{column}"] = float(subset[column].mean())
        event_denominator = subset["total_events"].clip(lower=1)
        for behavior, count_column in (
            ("pv", "pv_cnt"),
            ("fav", "fav_cnt"),
            ("cart", "cart_cnt"),
            ("buy", "buy_cnt"),
        ):
            row[f"mean_{behavior}_share"] = float(
                (subset[count_column] / event_denominator).mean()
            )
        rows.append(row)
    return rows


def _assignment_agreement(assignments: pd.DataFrame) -> pd.DataFrame:
    """Compare candidate labelings with permutation-invariant ARI."""
    comparisons: list[dict[str, Any]] = []
    for k in sorted(set(CANDIDATE_K_RANGE)):
        pairs = [
            (
                "same_algorithm_different_feature_set",
                f"volume_profile_kmeans_k{k}",
                f"behavior_mix_kmeans_k{k}",
            ),
            (
                "same_algorithm_different_feature_set",
                f"volume_profile_gmm_k{k}",
                f"behavior_mix_gmm_k{k}",
            ),
            (
                "same_feature_set_different_algorithm",
                f"volume_profile_kmeans_k{k}",
                f"volume_profile_gmm_k{k}",
            ),
            (
                "same_feature_set_different_algorithm",
                f"behavior_mix_kmeans_k{k}",
                f"behavior_mix_gmm_k{k}",
            ),
        ]
        for comparison_type, candidate_a, candidate_b in pairs:
            comparisons.append(
                {
                    "k": k,
                    "comparison_type": comparison_type,
                    "candidate_a": candidate_a,
                    "candidate_b": candidate_b,
                    "adjusted_rand_index": float(
                        adjusted_rand_score(
                            assignments[candidate_a], assignments[candidate_b]
                        )
                    ),
                    "users": len(assignments),
                }
            )
    return pd.DataFrame(comparisons)


def _plot(metrics: pd.DataFrame) -> Path:
    """Plot sampled silhouette for each feature-set and algorithm pair."""
    plt.rcParams["font.sans-serif"] = CJK_FONT_FALLBACK
    plt.rcParams["axes.unicode_minus"] = False
    fig, axis = plt.subplots(figsize=(10, 6))
    styles = {
        ("volume_profile", "kmeans"): ("#2563EB", "o", "体量型 / K-means"),
        ("volume_profile", "gaussian_mixture"): (
            "#7C3AED",
            "o",
            "体量型 / GMM",
        ),
        ("behavior_mix", "kmeans"): ("#059669", "s", "行为构成型 / K-means"),
        ("behavior_mix", "gaussian_mixture"): (
            "#EA580C",
            "s",
            "行为构成型 / GMM",
        ),
    }
    for (feature_set, algorithm), (color, marker, label) in styles.items():
        subset = metrics.loc[
            metrics["feature_set"].eq(feature_set)
            & metrics["algorithm"].eq(algorithm)
        ].sort_values("k")
        axis.plot(
            subset["k"],
            subset["silhouette_sample"],
            color=color,
            marker=marker,
            linewidth=2,
            label=label,
        )
    axis.set_title("特征集敏感性：抽样轮廓系数", fontsize=14, fontweight="bold")
    axis.set_xlabel("候选聚类数 K")
    axis.set_ylabel("轮廓系数（抽样 1,000 用户）")
    axis.set_xticks(sorted(metrics["k"].unique()))
    axis.grid(axis="y", alpha=0.3)
    axis.legend(frameon=False)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output = FIGURES_DIR / "cluster_feature_set_sensitivity.png"
    fig.savefig(output, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output


def _plot_behavior_mix_k3_profile(profiles: pd.DataFrame) -> Path:
    """Plot behavior composition for the K-means behavior-mix K=3 candidate."""
    subset = profiles.loc[
        profiles["feature_set"].eq("behavior_mix")
        & profiles["algorithm"].eq("kmeans")
        & profiles["k"].eq(3)
    ].sort_values("cluster")
    if subset.empty:
        raise ValueError("No behavior_mix K-means K=3 profile was produced")

    plt.rcParams["font.sans-serif"] = CJK_FONT_FALLBACK
    plt.rcParams["axes.unicode_minus"] = False
    behaviors = [
        ("mean_pv_share", "浏览", "#2563EB"),
        ("mean_fav_share", "收藏", "#7C3AED"),
        ("mean_cart_share", "加购", "#EA580C"),
        ("mean_buy_share", "购买", "#059669"),
    ]
    x = np.arange(len(subset))
    bottom = np.zeros(len(subset))
    fig, axis = plt.subplots(figsize=(8.5, 5.5))
    for column, label, color in behaviors:
        values = subset[column].to_numpy(dtype=float)
        axis.bar(x, values, bottom=bottom, label=label, color=color, width=0.58)
        bottom += values

    for position, (_, row) in enumerate(subset.iterrows()):
        axis.text(
            position,
            1.025,
            f"n={int(row['users']):,}\n购买用户={row['buyer_share']:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    axis.set_xticks(x, [f"簇 {int(value)}" for value in subset["cluster"]])
    axis.set_ylim(0, 1.2)
    axis.set_ylabel("簇内用户平均行为占比")
    axis.set_title("行为构成型特征：K-means K=3 候选画像", fontsize=13, fontweight="bold")
    axis.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    fig.text(
        0.5,
        0.01,
        "簇编号按平均购买次数降序；该方案为候选，需结合模型指标和业务解释复核。",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    output = FIGURES_DIR / "behavior_mix_kmeans_k3_profile.png"
    fig.savefig(output, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output


def run_sensitivity(feature_csv: Path = USER_FEATURES_CSV) -> dict[str, Any]:
    """Compare volume-based and behavior-mix features across both algorithms."""
    feature_csv = Path(feature_csv)
    if not feature_csv.is_file():
        raise FileNotFoundError(f"User feature table was not found: {feature_csv}")
    raw = pd.read_csv(feature_csv, dtype={"user_id": "string"}, encoding="utf-8-sig")
    if raw["user_id"].duplicated().any():
        raise ValueError("user_id must be unique in user_features.csv")

    metrics_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    assignments = pd.DataFrame({"user_id": raw["user_id"]})
    model_bundle: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "candidate_k_values": sorted(set(CANDIDATE_K_RANGE)),
        "feature_sets": {},
        "models": {},
    }

    for feature_set in ["volume_profile", "behavior_mix"]:
        matrix, scaler, columns, log_features = _prepare_matrix(raw, feature_set)
        model_bundle["feature_sets"][feature_set] = {
            "columns": columns,
            "log1p_features": log_features,
            "scaler": scaler,
        }

        for k in sorted(set(CANDIDATE_K_RANGE)):
            kmeans = KMeans(
                n_clusters=k,
                n_init=20,
                max_iter=500,
                random_state=RANDOM_STATE,
            )
            kmeans_raw = kmeans.fit_predict(matrix)
            kmeans_labels, kmeans_map = _remap_labels(kmeans_raw, raw)
            metrics_rows.append(
                {
                    "feature_set": feature_set,
                    "algorithm": "kmeans",
                    "k": k,
                    **_metrics(matrix, kmeans_labels),
                    "inertia": float(kmeans.inertia_),
                    "bic": np.nan,
                    "converged": True,
                }
            )
            profile_rows.extend(
                _profiles(raw, kmeans_labels, feature_set, "kmeans", k)
            )
            assignments[f"{feature_set}_kmeans_k{k}"] = kmeans_labels
            model_bundle["models"][f"{feature_set}_kmeans_k{k}"] = {
                "model": kmeans,
                "label_mapping": kmeans_map,
            }

            gmm = GaussianMixture(
                n_components=k,
                covariance_type="diag",
                n_init=3,
                max_iter=300,
                reg_covar=1e-5,
                random_state=RANDOM_STATE,
            )
            gmm_raw = gmm.fit_predict(matrix)
            gmm_labels, gmm_map = _remap_labels(gmm_raw, raw)
            metrics_rows.append(
                {
                    "feature_set": feature_set,
                    "algorithm": "gaussian_mixture",
                    "k": k,
                    **_metrics(matrix, gmm_labels),
                    "inertia": np.nan,
                    "bic": float(gmm.bic(matrix)),
                    "converged": bool(gmm.converged_),
                }
            )
            profile_rows.extend(
                _profiles(raw, gmm_labels, feature_set, "gaussian_mixture", k)
            )
            assignments[f"{feature_set}_gmm_k{k}"] = gmm_labels
            model_bundle["models"][f"{feature_set}_gmm_k{k}"] = {
                "model": gmm,
                "label_mapping": gmm_map,
            }
            print(f"Sensitivity fit complete: {feature_set}, K={k}.")

    metrics_frame = pd.DataFrame(metrics_rows)
    profiles_frame = pd.DataFrame(profile_rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = TABLES_DIR / "feature_sensitivity_metrics.csv"
    profiles_path = TABLES_DIR / "feature_sensitivity_profiles.csv"
    assignments_path = TABLES_DIR / "feature_sensitivity_assignments.csv"
    agreement_path = TABLES_DIR / "feature_sensitivity_agreement.csv"
    model_path = MODELS_DIR / "feature_sensitivity_candidates.joblib"
    agreement_frame = _assignment_agreement(assignments)
    metrics_frame.to_csv(metrics_path, index=False, encoding="utf-8")
    profiles_frame.to_csv(
        profiles_path,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    assignments.to_csv(assignments_path, index=False, encoding="utf-8")
    agreement_frame.to_csv(
        agreement_path,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    joblib.dump(model_bundle, model_path, compress=3)
    figure_path = _plot(metrics_frame)
    profile_figure_path = _plot_behavior_mix_k3_profile(profiles_frame)
    return {
        "users": len(raw),
        "feature_sets": ["volume_profile", "behavior_mix"],
        "algorithms": ["kmeans", "gaussian_mixture"],
        "k_values": model_bundle["candidate_k_values"],
        "metrics_csv": str(metrics_path),
        "profiles_csv": str(profiles_path),
        "assignments_csv": str(assignments_path),
        "agreement_csv": str(agreement_path),
        "candidate_models": str(model_path),
        "comparison_figure": str(figure_path),
        "behavior_mix_k3_profile_figure": str(profile_figure_path),
    }


def main() -> None:
    """Run the feature-set sensitivity analysis."""
    for key, value in run_sensitivity().items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
