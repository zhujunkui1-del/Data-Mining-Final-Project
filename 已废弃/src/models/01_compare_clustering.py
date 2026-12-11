"""Compare K-means and diagonal Gaussian Mixture user clusters.

This script produces candidate metrics, cluster assignments, and profiles. It
does not automatically select a final model; the final choice should consider
metrics, cluster sizes, feature profiles, and the project question together.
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


COUNT_FEATURES = [
    "pv_cnt",
    "fav_cnt",
    "cart_cnt",
    "buy_cnt",
    "active_days",
    "buy_days",
    "unique_items",
    "unique_categories",
    "buy_categories",
]
RECENCY_FEATURES = ["recency_active", "recency_buy"]
RATIO_FEATURES = [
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
FEATURE_COLUMNS = COUNT_FEATURES + RECENCY_FEATURES + RATIO_FEATURES
LOG1P_FEATURES = COUNT_FEATURES + ["intent_to_buy_rate"]
PROFILE_FEATURES = [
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
    "d12_event_ratio",
    "geohash_ratio",
]
SILHOUETTE_SAMPLE_SIZE = 1_000


def _relabel_by_purchase_mean(
    labels: np.ndarray,
    user_features: pd.DataFrame,
) -> tuple[np.ndarray, dict[int, int]]:
    """Order cluster IDs by mean purchase count, then activity, descending."""
    cluster_ids = np.unique(labels)
    stats = []
    for cluster_id in cluster_ids:
        members = labels == cluster_id
        mean_buy = float(user_features.loc[members, "buy_cnt"].mean())
        mean_events = float(user_features.loc[members, "total_events"].mean())
        stats.append((int(cluster_id), mean_buy, mean_events))
    ordered = sorted(stats, key=lambda item: (-item[1], -item[2], item[0]))
    mapping = {old_id: new_id for new_id, (old_id, _, _) in enumerate(ordered)}
    relabeled = np.asarray([mapping[int(label)] for label in labels], dtype=np.int16)
    return relabeled, mapping


def _cluster_metrics(
    matrix: np.ndarray,
    labels: np.ndarray,
    sample_size: int,
) -> dict[str, float | int]:
    """Calculate internal metrics; silhouette is estimated on a fixed sample."""
    cluster_count = int(np.unique(labels).size)
    if cluster_count < 2 or cluster_count >= len(labels):
        silhouette = float("nan")
        calinski_harabasz = float("nan")
        davies_bouldin = float("nan")
    else:
        try:
            silhouette = float(
                silhouette_score(
                    matrix,
                    labels,
                    sample_size=min(sample_size, len(labels)),
                    random_state=RANDOM_STATE,
                )
            )
        except ValueError:
            silhouette = float("nan")
        calinski_harabasz = float(calinski_harabasz_score(matrix, labels))
        davies_bouldin = float(davies_bouldin_score(matrix, labels))

    cluster_sizes = pd.Series(labels).value_counts()
    return {
        "n_clusters_found": cluster_count,
        "silhouette_sample": silhouette,
        "silhouette_sample_size": min(sample_size, len(labels)),
        "calinski_harabasz": calinski_harabasz,
        "davies_bouldin": davies_bouldin,
        "smallest_cluster_users": int(cluster_sizes.min()),
        "largest_cluster_users": int(cluster_sizes.max()),
        "smallest_cluster_share": float(cluster_sizes.min() / len(labels)),
    }


def _cluster_profiles(
    user_features: pd.DataFrame,
    labels: np.ndarray,
    algorithm: str,
    k: int,
) -> list[dict[str, Any]]:
    """Summarize each cluster on original, interpretable feature scales."""
    profiles: list[dict[str, Any]] = []
    for cluster_id in sorted(np.unique(labels)):
        members = user_features.loc[labels == cluster_id]
        row: dict[str, Any] = {
            "algorithm": algorithm,
            "k": k,
            "cluster": int(cluster_id),
            "users": int(len(members)),
            "share": float(len(members) / len(user_features)),
            "buyer_share": float((members["buy_cnt"] > 0).mean()),
        }
        for feature in PROFILE_FEATURES:
            row[f"mean_{feature}"] = float(members[feature].mean())
        event_denominator = members["total_events"].clip(lower=1)
        for behavior, count_column in (
            ("pv", "pv_cnt"),
            ("fav", "fav_cnt"),
            ("cart", "cart_cnt"),
            ("buy", "buy_cnt"),
        ):
            row[f"mean_{behavior}_share"] = float(
                (members[count_column] / event_denominator).mean()
            )
        row["median_total_events"] = float(members["total_events"].median())
        row["median_recency_buy"] = float(members["recency_buy"].median())
        profiles.append(row)
    return profiles


def _prepare_features(
    user_features: pd.DataFrame,
) -> tuple[np.ndarray, pd.Series, dict[str, Any]]:
    """Exclude identifiers/redundant totals, transform skew, and standardize."""
    missing_columns = [
        column for column in FEATURE_COLUMNS if column not in user_features.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing model feature columns: {missing_columns}")

    feature_frame = user_features[FEATURE_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )
    missing_counts = feature_frame.isna().sum()
    medians = feature_frame.median()
    feature_frame = feature_frame.fillna(medians)
    if feature_frame.isna().any().any():
        bad_columns = feature_frame.columns[feature_frame.isna().any()].tolist()
        raise ValueError(f"Features remain empty after median fill: {bad_columns}")

    for column in LOG1P_FEATURES:
        if (feature_frame[column] < 0).any():
            raise ValueError(f"log1p feature contains negative values: {column}")
        feature_frame[column] = np.log1p(feature_frame[column])

    scaler = StandardScaler()
    matrix = scaler.fit_transform(feature_frame)
    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "log1p_features": LOG1P_FEATURES,
        "median_fill_values": medians.to_dict(),
        "missing_counts_before_fill": missing_counts.to_dict(),
        "scaler": scaler,
    }
    return matrix, feature_frame, metadata


def _write_comparison_plot(metrics: pd.DataFrame) -> Path:
    """Plot silhouette, K-means inertia, and GMM BIC side by side."""
    plt.rcParams["font.sans-serif"] = CJK_FONT_FALLBACK
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    colors = {"kmeans": "#2563EB", "gaussian_mixture": "#7C3AED"}
    labels = {"kmeans": "K-means", "gaussian_mixture": "Gaussian Mixture"}

    for algorithm in colors:
        subset = metrics.loc[metrics["algorithm"].eq(algorithm)].sort_values("k")
        axes[0].plot(
            subset["k"],
            subset["silhouette_sample"],
            marker="o",
            linewidth=2,
            color=colors[algorithm],
            label=labels[algorithm],
        )
    axes[0].set_title("抽样轮廓系数")
    axes[0].set_xlabel("聚类数 K")
    axes[0].set_ylabel("越高越好")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.3)

    kmeans = metrics.loc[metrics["algorithm"].eq("kmeans")].sort_values("k")
    axes[1].plot(
        kmeans["k"],
        kmeans["inertia"],
        marker="o",
        linewidth=2,
        color=colors["kmeans"],
    )
    axes[1].set_title("K-means 惯性")
    axes[1].set_xlabel("聚类数 K")
    axes[1].set_ylabel("越低越好")
    axes[1].grid(axis="y", alpha=0.3)

    gmm = metrics.loc[metrics["algorithm"].eq("gaussian_mixture")].sort_values("k")
    axes[2].plot(
        gmm["k"],
        gmm["bic"],
        marker="o",
        linewidth=2,
        color=colors["gaussian_mixture"],
    )
    axes[2].set_title("Gaussian Mixture BIC")
    axes[2].set_xlabel("成分数 K")
    axes[2].set_ylabel("越低越好")
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle(
        "聚类候选模型比较（轮廓系数为固定随机种子的抽样估计）",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output = FIGURES_DIR / "cluster_metric_comparison.png"
    fig.savefig(output, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output


def compare_clustering_models(
    feature_csv: Path = USER_FEATURES_CSV,
) -> dict[str, Any]:
    """Fit K-means/GMM for each configured K and export comparisons."""
    feature_csv = Path(feature_csv)
    if not feature_csv.is_file():
        raise FileNotFoundError(f"User feature table was not found: {feature_csv}")

    user_features = pd.read_csv(
        feature_csv,
        dtype={"user_id": "string"},
        encoding="utf-8-sig",
    )
    if "user_id" not in user_features.columns:
        raise ValueError("user_features.csv must include user_id as the join key")
    if user_features["user_id"].duplicated().any():
        raise ValueError("user_id must be unique in user_features.csv")
    if len(user_features) < 3:
        raise ValueError("At least three users are required for clustering metrics")

    matrix, _, preprocessing = _prepare_features(user_features)
    metrics_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    assignments = pd.DataFrame({"user_id": user_features["user_id"]})
    fitted_models: dict[str, Any] = {}
    k_values = sorted(set(CANDIDATE_K_RANGE))
    if not k_values or min(k_values) < 2 or max(k_values) >= len(user_features):
        raise ValueError(f"Invalid CANDIDATE_K_RANGE: {CANDIDATE_K_RANGE}")

    for k in k_values:
        kmeans = KMeans(
            n_clusters=k,
            n_init=20,
            max_iter=500,
            random_state=RANDOM_STATE,
        )
        kmeans_raw = kmeans.fit_predict(matrix)
        kmeans_labels, kmeans_mapping = _relabel_by_purchase_mean(
            kmeans_raw,
            user_features,
        )
        kmeans_scores = _cluster_metrics(
            matrix,
            kmeans_labels,
            SILHOUETTE_SAMPLE_SIZE,
        )
        metrics_rows.append(
            {
                "algorithm": "kmeans",
                "k": k,
                **kmeans_scores,
                "inertia": float(kmeans.inertia_),
                "aic": np.nan,
                "bic": np.nan,
                "converged": True,
                "iterations": int(kmeans.n_iter_),
            }
        )
        profile_rows.extend(
            _cluster_profiles(user_features, kmeans_labels, "kmeans", k)
        )
        assignments[f"kmeans_k{k}"] = kmeans_labels
        fitted_models[f"kmeans_k{k}"] = {
            "model": kmeans,
            "label_mapping": kmeans_mapping,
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
        gmm_labels, gmm_mapping = _relabel_by_purchase_mean(gmm_raw, user_features)
        gmm_scores = _cluster_metrics(
            matrix,
            gmm_labels,
            SILHOUETTE_SAMPLE_SIZE,
        )
        metrics_rows.append(
            {
                "algorithm": "gaussian_mixture",
                "k": k,
                **gmm_scores,
                "inertia": np.nan,
                "aic": float(gmm.aic(matrix)),
                "bic": float(gmm.bic(matrix)),
                "converged": bool(gmm.converged_),
                "iterations": int(gmm.n_iter_),
            }
        )
        profile_rows.extend(
            _cluster_profiles(user_features, gmm_labels, "gaussian_mixture", k)
        )
        assignments[f"gmm_k{k}"] = gmm_labels
        fitted_models[f"gmm_k{k}"] = {
            "model": gmm,
            "label_mapping": gmm_mapping,
        }
        print(f"Compared K={k} for K-means and Gaussian Mixture.")

    metrics_frame = pd.DataFrame(metrics_rows)
    profiles_frame = pd.DataFrame(profile_rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = TABLES_DIR / "cluster_metrics.csv"
    profiles_path = TABLES_DIR / "cluster_profiles.csv"
    assignments_path = TABLES_DIR / "cluster_assignments.csv"
    model_path = MODELS_DIR / "cluster_candidates.joblib"

    metrics_frame.to_csv(metrics_path, index=False, encoding="utf-8")
    profiles_frame.to_csv(
        profiles_path,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    assignments.to_csv(assignments_path, index=False, encoding="utf-8")
    preprocessing["random_state"] = RANDOM_STATE
    preprocessing["candidate_k_values"] = k_values
    preprocessing["models"] = fitted_models
    joblib.dump(preprocessing, model_path, compress=3)
    figure_path = _write_comparison_plot(metrics_frame)

    return {
        "users": len(user_features),
        "features_used": len(FEATURE_COLUMNS),
        "algorithms": ["kmeans", "gaussian_mixture"],
        "k_values": k_values,
        "silhouette_sample_size": min(SILHOUETTE_SAMPLE_SIZE, len(user_features)),
        "metrics_csv": str(metrics_path),
        "profiles_csv": str(profiles_path),
        "assignments_csv": str(assignments_path),
        "candidate_models": str(model_path),
        "comparison_figure": str(figure_path),
    }


def main() -> None:
    """Run the clustering comparison and report output locations."""
    summary = compare_clustering_models()
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
