"""Check K-means label and profile stability across random initializations."""

from __future__ import annotations

import importlib.util
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, RANDOM_STATE, TABLES_DIR, USER_FEATURES_CSV  # noqa: E402


K_VALUES = (2, 3)
SEEDS = (RANDOM_STATE, 7, 13, 23, 37, 101, 2026, 31415, 271828, 8675309)
SILHOUETTE_SAMPLE_SIZE = 1_000
SEGMENTER_PATH = MODELS_DIR / "recommended_user_segmenter.joblib"
CANDIDATE_ASSIGNMENTS_PATH = TABLES_DIR / "feature_sensitivity_assignments.csv"


def _load_feature_builder():
    """Load the canonical behavior-mix feature builder from script 03."""
    module_path = PROJECT_ROOT / "src" / "models" / "03_export_recommended_segmentation.py"
    spec = importlib.util.spec_from_file_location(
        "recommended_segmentation_feature_builder",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load feature builder from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module._build_features


def _relabel_by_purchase_mean(
    labels: np.ndarray,
    user_features: pd.DataFrame,
) -> np.ndarray:
    """Order labels by average purchases, then total events, descending."""
    summaries = []
    for label in np.unique(labels):
        members = labels == label
        summaries.append(
            (
                int(label),
                float(user_features.loc[members, "buy_cnt"].mean()),
                float(user_features.loc[members, "total_events"].mean()),
            )
        )
    ordered = sorted(summaries, key=lambda row: (-row[1], -row[2], row[0]))
    mapping = {old_label: new_label for new_label, (old_label, _, _) in enumerate(ordered)}
    return np.asarray([mapping[int(label)] for label in labels], dtype=np.int16)


def _profile_rows(
    user_features: pd.DataFrame,
    labels: np.ndarray,
    k: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows = []
    total_users = len(user_features)
    for cluster in range(k):
        members = user_features.loc[labels == cluster]
        denominator = members["total_events"].clip(lower=1)
        row: dict[str, Any] = {
            "k": k,
            "seed": seed,
            "cluster": cluster,
            "users": len(members),
            "share": len(members) / total_users,
            "buyer_share": float((members["buy_cnt"] > 0).mean()),
            "mean_total_events": float(members["total_events"].mean()),
            "mean_buy_cnt": float(members["buy_cnt"].mean()),
        }
        for behavior in ("pv", "fav", "cart", "buy"):
            row[f"mean_{behavior}_share"] = float(
                (members[f"{behavior}_cnt"] / denominator).mean()
            )
        rows.append(row)
    return rows


def assess_seed_stability() -> dict[str, Any]:
    """Refit K=2/3 across seeds and export label/profile stability summaries."""
    user_features = pd.read_csv(
        USER_FEATURES_CSV,
        dtype={"user_id": "string"},
        encoding="utf-8-sig",
    )
    segmenter = joblib.load(SEGMENTER_PATH)
    feature_builder = _load_feature_builder()
    feature_frame = feature_builder(user_features)
    feature_frame = feature_frame.fillna(pd.Series(segmenter["imputation_values"]))
    if feature_frame.isna().any().any():
        raise ValueError("Behavior-mix features remain missing after median fill")
    matrix = segmenter["scaler"].transform(feature_frame)

    saved_assignments = pd.read_csv(
        CANDIDATE_ASSIGNMENTS_PATH,
        dtype={"user_id": "string"},
        encoding="utf-8",
    )
    saved_assignments = user_features[["user_id"]].merge(
        saved_assignments,
        on="user_id",
        how="left",
        validate="one_to_one",
    )

    run_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for k in K_VALUES:
        labelings: list[np.ndarray] = []
        silhouettes: list[float] = []
        reference = saved_assignments[f"behavior_mix_kmeans_k{k}"].to_numpy()
        for seed in SEEDS:
            estimator = KMeans(
                n_clusters=k,
                n_init=20,
                max_iter=500,
                random_state=seed,
            )
            labels = _relabel_by_purchase_mean(
                estimator.fit_predict(matrix),
                user_features,
            )
            labelings.append(labels)
            silhouette = float(
                silhouette_score(
                    matrix,
                    labels,
                    sample_size=min(SILHOUETTE_SAMPLE_SIZE, len(labels)),
                    random_state=RANDOM_STATE,
                )
            )
            silhouettes.append(silhouette)
            sizes = pd.Series(labels).value_counts()
            run_rows.append(
                {
                    "k": k,
                    "seed": seed,
                    "ari_vs_saved_candidate": float(
                        adjusted_rand_score(reference, labels)
                    ),
                    "silhouette_sample": silhouette,
                    "smallest_cluster_share": float(sizes.min() / len(labels)),
                }
            )
            profile_rows.extend(
                _profile_rows(user_features, labels, k, seed)
            )

        pairwise_ari = [
            float(adjusted_rand_score(labelings[left], labelings[right]))
            for left, right in combinations(range(len(labelings)), 2)
        ]
        reference_ari = [
            float(adjusted_rand_score(reference, labels)) for labels in labelings
        ]
        summary_rows.append(
            {
                "k": k,
                "runs": len(SEEDS),
                "pairwise_ari_mean": float(np.mean(pairwise_ari)),
                "pairwise_ari_min": float(np.min(pairwise_ari)),
                "ari_vs_saved_candidate_mean": float(np.mean(reference_ari)),
                "ari_vs_saved_candidate_min": float(np.min(reference_ari)),
                "silhouette_mean": float(np.mean(silhouettes)),
                "silhouette_min": float(np.min(silhouettes)),
                "silhouette_max": float(np.max(silhouettes)),
                "smallest_cluster_share_min": float(
                    min(row["smallest_cluster_share"] for row in run_rows if row["k"] == k)
                ),
            }
        )

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    runs_path = TABLES_DIR / "cluster_seed_stability_runs.csv"
    summary_path = TABLES_DIR / "cluster_seed_stability_summary.csv"
    profiles_path = TABLES_DIR / "cluster_seed_stability_profiles.csv"
    pd.DataFrame(run_rows).to_csv(runs_path, index=False, encoding="utf-8", float_format="%.6f")
    pd.DataFrame(summary_rows).to_csv(
        summary_path,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    pd.DataFrame(profile_rows).to_csv(
        profiles_path,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    return {
        "users": len(user_features),
        "seeds_per_k": len(SEEDS),
        "k_values": list(K_VALUES),
        "runs_csv": str(runs_path),
        "summary_csv": str(summary_path),
        "profiles_csv": str(profiles_path),
    }


def main() -> None:
    """Run the random-seed stability analysis."""
    for key, value in assess_seed_stability().items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
