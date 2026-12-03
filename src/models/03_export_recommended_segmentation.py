"""Export the recommended behavior-mix K-means K=3 segmentation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, TABLES_DIR, USER_FEATURES_CSV  # noqa: E402
from src.models.behavior_mix_features import (  # noqa: E402
    BEHAVIOR_MIX_FEATURES,
    build_behavior_mix_features,
)

SELECTED_CANDIDATE = "behavior_mix_kmeans_k3"
# Retain this alias for already-exported bundles that store the previous builder path.
_build_features = build_behavior_mix_features
SEGMENT_NAMES = {
    0: "高活跃高购买频次",
    1: "活跃量较低但购买占比较高",
    2: "浏览为主且购买参与较低",
}


def predict_segments(
    user_features: pd.DataFrame,
    model_artifact: dict[str, Any],
) -> pd.DataFrame:
    """Assign named segments to a user-feature frame with the saved model."""
    feature_frame = build_behavior_mix_features(user_features)
    imputation_values = pd.Series(model_artifact["imputation_values"])
    feature_frame = feature_frame.fillna(imputation_values)
    if feature_frame.isna().any().any():
        raise ValueError("Behavior-mix features remain missing after median fill")

    scaled = model_artifact["scaler"].transform(feature_frame)
    raw_labels = model_artifact["model"].predict(scaled)
    label_mapping = model_artifact["label_mapping"]
    segment_ids = np.asarray(
        [label_mapping[int(label)] for label in raw_labels],
        dtype=np.int16,
    )
    result = pd.DataFrame(
        {"user_id": user_features["user_id"], "segment_id": segment_ids}
    )
    result["segment_name"] = result["segment_id"].map(
        model_artifact["segment_names"]
    )
    return result


def export_recommended_segmentation() -> dict[str, Any]:
    """Predict, verify, and export labels and the selected fitted model."""
    user_features = pd.read_csv(
        USER_FEATURES_CSV,
        dtype={"user_id": "string"},
        encoding="utf-8-sig",
    )
    if user_features["user_id"].duplicated().any():
        raise ValueError("user_id must be unique in user_features.csv")

    candidate_path = MODELS_DIR / "feature_sensitivity_candidates.joblib"
    candidate_bundle = joblib.load(candidate_path)
    selected = candidate_bundle["models"][SELECTED_CANDIDATE]
    scaler = candidate_bundle["feature_sets"]["behavior_mix"]["scaler"]
    feature_frame = build_behavior_mix_features(user_features)
    imputation_values = feature_frame.median()
    model_artifact = {
        "algorithm": "KMeans",
        "feature_set": "behavior_mix",
        "n_clusters": 3,
        "candidate_key": SELECTED_CANDIDATE,
        "feature_builder": (
            "src/models/behavior_mix_features.py::build_behavior_mix_features"
        ),
        "random_state": candidate_bundle["random_state"],
        "feature_columns": BEHAVIOR_MIX_FEATURES,
        "imputation_values": imputation_values.to_dict(),
        "scaler": scaler,
        "model": selected["model"],
        "label_mapping": selected["label_mapping"],
        "segment_names": SEGMENT_NAMES,
    }
    actual_assignments = predict_segments(user_features, model_artifact)

    candidate_assignments = pd.read_csv(
        TABLES_DIR / "feature_sensitivity_assignments.csv",
        dtype={"user_id": "string"},
        encoding="utf-8",
    )[["user_id", SELECTED_CANDIDATE]].rename(
        columns={SELECTED_CANDIDATE: "expected_segment_id"}
    )
    comparison = actual_assignments.merge(
        candidate_assignments,
        on="user_id",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not comparison["_merge"].eq("both").all() or not comparison[
        "segment_id"
    ].eq(comparison["expected_segment_id"]).all():
        raise ValueError("Exported labels differ from the saved candidate labels")

    assignments_path = TABLES_DIR / "recommended_segment_assignments.csv"
    actual_assignments.to_csv(assignments_path, index=False, encoding="utf-8")

    profile_path = TABLES_DIR / "feature_sensitivity_profiles.csv"
    profiles = pd.read_csv(profile_path, encoding="utf-8")
    profiles = profiles.loc[
        profiles["feature_set"].eq("behavior_mix")
        & profiles["algorithm"].eq("kmeans")
        & profiles["k"].eq(3)
    ].copy()
    profiles["segment_name"] = profiles["cluster"].map(SEGMENT_NAMES)
    recommended_profiles_path = TABLES_DIR / "recommended_segment_profiles.csv"
    profiles.to_csv(
        recommended_profiles_path,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )

    model_path = MODELS_DIR / "recommended_user_segmenter.joblib"
    joblib.dump(model_artifact, model_path, compress=3)
    return {
        "users": len(user_features),
        "labels_verified_against_candidate": True,
        "segments": len(SEGMENT_NAMES),
        "assignments_csv": str(assignments_path),
        "profiles_csv": str(recommended_profiles_path),
        "model_artifact": str(model_path),
    }


def main() -> None:
    """Export the selected candidate artifacts."""
    for key, value in export_recommended_segmentation().items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
