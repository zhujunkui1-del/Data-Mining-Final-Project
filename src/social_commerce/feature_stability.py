"""Compare feature groups on matched development folds without opening the test set."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .config import GROUP, PRODUCT, PROFILE, PROCESSED, RESULTS, SEED, SOCIAL, TARGET
from .train import partition, pipeline


def compare(source: Path, output: Path) -> None:
    frame = pd.read_csv(source, dtype={GROUP: "string", "user_id": "string"})
    train, validation, _ = partition(frame)
    development = pd.concat([train, validation], ignore_index=True)
    if development["user_id"].duplicated().any():
        raise ValueError("Development rows must have unique user IDs for this comparison.")

    product = PRODUCT + ["category"]
    counts = [name for name in SOCIAL if name != "is_follow_author"]
    designs = {
        "product": product,
        "product_social": product + SOCIAL,
        "product_social_profile": product + SOCIAL + PROFILE,
        "product_no_category": PRODUCT,
        "product_social_no_category": PRODUCT + SOCIAL,
        "product_social_profile_no_category": PRODUCT + SOCIAL + PROFILE,
        "product_follow_only": product + ["is_follow_author"],
        "product_interaction_counts": product + counts,
    }
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    slices = []
    for fold, (fit, holdout) in enumerate(
        folds.split(development, development[TARGET], groups=development[GROUP]), start=1
    ):
        fit_data = development.iloc[fit]
        held_data = development.iloc[holdout]
        held_scores = {}
        for name, columns in designs.items():
            model = pipeline(columns, LogisticRegression(max_iter=500))
            model.fit(fit_data[columns], fit_data[TARGET])
            scores = model.predict_proba(held_data[columns])[:, 1]
            held_scores[name] = scores
            rows.append({
                "fold": fold,
                "design": name,
                "validation_rows": len(held_data),
                "positive_rate": held_data[TARGET].mean(),
                "average_precision": average_precision_score(held_data[TARGET], scores),
                "roc_auc": roc_auc_score(held_data[TARGET], scores),
            })
        for category, group in held_data.reset_index(drop=True).groupby("category"):
            labels = group[TARGET]
            if labels.nunique() < 2:
                continue
            ap = {
                name: average_precision_score(labels, held_scores[name][group.index])
                for name in ("product", "product_social", "product_interaction_counts")
            }
            slices.append({
                "category": category,
                "fold": fold,
                "rows": len(group),
                "purchases": int(labels.sum()),
                "product_ap": ap["product"],
                "counts_gain": ap["product_interaction_counts"] - ap["product"],
                "social_gain": ap["product_social"] - ap["product"],
            })

    scores = pd.DataFrame(rows)
    summary = scores.groupby("design", sort=False).agg(
        ap_mean=("average_precision", "mean"),
        ap_sd=("average_precision", "std"),
        auc_mean=("roc_auc", "mean"),
    )
    paired = scores.pivot(index="fold", columns="design", values="average_precision")
    deltas = pd.DataFrame({
        "social_gain": paired["product_social"] - paired["product"],
        "profile_gain": paired["product_social_profile"] - paired["product_social"],
        "social_gain_no_category": paired["product_social_no_category"] - paired["product_no_category"],
        "category_gain_full": paired["product_social_profile"] - paired["product_social_profile_no_category"],
        "follow_only_gain": paired["product_follow_only"] - paired["product"],
        "interaction_counts_gain": paired["product_interaction_counts"] - paired["product"],
        "counts_gain_after_follow": paired["product_social"] - paired["product_follow_only"],
    })
    category_summary = pd.DataFrame(slices).groupby("category", as_index=False).agg(
        rows=("rows", "sum"), purchases=("purchases", "sum"), folds=("fold", "size"),
        counts_gain=("counts_gain", "mean"), social_gain=("social_gain", "mean"),
    )
    category_summary["purchase_share"] = category_summary["purchases"] / category_summary["rows"]
    follow_summary = development.groupby(["category", "is_follow_author"], as_index=False).agg(
        rows=(TARGET, "size"), purchase_share=(TARGET, "mean"),
    )
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "feature_cv_folds.csv", index=False, float_format="%.6f")
    summary.to_csv(output / "feature_cv_summary.csv", float_format="%.6f")
    deltas.to_csv(output / "feature_cv_paired_deltas.csv", float_format="%.6f")
    category_summary.to_csv(output / "feature_cv_categories.csv", index=False, float_format="%.6f")
    follow_summary.to_csv(output / "feature_follow_by_category.csv", index=False, float_format="%.6f")
    print(summary.round(4).to_string())
    print(deltas.agg(["mean", "min", "max"]).round(4).to_string())
    print(category_summary.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PROCESSED / "social_commerce_clean.csv")
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    compare(args.source, args.output)
