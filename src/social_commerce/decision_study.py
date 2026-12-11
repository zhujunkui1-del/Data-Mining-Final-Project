"""Matched fold comparisons for feature groups, service budgets and category conflicts."""

import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .config import GROUP, PRODUCT, PROFILE, PROCESSED, RESULTS, SEED, SOCIAL, TARGET
from .train import partition, pipeline


def score(fit, held, features, estimator):
    model = pipeline(features, estimator)
    model.fit(fit[features], fit[TARGET])
    return model.predict_proba(held[features])[:, 1]


def expected_hits(labels, scores, budget):
    """Average over all random tie breaks at the selection boundary."""
    boundary = np.partition(scores, len(scores) - budget)[len(scores) - budget]
    above = scores > boundary
    tied = scores == boundary
    return float(labels[above].sum() + (budget - above.sum()) * labels[tied].mean())


def evaluation(labels, scores):
    return {"ap": average_precision_score(labels, scores),
            "auc": roc_auc_score(labels, scores)}


def main():
    frame = pd.read_csv(PROCESSED / "social_commerce_clean.csv",
                        dtype={GROUP: "string", "user_id": "string"})
    train, validation, _ = partition(frame)
    development = pd.concat([train, validation], ignore_index=True)
    category_counts = development.groupby(GROUP)["category"].agg(["size", "count", "nunique"])
    consistent = category_counts.index[
        category_counts["size"].gt(1) & category_counts["nunique"].eq(1)
        & category_counts["size"].eq(category_counts["count"])
    ]
    product = PRODUCT + ["category"]
    social = product + SOCIAL
    full = social + PROFILE
    designs = {
        "product": product, "social": social, "level": social + ["user_level"],
        "demographics": social + ["age", "gender"], "full": full,
        "no_category": [field for field in full if field != "category"],
    }
    features, ranking, category = [], [], []
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(
            development, development[TARGET], development[GROUP]), 1):
        fit, held = development.iloc[train_idx], development.iloc[test_idx]
        y = held[TARGET].to_numpy()
        results = {name: score(fit, held, fields, LogisticRegression(max_iter=500))
                   for name, fields in designs.items()}
        for name, pred in results.items():
            features.append({"fold": fold, "design": name, **evaluation(y, pred)})
        boosted = score(fit, held, full, HistGradientBoostingClassifier(max_iter=150, random_state=SEED))
        for fraction in (.05, .10, .20):
            budget = math.ceil(len(held) * fraction)
            for name, pred in {
                "model": boosted, "follow": held["is_follow_author"].fillna(0).to_numpy(),
                "random": np.zeros(len(held)),
            }.items():
                ranking.append({"fold": fold, "fraction": fraction, "method": name,
                                "budget": budget, "positives": int(y.sum()),
                                "hits": expected_hits(y, pred, budget)})
        for name, mask in {
            "all": np.ones(len(held), dtype=bool),
            "consistent_repeat": held[GROUP].isin(consistent).to_numpy(),
        }.items():
            labels = y[mask]
            if len(np.unique(labels)) != 2:
                continue
            for setting in ("full", "no_category"):
                category.append({"fold": fold, "cohort": name, "design": setting,
                                 "rows": int(mask.sum()), "positives": int(labels.sum()),
                                 **evaluation(labels, results[setting][mask])})
        local_fit, local_held = fit[fit[GROUP].isin(consistent)], held[held[GROUP].isin(consistent)]
        if local_fit[TARGET].nunique() == local_held[TARGET].nunique() == 2:
            for setting in ("full", "no_category"):
                pred = score(local_fit, local_held, designs[setting], LogisticRegression(max_iter=500))
                category.append({"fold": fold, "cohort": "consistent_refit", "design": setting,
                                 "rows": len(local_held), "positives": int(local_held[TARGET].sum()),
                                 **evaluation(local_held[TARGET], pred)})

    feature_rows = pd.DataFrame(features)
    wide = feature_rows.pivot(index="fold", columns="design", values="ap")
    deltas = pd.DataFrame({
        "level_increment": wide["level"] - wide["social"],
        "demographics_increment": wide["demographics"] - wide["social"],
        "demographics_after_level": wide["full"] - wide["level"],
    })
    rank_rows = pd.DataFrame(ranking)
    budget = rank_rows.groupby(["fraction", "method"], as_index=False)[["budget", "positives", "hits"]].sum()
    budget["precision"] = budget["hits"] / budget["budget"]
    budget["recall"] = budget["hits"] / budget["positives"]
    category_rows = pd.DataFrame(category)
    category_summary = category_rows.groupby(["cohort", "design"], as_index=False).agg(
        rows=("rows", "sum"), positives=("positives", "sum"), ap=("ap", "mean"), auc=("auc", "mean"),
        folds=("fold", "size"),
    )
    category_summary["positive_share"] = category_summary["positives"] / category_summary["rows"]
    feature_summary = feature_rows.groupby("design", as_index=False).agg(
        ap=("ap", "mean"), ap_sd=("ap", "std"), auc=("auc", "mean"),
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "decision_feature_folds": feature_rows, "decision_features": feature_summary,
        "decision_feature_deltas": deltas.reset_index(), "decision_budget_folds": rank_rows,
        "decision_budget": budget, "decision_category_folds": category_rows,
        "decision_categories": category_summary,
    }.items():
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6f")
    for table in (feature_summary, deltas.agg(["mean", "min", "max"]), budget, category_summary):
        print(table.round(5).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
