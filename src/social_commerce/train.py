"""Compare feature groups and predict the recorded purchase label."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import GROUP, PRODUCT, PROFILE, PROCESSED, RESULTS, SEED, SOCIAL, TARGET


def partition(frame):
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    pool, test = next(outer.split(frame, groups=frame[GROUP]))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED + 1)
    train, valid = next(inner.split(frame.iloc[pool], groups=frame.iloc[pool][GROUP]))
    return frame.iloc[pool[train]], frame.iloc[pool[valid]], frame.iloc[test]


def pipeline(columns, classifier):
    categorical = [name for name in columns if name in {"category", "gender"}]
    numeric = [name for name in columns if name not in categorical]
    prep = ColumnTransformer([
        ("number", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("category", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])
    return Pipeline([("preprocess", prep), ("classifier", classifier)])


def metrics(labels, scores):
    predictions = scores >= 0.5
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "precision_at_0_5": float(precision_score(labels, predictions, zero_division=0)),
        "recall_at_0_5": float(recall_score(labels, predictions, zero_division=0)),
        "f1_at_0_5": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def train(source: Path, output: Path) -> None:
    frame = pd.read_csv(source, dtype={GROUP: "string", "user_id": "string"})
    development, validation, test = partition(frame)
    splits = {"train": development, "validation": validation, "test": test}
    for name, split in splits.items():
        if split[TARGET].nunique() != 2:
            raise ValueError(f"Split {name} does not contain both labels.")
    # The downloaded release has one row per user. If that changes, disallow user overlap.
    user_sets = [set(split["user_id"]) for split in splits.values()]
    if any(user_sets[i] & user_sets[j] for i, j in [(0, 1), (0, 2), (1, 2)]):
        raise ValueError("User IDs cross splits. A joint user/item grouping strategy is required.")

    product = PRODUCT + ["category"]
    full = product + SOCIAL + PROFILE
    candidates = {
        "prior_baseline": (product, DummyClassifier(strategy="prior")),
        "product_logistic": (product, LogisticRegression(max_iter=500)),
        "product_social_logistic": (product + SOCIAL, LogisticRegression(max_iter=500)),
        "full_logistic": (full, LogisticRegression(max_iter=500)),
        "full_gradient_boosting": (
            full, HistGradientBoostingClassifier(max_iter=150, random_state=SEED)
        ),
    }
    results = []
    fitted = {}
    for name, (columns, classifier) in candidates.items():
        model = pipeline(columns, classifier)
        model.fit(development[columns], development[TARGET])
        scores = model.predict_proba(validation[columns])[:, 1]
        results.append({"model": name, **metrics(validation[TARGET], scores)})
        fitted[name] = columns, model
    selected = max(
        (row for row in results if row["model"] != "prior_baseline"),
        key=lambda row: row["average_precision"],
    )["model"]
    columns, model = fitted[selected]
    scores = model.predict_proba(test[columns])[:, 1]
    baseline_columns, baseline = fitted["prior_baseline"]
    baseline_scores = baseline.predict_proba(test[baseline_columns])[:, 1]
    report = {
        "split_strategy": "grouped by item_id; seeded 60/20/20 by item groups",
        "seed": SEED,
        "splits": {name: {
            "rows": len(split), "groups": int(split[GROUP].nunique()),
            "positive_rate": float(split[TARGET].mean()),
        } for name, split in splits.items()},
        "selection_metric": "validation average precision",
        "validation": results,
        "selected_model": selected,
        "selected_features": columns,
        "test_selected": metrics(test[TARGET], scores),
        "test_prior_baseline": metrics(test[TARGET], baseline_scores),
        "threshold": 0.5,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "model_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(results).to_csv(output / "validation_comparison.csv", index=False)
    joblib.dump({"pipeline": model, "features": columns, "threshold": 0.5},
                output / "purchase_model.joblib", compress=3)
    print(f"Selected: {selected}; test AP: {report['test_selected']['average_precision']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PROCESSED / "social_commerce_clean.csv")
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    train(args.source, args.output)
