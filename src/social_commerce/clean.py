"""Audit raw rows and produce a cleaned table without fitting any transforms."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import EXCLUDED, FEATURES, GROUP, PROCESSED, RAW, TARGET


def clean(source: Path, output: Path) -> None:
    raw = pd.read_csv(source, encoding="utf-8-sig", dtype={"user_id": "string", GROUP: "string"})
    columns = ["user_id", GROUP, *FEATURES, TARGET]
    missing = set(columns) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    frame = raw[columns].copy()
    missing_before = frame.isna().sum().to_dict()
    for column in ["user_id", GROUP, "category"]:
        frame[column] = frame[column].astype("string").str.strip().replace("", pd.NA)
    for column in [*FEATURES, TARGET]:
        if column != "category":
            frame[column] = pd.to_numeric(frame[column], errors="coerce").replace(
                [float("inf"), -float("inf")], float("nan")
            )
    invalid = frame[["user_id", GROUP]].isna().any(axis=1) | ~frame[TARGET].isin([0, 1])
    frame = frame.loc[~invalid].drop_duplicates().copy()
    duplicate_rows = len(raw) - int(invalid.sum()) - len(frame)
    masked = {}
    constraints = {
        **{name: (0, None) for name in (
            "price", "title_length", "img_count", "like_num", "comment_num", "share_num",
            "collect_num", "user_level",
        )},
        "age": (0, 120),
    }
    for column, (lower, upper) in constraints.items():
        bad = frame[column].lt(lower)
        if upper is not None:
            bad |= frame[column].gt(upper)
        masked[column] = int(bad.sum())
        frame.loc[bad, column] = float("nan")
    for column in ["gender", "has_video", "is_follow_author"]:
        bad = frame[column].notna() & ~frame[column].isin([0, 1])
        masked[column] = int(bad.sum())
        frame.loc[bad, column] = float("nan")
    frame[TARGET] = frame[TARGET].astype(int)
    if frame[TARGET].nunique() != 2:
        raise ValueError("Both purchase labels are required after cleaning.")
    category_counts = frame.groupby(GROUP)["category"].nunique()
    report = {
        "source_file": source.name,
        "source_release_year": 2025,
        "raw_rows": len(raw),
        "raw_columns": len(raw.columns),
        "missing_before": missing_before,
        "invalid_required_or_label_rows": int(invalid.sum()),
        "duplicate_rows_removed": duplicate_rows,
        "masked_out_of_range": masked,
        "missing_after": frame.isna().sum().to_dict(),
        "clean_rows": len(frame),
        "users": int(frame["user_id"].nunique()),
        "items": int(frame[GROUP].nunique()),
        "items_with_multiple_categories": int(category_counts.gt(1).sum()),
        "label_counts": {str(k): int(v) for k, v in frame[TARGET].value_counts().items()},
        "excluded_features_present": sorted(set(EXCLUDED) & set(raw.columns)),
    }
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "social_commerce_clean.csv", index=False)
    (output / "social_commerce_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Clean rows: {len(frame):,} / {len(raw):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=PROCESSED)
    args = parser.parse_args()
    clean(args.source, args.output)
