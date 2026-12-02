"""Build one user-level feature row for the clustering and profiling modules.

The raw CSV is processed in chunks. Event counts retain repeated source log
rows; item/category cardinalities use per-user distinct sets. No source rows are
deleted or written back to the raw file.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    D12_DAY_DATE,
    D12_PREHEAT_DATE,
    NIGHT_HOURS,
    NO_BUY_RECENCY,
    RAW_USER_CSV,
    REFERENCE_DATE,
    USER_FEATURES_CSV,
    VALID_BEHAVIOR_TYPES,
    VALID_DATE_MAX,
    VALID_DATE_MIN,
)


EXPECTED_COLUMNS = [
    "user_id",
    "item_id",
    "behavior_type",
    "user_geohash",
    "item_category",
    "time",
]
REQUIRED_COLUMNS = [
    "user_id",
    "item_id",
    "behavior_type",
    "item_category",
    "time",
]
FEATURE_COLUMNS = [
    "user_id",
    "total_events",
    "active_days",
    "avg_daily_events",
    "recency_active",
    "pv_cnt",
    "fav_cnt",
    "cart_cnt",
    "buy_cnt",
    "buy_days",
    "has_buy",
    "recency_buy",
    "pv_to_buy_rate",
    "cart_fav_ratio",
    "intent_to_buy_rate",
    "unique_items",
    "unique_categories",
    "buy_categories",
    "top1_cat_ratio",
    "night_ratio",
    "weekend_ratio",
    "d12_event_ratio",
    "d12_buy_ratio",
    "geohash_ratio",
]
CHUNK_SIZE = 200_000


def _blank_mask(values: pd.Series) -> pd.Series:
    """Return a mask for empty or whitespace-only string values."""
    return values.isna() | values.str.strip().eq("")


@dataclass
class UserAccumulator:
    """Compact running aggregates for one user across CSV chunks."""

    total_events: int = 0
    pv_cnt: int = 0
    fav_cnt: int = 0
    cart_cnt: int = 0
    buy_cnt: int = 0
    night_events: int = 0
    weekend_events: int = 0
    d12_events: int = 0
    d12_buy_events: int = 0
    geohash_events: int = 0
    active_dates: set[str] = field(default_factory=set)
    buy_dates: set[str] = field(default_factory=set)
    item_ids: set[str] = field(default_factory=set)
    category_event_counts: Counter[str] = field(default_factory=Counter)
    buy_categories: set[str] = field(default_factory=set)
    last_active_date: str | None = None
    last_buy_date: str | None = None


def _max_date(current: str | None, candidate: str) -> str:
    """Return the later ISO-formatted calendar date."""
    return candidate if current is None else max(current, candidate)


def build_user_features(
    raw_csv: Path = RAW_USER_CSV,
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, Any]:
    """Aggregate valid source events and write the contracted user feature table."""
    raw_csv = Path(raw_csv)
    if not raw_csv.is_file():
        raise FileNotFoundError(
            f"Raw CSV was not found: {raw_csv}. Set RAW_USER_CSV before running."
        )
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    behavior_types = set(VALID_BEHAVIOR_TYPES)
    start_time = pd.Timestamp(f"{VALID_DATE_MIN} 00")
    end_time = pd.Timestamp(f"{VALID_DATE_MAX} 23")
    reference_date = pd.Timestamp(REFERENCE_DATE)
    d12_dates = {D12_PREHEAT_DATE, D12_DAY_DATE}
    dtype = {column: "string" for column in EXPECTED_COLUMNS}

    accumulators: dict[str, UserAccumulator] = defaultdict(UserAccumulator)
    rows_read = 0
    rows_aggregated = 0
    rows_filtered = 0

    chunks = pd.read_csv(
        raw_csv,
        encoding="utf-8-sig",
        dtype=dtype,
        keep_default_na=False,
        chunksize=chunk_size,
        on_bad_lines="error",
    )

    for chunk_number, chunk in enumerate(chunks, start=1):
        actual_columns = list(chunk.columns)
        if actual_columns != EXPECTED_COLUMNS:
            raise ValueError(
                "Unexpected CSV columns. "
                f"Expected {EXPECTED_COLUMNS}, received {actual_columns}."
            )

        rows_read += len(chunk)
        missing_required = pd.Series(False, index=chunk.index)
        for column in REQUIRED_COLUMNS:
            missing_required |= _blank_mask(chunk[column])

        behavior_type = chunk["behavior_type"].str.strip()
        parsed_time = pd.to_datetime(
            chunk["time"].str.strip(),
            format="%Y-%m-%d %H",
            errors="coerce",
        )
        valid_mask = (
            behavior_type.isin(behavior_types)
            & parsed_time.notna()
            & parsed_time.ge(start_time)
            & parsed_time.le(end_time)
            & ~missing_required
        )
        rows_filtered += int((~valid_mask).sum())
        valid = chunk.loc[valid_mask].copy()
        if valid.empty:
            continue

        rows_aggregated += len(valid)
        valid["behavior_type"] = behavior_type.loc[valid_mask]
        valid["_date"] = parsed_time.loc[valid_mask].dt.strftime("%Y-%m-%d")
        valid["_hour"] = parsed_time.loc[valid_mask].dt.hour
        valid["_weekday"] = parsed_time.loc[valid_mask].dt.dayofweek
        valid["_is_night"] = valid["_hour"].isin(NIGHT_HOURS)
        valid["_is_weekend"] = valid["_weekday"].ge(5)
        valid["_is_d12_period"] = valid["_date"].isin(d12_dates)
        valid["_is_d12_buy"] = (
            valid["_date"].eq(D12_DAY_DATE)
            & valid["behavior_type"].eq("4")
        )
        valid["_has_geohash"] = ~_blank_mask(valid["user_geohash"])

        for user_id, group in valid.groupby("user_id", sort=False):
            user_id = str(user_id)
            acc = accumulators[user_id]
            event_count = len(group)
            behavior_counts = group["behavior_type"].value_counts()

            acc.total_events += event_count
            acc.pv_cnt += int(behavior_counts.get("1", 0))
            acc.fav_cnt += int(behavior_counts.get("2", 0))
            acc.cart_cnt += int(behavior_counts.get("3", 0))
            acc.buy_cnt += int(behavior_counts.get("4", 0))
            acc.night_events += int(group["_is_night"].sum())
            acc.weekend_events += int(group["_is_weekend"].sum())
            acc.d12_events += int(group["_is_d12_period"].sum())
            acc.d12_buy_events += int(group["_is_d12_buy"].sum())
            acc.geohash_events += int(group["_has_geohash"].sum())

            dates = group["_date"].unique().tolist()
            acc.active_dates.update(dates)
            acc.last_active_date = _max_date(
                acc.last_active_date,
                str(group["_date"].max()),
            )

            acc.item_ids.update(group["item_id"].unique().tolist())
            acc.category_event_counts.update(
                {
                    str(category): int(count)
                    for category, count in group["item_category"].value_counts().items()
                }
            )

            buys = group.loc[group["behavior_type"].eq("4")]
            if not buys.empty:
                buy_dates = buys["_date"].unique().tolist()
                acc.buy_dates.update(buy_dates)
                acc.last_buy_date = _max_date(
                    acc.last_buy_date,
                    str(buys["_date"].max()),
                )
                acc.buy_categories.update(buys["item_category"].unique().tolist())

        if chunk_number % 10 == 0:
            print(f"Built features from {rows_read:,} rows...")

    if rows_read == 0:
        raise ValueError(f"No data rows were read from {raw_csv}")

    feature_rows: list[dict[str, Any]] = []
    for user_id in sorted(accumulators):
        acc = accumulators[user_id]
        total_events = acc.total_events
        active_days = len(acc.active_dates)
        buy_days = len(acc.buy_dates)
        intent_events = acc.cart_cnt + acc.fav_cnt

        last_active = pd.Timestamp(acc.last_active_date)
        recency_active = int((reference_date - last_active).days)
        recency_buy = (
            int((reference_date - pd.Timestamp(acc.last_buy_date)).days)
            if acc.last_buy_date is not None
            else NO_BUY_RECENCY
        )
        top_category_events = max(acc.category_event_counts.values(), default=0)

        feature_rows.append(
            {
                "user_id": user_id,
                "total_events": total_events,
                "active_days": active_days,
                "avg_daily_events": total_events / active_days if active_days else 0.0,
                "recency_active": recency_active,
                "pv_cnt": acc.pv_cnt,
                "fav_cnt": acc.fav_cnt,
                "cart_cnt": acc.cart_cnt,
                "buy_cnt": acc.buy_cnt,
                "buy_days": buy_days,
                "has_buy": int(acc.buy_cnt > 0),
                "recency_buy": recency_buy,
                "pv_to_buy_rate": acc.buy_cnt / (acc.pv_cnt + 1),
                "cart_fav_ratio": intent_events / total_events if total_events else 0.0,
                "intent_to_buy_rate": acc.buy_cnt / (intent_events + 1),
                "unique_items": len(acc.item_ids),
                "unique_categories": len(acc.category_event_counts),
                "buy_categories": len(acc.buy_categories),
                "top1_cat_ratio": (
                    top_category_events / total_events if total_events else 0.0
                ),
                "night_ratio": acc.night_events / total_events if total_events else 0.0,
                "weekend_ratio": (
                    acc.weekend_events / total_events if total_events else 0.0
                ),
                "d12_event_ratio": acc.d12_events / total_events if total_events else 0.0,
                "d12_buy_ratio": (
                    acc.d12_buy_events / acc.buy_cnt if acc.buy_cnt else 0.0
                ),
                "geohash_ratio": (
                    acc.geohash_events / total_events if total_events else 0.0
                ),
            }
        )

    feature_frame = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
    USER_FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    feature_frame.to_csv(
        USER_FEATURES_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )

    return {
        "raw_rows_read": rows_read,
        "valid_rows_aggregated": rows_aggregated,
        "rows_filtered_for_invalid_fields_or_time": rows_filtered,
        "users_written": len(feature_frame),
        "columns_written": len(feature_frame.columns),
    }


def main() -> None:
    """Build and save the user-level feature table."""
    summary = build_user_features()
    print(f"User features written to: {USER_FEATURES_CSV}")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
