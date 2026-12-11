"""Build daily, hourly, and behavior-funnel summary tables from the raw CSV.

The input is read in chunks. Event counts preserve repeated log rows; UV counts
use distinct user IDs. The funnel is a same-period co-occurrence summary, not a
time-ordered or causal conversion path because the source time is hour-level.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DAILY_STATS_CSV,
    D12_DAY_DATE,
    D12_PREHEAT_DATE,
    FUNNEL_STATS_CSV,
    HOURLY_STATS_CSV,
    RAW_USER_CSV,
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
CHUNK_SIZE = 200_000
BEHAVIOR_TO_DAILY_COLUMN = {
    "1": "pv_cnt",
    "2": "fav_cnt",
    "3": "cart_cnt",
    "4": "buy_cnt",
}
PERIOD_ORDER = ["overall", "normal", "d12_preheat", "d12_day"]
FUNNEL_STEP_ORDER = ["pv", "cart_or_fav", "cart", "fav", "buy"]


def _blank_mask(values: pd.Series) -> pd.Series:
    """Return a mask for empty or whitespace-only string values."""
    return values.isna() | values.str.strip().eq("")


def _increment_users(target: set[str], values: pd.Series) -> None:
    """Add unique non-empty user IDs from one group to a UV set."""
    target.update(values.dropna().unique().tolist())


def build_macro_stats(
    raw_csv: Path = RAW_USER_CSV,
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, Any]:
    """Aggregate valid source events into the three contracted CSV outputs."""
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
    dtype = {column: "string" for column in EXPECTED_COLUMNS}

    total_rows = 0
    valid_rows = 0
    filtered_rows = 0
    daily_events: Counter[tuple[str, str]] = Counter()
    daily_active_users: dict[str, set[str]] = defaultdict(set)
    daily_pv_users: dict[str, set[str]] = defaultdict(set)
    daily_buy_users: dict[str, set[str]] = defaultdict(set)
    hourly_events: Counter[tuple[int, str]] = Counter()
    hourly_active_users: dict[int, set[str]] = defaultdict(set)
    funnel_events: Counter[tuple[str, str]] = Counter()
    funnel_users: dict[tuple[str, str], set[str]] = defaultdict(set)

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

        chunk_rows = len(chunk)
        total_rows += chunk_rows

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
        filtered_rows += int((~valid_mask).sum())
        valid = chunk.loc[valid_mask].copy()
        if valid.empty:
            continue

        valid_rows += len(valid)
        valid["behavior_type"] = behavior_type.loc[valid_mask]
        valid["_date"] = parsed_time.loc[valid_mask].dt.strftime("%Y-%m-%d")
        valid["_hour"] = parsed_time.loc[valid_mask].dt.hour.astype("int8")

        for (date, behavior), count in valid.groupby(
            ["_date", "behavior_type"], sort=False
        ).size().items():
            daily_events[(str(date), str(behavior))] += int(count)

        for date, group in valid.groupby("_date", sort=False):
            day = str(date)
            _increment_users(daily_active_users[day], group["user_id"])
            _increment_users(
                daily_pv_users[day],
                group.loc[group["behavior_type"].eq("1"), "user_id"],
            )
            _increment_users(
                daily_buy_users[day],
                group.loc[group["behavior_type"].eq("4"), "user_id"],
            )

        for (hour, behavior), count in valid.groupby(
            ["_hour", "behavior_type"], sort=False
        ).size().items():
            hourly_events[(int(hour), str(behavior))] += int(count)
        for hour, group in valid.groupby("_hour", sort=False):
            _increment_users(hourly_active_users[int(hour)], group["user_id"])

        d12_preheat = valid[valid["_date"].eq(D12_PREHEAT_DATE)]
        d12_day = valid[valid["_date"].eq(D12_DAY_DATE)]
        normal = valid[
            ~valid["_date"].isin([D12_PREHEAT_DATE, D12_DAY_DATE])
        ]
        period_frames = {
            "overall": valid,
            "normal": normal,
            "d12_preheat": d12_preheat,
            "d12_day": d12_day,
        }

        for period, frame in period_frames.items():
            if frame.empty:
                continue
            counts = frame["behavior_type"].value_counts()
            funnel_events[(period, "pv")] += int(counts.get("1", 0))
            funnel_events[(period, "fav")] += int(counts.get("2", 0))
            funnel_events[(period, "cart")] += int(counts.get("3", 0))
            funnel_events[(period, "buy")] += int(counts.get("4", 0))
            funnel_events[(period, "cart_or_fav")] += int(
                counts.get("2", 0) + counts.get("3", 0)
            )

            for step, behavior in (
                ("pv", "1"),
                ("fav", "2"),
                ("cart", "3"),
                ("buy", "4"),
            ):
                users = frame.loc[
                    frame["behavior_type"].eq(behavior), "user_id"
                ]
                _increment_users(funnel_users[(period, step)], users)

            cart_or_fav_users = frame.loc[
                frame["behavior_type"].isin(["2", "3"]), "user_id"
            ]
            _increment_users(
                funnel_users[(period, "cart_or_fav")], cart_or_fav_users
            )

        if chunk_number % 10 == 0:
            print(f"Aggregated {total_rows:,} rows...")

    if total_rows == 0:
        raise ValueError(f"No data rows were read from {raw_csv}")

    daily_rows: list[dict[str, Any]] = []
    for timestamp in pd.date_range(VALID_DATE_MIN, VALID_DATE_MAX, freq="D"):
        date = timestamp.strftime("%Y-%m-%d")
        row: dict[str, Any] = {"date": date}
        for behavior, column in BEHAVIOR_TO_DAILY_COLUMN.items():
            row[column] = daily_events[(date, behavior)]
        row["total_events"] = sum(
            row[column] for column in BEHAVIOR_TO_DAILY_COLUMN.values()
        )
        row["active_uv"] = len(daily_active_users[date])
        row["buy_uv"] = len(daily_buy_users[date])
        pv_uv = len(daily_pv_users[date])
        row["pv_to_buy_rate"] = row["buy_uv"] / pv_uv if pv_uv else 0.0
        daily_rows.append(row)

    hourly_rows: list[dict[str, Any]] = []
    for hour in range(24):
        row = {"hour": hour}
        for behavior, column in BEHAVIOR_TO_DAILY_COLUMN.items():
            row[column] = hourly_events[(hour, behavior)]
        row["total_events"] = sum(
            row[column] for column in BEHAVIOR_TO_DAILY_COLUMN.values()
        )
        row["active_uv"] = len(hourly_active_users[hour])
        hourly_rows.append(row)

    funnel_rows: list[dict[str, Any]] = []
    for period in PERIOD_ORDER:
        pv_user_count = len(funnel_users[(period, "pv")])
        for step in FUNNEL_STEP_ORDER:
            user_count = len(funnel_users[(period, step)])
            funnel_rows.append(
                {
                    "period": period,
                    "step": step,
                    "count": funnel_events[(period, step)],
                    "user_cnt": user_count,
                    "rate_from_pv": (
                        user_count / pv_user_count if pv_user_count else 0.0
                    ),
                }
            )

    DAILY_STATS_CSV.parent.mkdir(parents=True, exist_ok=True)
    HOURLY_STATS_CSV.parent.mkdir(parents=True, exist_ok=True)
    FUNNEL_STATS_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(daily_rows).to_csv(
        DAILY_STATS_CSV, index=False, encoding="utf-8"
    )
    pd.DataFrame(hourly_rows).to_csv(
        HOURLY_STATS_CSV, index=False, encoding="utf-8"
    )
    pd.DataFrame(funnel_rows).to_csv(
        FUNNEL_STATS_CSV, index=False, encoding="utf-8"
    )

    return {
        "raw_rows_read": total_rows,
        "valid_rows_aggregated": valid_rows,
        "rows_filtered_for_invalid_fields_or_time": filtered_rows,
        "daily_rows_written": len(daily_rows),
        "hourly_rows_written": len(hourly_rows),
        "funnel_rows_written": len(funnel_rows),
    }


def main() -> None:
    """Build and save the three contracted macro-statistics tables."""
    summary = build_macro_stats()
    print("Macro statistics written:")
    print(f"  {DAILY_STATS_CSV}")
    print(f"  {HOURLY_STATS_CSV}")
    print(f"  {FUNNEL_STATS_CSV}")
    print(json_summary(summary))


def json_summary(summary: dict[str, Any]) -> str:
    """Format the run summary as readable JSON for the console."""
    import json

    return json.dumps(summary, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
