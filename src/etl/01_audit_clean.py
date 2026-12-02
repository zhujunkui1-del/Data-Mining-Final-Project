"""Audit the raw Taobao behavior CSV and write a reproducible JSON report.

This first pass is audit-only: it does not modify or filter the source CSV.
The exact-duplicate audit uses a temporary SQLite database so duplicate keys
that fall in different pandas chunks are counted correctly without keeping all
12 million rows in RAM. The temporary database is deleted when the run ends.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLEANING_REPORT_JSON,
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
DUPLICATE_KEY_COLUMNS = ["user_id", "item_id", "behavior_type", "time"]
CHUNK_SIZE = 200_000
CONTRACT_ROW_COUNT = 12_256_906


def _blank_mask(values: pd.Series) -> pd.Series:
    """Return a mask for empty or whitespace-only string values."""
    return values.isna() | values.str.strip().eq("")


def _user_activity_summary(user_event_counts: Counter[str]) -> dict[str, Any]:
    """Summarize event-count skew without publishing user IDs."""
    counts = np.asarray(list(user_event_counts.values()), dtype=np.int64)
    if counts.size == 0:
        return {
            "users_counted": 0,
            "p50_events": None,
            "p90_events": None,
            "p95_events": None,
            "p99_events": None,
            "max_events": None,
            "users_above_p99": 0,
            "top_10_event_counts": [],
        }

    p50, p90, p95, p99 = np.percentile(counts, [50, 90, 95, 99])
    p99_threshold = float(p99)
    top_counts = sorted((int(value) for value in counts), reverse=True)[:10]
    return {
        "users_counted": int(counts.size),
        "p50_events": float(p50),
        "p90_events": float(p90),
        "p95_events": float(p95),
        "p99_events": p99_threshold,
        "max_events": int(counts.max()),
        "users_above_p99": int(np.count_nonzero(counts > p99_threshold)),
        "top_10_event_counts": top_counts,
    }


def _portable_source_reference(raw_csv: Path) -> str:
    """Return a repository-relative path or a filename, never a machine path."""
    try:
        return raw_csv.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return raw_csv.name


def audit_raw_data(
    raw_csv: Path = RAW_USER_CSV,
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, Any]:
    """Read the raw CSV in chunks and return data-quality measurements."""
    raw_csv = Path(raw_csv)
    if not raw_csv.is_file():
        raise FileNotFoundError(
            f"Raw CSV was not found: {raw_csv}. Set RAW_USER_CSV before running."
        )
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    row_count = 0
    invalid_rows_flagged = 0
    missing_counts = Counter({column: 0 for column in EXPECTED_COLUMNS})
    behavior_counts: Counter[str] = Counter()
    invalid_behavior_type_rows = 0
    unparseable_time_rows = 0
    out_of_range_time_rows = 0
    missing_required_rows = 0
    exact_duplicate_rows = 0
    unique_users: set[str] = set()
    unique_items: set[str] = set()
    unique_categories: set[str] = set()
    user_event_counts: Counter[str] = Counter()
    min_time: pd.Timestamp | None = None
    max_time: pd.Timestamp | None = None

    start_time = pd.Timestamp(f"{VALID_DATE_MIN} 00")
    end_time = pd.Timestamp(f"{VALID_DATE_MAX} 23")
    expected_behavior_types = set(VALID_BEHAVIOR_TYPES)
    dtype = {column: "string" for column in EXPECTED_COLUMNS}

    with tempfile.TemporaryDirectory(prefix="taobao_user_audit_") as temp_dir:
        duplicate_db = Path(temp_dir) / "duplicate_keys.sqlite3"
        connection = sqlite3.connect(duplicate_db)
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute(
                """
                CREATE TABLE seen_keys (
                    user_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    behavior_type TEXT NOT NULL,
                    time TEXT NOT NULL,
                    PRIMARY KEY (user_id, item_id, behavior_type, time)
                ) WITHOUT ROWID
                """
            )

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
                row_count += chunk_rows

                blank_masks = {
                    column: _blank_mask(chunk[column])
                    for column in EXPECTED_COLUMNS
                }
                for column, mask in blank_masks.items():
                    missing_counts[column] += int(mask.sum())

                behavior_type = chunk["behavior_type"].str.strip()
                behavior_counts.update(
                    {
                        str(value): int(count)
                        for value, count in behavior_type.value_counts(
                            dropna=False
                        ).items()
                    }
                )
                invalid_behavior_mask = ~behavior_type.isin(
                    expected_behavior_types
                )
                invalid_behavior_type_rows += int(invalid_behavior_mask.sum())

                time_text = chunk["time"].str.strip()
                parsed_time = pd.to_datetime(
                    time_text,
                    format="%Y-%m-%d %H",
                    errors="coerce",
                )
                unparseable_mask = parsed_time.isna()
                out_of_range_mask = parsed_time.notna() & (
                    (parsed_time < start_time) | (parsed_time > end_time)
                )
                unparseable_time_rows += int(unparseable_mask.sum())
                out_of_range_time_rows += int(out_of_range_mask.sum())

                parseable_times = parsed_time.dropna()
                if not parseable_times.empty:
                    chunk_min = parseable_times.min()
                    chunk_max = parseable_times.max()
                    min_time = chunk_min if min_time is None else min(min_time, chunk_min)
                    max_time = chunk_max if max_time is None else max(max_time, chunk_max)

                missing_required_mask = pd.Series(False, index=chunk.index)
                for column in REQUIRED_COLUMNS:
                    missing_required_mask |= blank_masks[column]
                missing_required_rows += int(missing_required_mask.sum())

                invalid_mask = (
                    invalid_behavior_mask
                    | unparseable_mask
                    | out_of_range_mask
                    | missing_required_mask
                )
                invalid_rows_flagged += int(invalid_mask.sum())

                for column, target in (
                    ("user_id", unique_users),
                    ("item_id", unique_items),
                    ("item_category", unique_categories),
                ):
                    target.update(
                        chunk.loc[~blank_masks[column], column].unique().tolist()
                    )

                valid_user_ids = chunk.loc[~blank_masks["user_id"], "user_id"]
                user_event_counts.update(
                    {
                        str(user_id): int(count)
                        for user_id, count in valid_user_ids.value_counts().items()
                    }
                )

                before_inserts = connection.total_changes
                connection.executemany(
                    """
                    INSERT OR IGNORE INTO seen_keys
                    (user_id, item_id, behavior_type, time)
                    VALUES (?, ?, ?, ?)
                    """,
                    chunk[DUPLICATE_KEY_COLUMNS].itertuples(index=False, name=None),
                )
                inserted_keys = connection.total_changes - before_inserts
                exact_duplicate_rows += chunk_rows - inserted_keys

                if chunk_number % 10 == 0:
                    print(f"Audited {row_count:,} rows...")

            connection.commit()
        finally:
            connection.close()

    if row_count == 0:
        raise ValueError(f"No data rows were read from {raw_csv}")

    missing_rates = {
        column: missing / row_count
        for column, missing in missing_counts.items()
    }
    valid_rows = row_count - invalid_rows_flagged
    report: dict[str, Any] = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "audit_only": True,
        "raw_data_modified": False,
        # Keep machine-specific absolute paths out of the shared JSON report.
        "source_file": _portable_source_reference(raw_csv),
        "source_file_path_config": "RAW_USER_CSV environment variable or project default",
        "source_size_bytes": raw_csv.stat().st_size,
        "expected_rows_by_contract": CONTRACT_ROW_COUNT,
        "row_count_matches_contract": row_count == CONTRACT_ROW_COUNT,
        "raw_rows": row_count,
        "valid_rows": valid_rows,
        "valid_rows_note": (
            "Rows passing required-field, behavior-code, and time-range checks; "
            "no rows were removed by this audit-only script."
        ),
        "invalid_rows_flagged": invalid_rows_flagged,
        "invalid_rows_dropped": 0,
        "invalid_behavior_type_rows": invalid_behavior_type_rows,
        "unparseable_time_rows": unparseable_time_rows,
        "out_of_range_time_rows": out_of_range_time_rows,
        "missing_required_rows": missing_required_rows,
        "unique_users": len(unique_users),
        "unique_items": len(unique_items),
        "unique_categories": len(unique_categories),
        "missing_counts": dict(missing_counts),
        "missing_rates": missing_rates,
        "behavior_counts": dict(sorted(behavior_counts.items())),
        "exact_duplicate_rows": exact_duplicate_rows,
        "exact_duplicate_rate": exact_duplicate_rows / row_count,
        "duplicate_key_columns": DUPLICATE_KEY_COLUMNS,
        "time_min": min_time.strftime("%Y-%m-%d %H") if min_time is not None else None,
        "time_max": max_time.strftime("%Y-%m-%d %H") if max_time is not None else None,
        "extreme_user_activity": _user_activity_summary(user_event_counts),
        "duplicate_handling": "Audited only; duplicate rows are retained.",
        "invalid_row_handling": "Flagged only; invalid rows are retained in the raw source.",
    }
    return report


def main() -> None:
    """Run the audit and write the JSON report configured for this project."""
    report = audit_raw_data()
    CLEANING_REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    CLEANING_REPORT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Audit report written to: {CLEANING_REPORT_JSON}")
    print(
        "Rows: "
        f"{report['raw_rows']:,}; unique users: {report['unique_users']:,}; "
        f"flagged rows: {report['invalid_rows_flagged']:,}; "
        f"exact duplicates: {report['exact_duplicate_rows']:,}"
    )


if __name__ == "__main__":
    main()
