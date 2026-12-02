"""Project-wide configuration shared across ETL, modeling, and dashboard modules."""

from __future__ import annotations

import os
from pathlib import Path

# Project directory paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# Shared source CSV is tracked with Git LFS; still overridable for local copies.
DEFAULT_RAW_USER_CSV = (
    PROJECT_ROOT
    / "淘宝应用上的用户行为数据"
    / "tianchi_mobile_recommend_train_user.csv"
)
RAW_USER_CSV = Path(os.getenv("RAW_USER_CSV", str(DEFAULT_RAW_USER_CSV)))

# Processed deliverables produced by src/etl/
CLEANING_REPORT_JSON = PROCESSED_DATA_DIR / "cleaning_report.json"
DAILY_STATS_CSV = PROCESSED_DATA_DIR / "daily_stats.csv"
HOURLY_STATS_CSV = PROCESSED_DATA_DIR / "hourly_stats.csv"
FUNNEL_STATS_CSV = PROCESSED_DATA_DIR / "funnel_stats.csv"
USER_FEATURES_CSV = PROCESSED_DATA_DIR / "user_features.csv"

# Dataset time & behavior rules
VALID_DATE_MIN = "2014-11-18"
VALID_DATE_MAX = "2014-12-18"
REFERENCE_DATE = "2014-12-18"
VALID_BEHAVIOR_TYPES = ("1", "2", "3", "4")
D12_PREHEAT_DATE = "2014-12-11"
D12_DAY_DATE = "2014-12-12"
NIGHT_HOURS = (22, 23, 0, 1, 2)
NO_BUY_RECENCY = 32

# Modeling & reproducibility settings
RANDOM_STATE = 42
CANDIDATE_K_RANGE = (2, 3, 4, 5, 6, 7, 8)
DEFAULT_N_CLUSTERS = 5

# Visualization settings
FIGURE_DPI = 300
CJK_FONT_FALLBACK = [
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "Microsoft YaHei",
    "SimHei",
    "PingFang SC",
    "Heiti SC",
    "DejaVu Sans",
]
