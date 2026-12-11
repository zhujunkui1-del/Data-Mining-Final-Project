"""Shared behavior-mix feature construction for fitting and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd


BEHAVIOR_MIX_FEATURES = [
    "fav_share",
    "cart_share",
    "buy_share",
    "active_day_share",
    "buy_days_per_active_day",
    "recency_active_share",
    "recency_buy_share",
    "unique_items_log1p",
    "unique_categories_log1p",
    "buy_categories_log1p",
    "top1_cat_ratio",
    "night_ratio",
    "weekend_ratio",
    "d12_event_ratio",
    "d12_buy_ratio",
    "geohash_ratio",
]


def build_behavior_mix_features(user_features: pd.DataFrame) -> pd.DataFrame:
    """Build the 16 behavior-mix features in the fitted model's input order."""
    total_events = user_features["total_events"].clip(lower=1)
    active_days = user_features["active_days"].clip(lower=1)
    features = pd.DataFrame(
        {
            "fav_share": user_features["fav_cnt"] / total_events,
            "cart_share": user_features["cart_cnt"] / total_events,
            "buy_share": user_features["buy_cnt"] / total_events,
            "active_day_share": user_features["active_days"] / 31.0,
            "buy_days_per_active_day": user_features["buy_days"] / active_days,
            "recency_active_share": user_features["recency_active"] / 30.0,
            "recency_buy_share": user_features["recency_buy"] / 32.0,
            "unique_items_log1p": np.log1p(user_features["unique_items"]),
            "unique_categories_log1p": np.log1p(
                user_features["unique_categories"]
            ),
            "buy_categories_log1p": np.log1p(user_features["buy_categories"]),
            "top1_cat_ratio": user_features["top1_cat_ratio"],
            "night_ratio": user_features["night_ratio"],
            "weekend_ratio": user_features["weekend_ratio"],
            "d12_event_ratio": user_features["d12_event_ratio"],
            "d12_buy_ratio": user_features["d12_buy_ratio"],
            "geohash_ratio": user_features["geohash_ratio"],
        },
        index=user_features.index,
    )
    return features[BEHAVIOR_MIX_FEATURES].apply(pd.to_numeric, errors="coerce")
