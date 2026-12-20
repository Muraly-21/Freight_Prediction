from __future__ import annotations

import numpy as np
import pandas as pd


# Feature groups used by our Structural Ridge model and LightGBM models
SPLINE_COLS = ["log_distance", "weight_k", "market_index"]
COORD_COLS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
LINEAR_COLS = [
    "inv_distance",
    "lat_diff",
    "lon_diff",
    "abs_lat_diff",
    "abs_lon_diff",
    "mid_lat",
    "mid_lon",
    "days_since_start",
    "post_oct3_regime",
    "is_quarter_end_month",
    "quarter_end_ramp",
    "quarter_end_ramp_sq",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "flatbed_x_q_ramp",
    "flatbed_x_log_dist",
    "flatbed_x_weight_k",
    "flatbed_x_mi",
    "reefer_x_q_ramp",
    "reefer_x_log_dist",
    "reefer_x_weight_k",
    "reefer_x_mi",
    "weight_was_missing",
    "mi_was_missing",
]
CAT_COLS = ["equipment", "pickup", "delivery"]

# Features for Pure LightGBM
TREE_COLS = [
    "distance",
    "log_distance",
    "inv_distance",
    "weight",
    "weight_k",
    "market_index",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "lat_diff",
    "lon_diff",
    "abs_lat_diff",
    "abs_lon_diff",
    "mid_lat",
    "mid_lon",
    "days_since_start",
    "is_quarter_end_month",
    "quarter_end_ramp",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_flatbed",
    "is_reefer",
    "weight_was_missing",
    "mi_was_missing",
]

# Residual LightGBM excludes `days_since_start` so trees never fight Ridge's time extrapolation
RESID_TREE_COLS = [c for c in TREE_COLS if c != "days_since_start"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-driven, extrapolation-safe features from cleaned load data.
    Works identically on train_test, validation, and december_chart_inputs.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    # Safe defaults if a dataset (like december_chart_inputs) has no missing-flag columns
    if "weight_was_missing" not in out.columns:
        out["weight_was_missing"] = 0
    if "mi_was_missing" not in out.columns:
        out["mi_was_missing"] = 0

    # 1. Non-linear distance decay features
    out["log_distance"] = np.log(out["distance"])
    out["inv_distance"] = 100.0 / out["distance"]

    # 2. Cargo weight scaled to tens of thousands of lbs
    out["weight_k"] = out["weight"] / 10000.0

    # 3. Geographic corridor features (generalize cleanly to unseen cities)
    out["lat_diff"] = out["delivery_lat"] - out["pickup_lat"]
    out["lon_diff"] = out["delivery_lon"] - out["pickup_lon"]
    out["abs_lat_diff"] = out["lat_diff"].abs()
    out["abs_lon_diff"] = out["lon_diff"].abs()
    out["mid_lat"] = 0.5 * (out["pickup_lat"] + out["delivery_lat"])
    out["mid_lon"] = 0.5 * (out["pickup_lon"] + out["delivery_lon"])

    # 4. Extrapolation-safe calendar features (based on Module 3 & 4 discoveries)
    out["days_since_start"] = (out["date"] - pd.Timestamp("2025-01-01")).dt.days / 365.0
    out["post_oct3_regime"] = (out["date"] >= pd.Timestamp("2025-10-03")).astype(float)

    is_q_end = out["date"].dt.month.isin([3, 6, 9, 12]).astype(float)
    month_progress = (out["date"].dt.day - 1) / (out["date"].dt.days_in_month - 1)
    out["is_quarter_end_month"] = is_q_end
    out["quarter_end_ramp"] = is_q_end * month_progress
    out["quarter_end_ramp_sq"] = out["quarter_end_ramp"] ** 2

    # Cyclical day-of-week (Monday=0 .. Sunday=6)
    dow = out["date"].dt.dayofweek
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["is_weekend"] = (dow >= 5).astype(float)

    # 5. Equipment flags & interactions (lets Ridge learn equipment-specific slopes)
    for eq in ["Flatbed", "Reefer"]:
        flag = (out["equipment"] == eq).astype(float)
        slug = eq.lower()
        out[f"is_{slug}"] = flag
        out[f"{slug}_x_q_ramp"] = flag * out["quarter_end_ramp"]
        out[f"{slug}_x_log_dist"] = flag * out["log_distance"]
        out[f"{slug}_x_weight_k"] = flag * out["weight_k"]
        out[f"{slug}_x_mi"] = flag * out["market_index"]

    return out