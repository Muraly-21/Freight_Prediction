from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


# Deterministic 8-city holdout (mirrors the 8 unseen cities in validation.csv)
HELDOUT_CITIES = [
    "Bakersfield",
    "Hartford",
    "Memphis",
    "New York",
    "San Antonio",
    "Toledo",
    "Tulsa",
    "Washington",
]

# 3-fold expanding-window temporal CV (each validation block is 2 months, matching Nov-Dec)
EXPANDING_TEMPORAL_FOLDS = [
    ("Fold 1 (May–Jun)", "2025-05-01", "2025-07-01"),
    ("Fold 2 (Jul–Aug)", "2025-07-01", "2025-09-01"),
    ("Fold 3 (Sep–Oct)", "2025-09-01", "2025-11-01"),
]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Evaluate predictions in original dollar space (posted_rate)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": round(mape, 3)}


def get_primary_temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Primary 2-month forward holdout: Train Jan–Aug, Validate Sep–Oct."""
    dates = pd.to_datetime(df["date"])
    train_df = df.loc[dates < "2025-09-01"].copy()
    val_df = df.loc[dates >= "2025-09-01"].copy()
    return train_df, val_df


def get_spatial_temporal_split(
    df: pd.DataFrame,
    heldout_cities: list[str] = HELDOUT_CITIES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Combined future-time + unseen-city stress test:
      - Training: Jan–Aug excluding any load touching the 8 held-out cities.
      - Validation: Sep–Oct (all loads), returning a boolean mask marking unseen-city loads.
    """
    tr_time, va_time = get_primary_temporal_split(df)
    tr_mask = (~tr_time["pickup"].isin(heldout_cities)) & (~tr_time["delivery"].isin(heldout_cities))
    va_unseen_mask = va_time["pickup"].isin(heldout_cities) | va_time["delivery"].isin(heldout_cities)
    return tr_time.loc[tr_mask].copy(), va_time.copy(), va_unseen_mask


def get_expanding_temporal_folds(df: pd.DataFrame):
    """Yield (fold_name, train_df, val_df) across three 2-month forward windows."""
    dates = pd.to_datetime(df["date"])
    for fold_name, val_start, val_end in EXPANDING_TEMPORAL_FOLDS:
        tr_df = df.loc[dates < val_start].copy()
        va_df = df.loc[(dates >= val_start) & (dates < val_end)].copy()
        yield fold_name, tr_df, va_df