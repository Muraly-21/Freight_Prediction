from __future__ import annotations

import pandas as pd


def clean_features(
    df: pd.DataFrame,
    weight_median: float | None = None,
    global_mi_median: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Apply leak-free feature cleaning discovered during EDA:
      1. Parse date to datetime.
      2. Drop `quote_signal` (unreliable / pure noise in validation).
      3. Fix sign-flipped negative weights via abs(), then impute missing weights.
      4. Impute missing `market_index` via same-day mean (fallback: training median).

    When fitting on training data, leave medians as None so they are computed
    from training only. Pass the returned stats dict when cleaning validation/test data.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    # 1. Remove unreliable / drifted quote_signal
    if "quote_signal" in out.columns:
        out = out.drop(columns=["quote_signal"])

    # 2. Fix negative weights and impute missing values
    out["weight_was_missing"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].abs()
    if weight_median is None:
        weight_median = float(out["weight"].median())
    out["weight"] = out["weight"].fillna(weight_median)

    # 3. Impute missing market_index using same-day average
    if "market_index" in out.columns:
        out["mi_was_missing"] = out["market_index"].isna().astype(int)
        if global_mi_median is None:
            global_mi_median = float(out["market_index"].median())
        daily_mi = out.groupby("date")["market_index"].transform("mean")
        out["market_index"] = out["market_index"].fillna(daily_mi).fillna(global_mi_median)

    stats = {
        "weight_median": weight_median,
        "global_mi_median": global_mi_median,
    }
    return out, stats


def filter_target_outliers(
    train_df: pd.DataFrame,
    min_rpm: float = 1.2,
    max_rpm: float = 4.0,
) -> pd.DataFrame:
    """
    Remove extreme corrupted posted_rate outliers from TRAINING data only.
    Keeps ~98.6% of rows while removing clearly separated <$1.20/mi and >$4.00/mi anomalies.
    """
    rpm = train_df["posted_rate"] / train_df["distance"]
    mask = (rpm >= min_rpm) & (rpm <= max_rpm)
    return train_df.loc[mask].copy()