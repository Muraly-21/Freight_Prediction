from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    PolynomialFeatures,
    SplineTransformer,
    StandardScaler,
)

from src.features import (
    CAT_COLS,
    COORD_COLS,
    LINEAR_COLS,
    RESID_TREE_COLS,
    SPLINE_COLS,
    TREE_COLS,
    add_features,
)

EQUIP_MAP = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
RAW_BASELINE_COLS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "month",
    "day",
    "dow",
    "doy",
    "equip_code",
]


def _make_raw_baseline_features(df: pd.DataFrame) -> pd.DataFrame:
    """Minimal raw features (before feature engineering) for our baseline benchmark."""
    out = df.copy()
    dates = pd.to_datetime(out["date"])
    out["month"] = dates.dt.month
    out["day"] = dates.dt.day
    out["dow"] = dates.dt.dayofweek
    out["doy"] = dates.dt.dayofyear
    out["equip_code"] = out["equipment"].map(EQUIP_MAP).fillna(0).astype(int)
    return out[RAW_BASELINE_COLS]


def _build_structural_ridge(alpha: float = 5.0) -> Pipeline:
    """
    Smooth structural pricing model:
      - Cubic splines (with linear extrapolation) for distance, weight, and market_index
      - Degree-2 polynomial surface over pickup & delivery (lat, lon) for unseen cities
      - Scaled linear terms for yearly drift, quarter-end ramp, day-of-week & interactions
      - Regularized one-hot encoding for equipment + seen cities (unknown cities safely fall back to 0)
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "splines",
                Pipeline(
                    [
                        (
                            "spline",
                            SplineTransformer(
                                n_knots=6,
                                degree=3,
                                include_bias=False,
                                extrapolation="linear",
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                SPLINE_COLS,
            ),
            (
                "coords",
                Pipeline(
                    [
                        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                        ("scale", StandardScaler()),
                    ]
                ),
                COORD_COLS,
            ),
            ("linear", StandardScaler(), LINEAR_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ],
        remainder="drop",
    )
    return Pipeline([("prep", preprocessor), ("ridge", Ridge(alpha=alpha))])


class FreightRateModel:
    """
    Unified wrapper supporting all 5 stages of our Module 4 ablation study:
      1. 'baseline_raw_lgbm'  : Raw features -> LightGBM predicting posted_rate ($)
      2. 'log_rpm_lgbm'       : Raw features -> LightGBM predicting log(rate_per_mile)
      3. 'engineered_lgbm'    : Engineered features -> LightGBM predicting log(rate_per_mile)
      4. 'structural_ridge'   : Engineered features -> Structural Ridge + Splines
      5. 'hybrid'             : Structural Ridge + Residual LightGBM (non-trending leftovers)
    """

    def __init__(self, model_type: str = "hybrid", ridge_alpha: float = 5.0, random_state: int = 42):
        valid = {
            "baseline_raw_lgbm",
            "log_rpm_lgbm",
            "engineered_lgbm",
            "structural_ridge",
            "hybrid",
        }
        if model_type not in valid:
            raise ValueError(f"Unknown model_type '{model_type}'. Choose from {sorted(valid)}")
        self.model_type = model_type
        self.ridge_alpha = ridge_alpha
        self.random_state = random_state
        self.ridge_model = None
        self.lgb_model = None

    def fit(self, train_df: pd.DataFrame) -> "FreightRateModel":
        y_dollar = train_df["posted_rate"].to_numpy(dtype=float)
        y_log_rpm = np.log(train_df["posted_rate"].to_numpy(dtype=float) / train_df["distance"].to_numpy(dtype=float))

        if self.model_type == "baseline_raw_lgbm":
            X = _make_raw_baseline_features(train_df)
            self.lgb_model = lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                random_state=self.random_state,
                verbosity=-1,
            )
            self.lgb_model.fit(X, y_dollar)

        elif self.model_type == "log_rpm_lgbm":
            X = _make_raw_baseline_features(train_df)
            self.lgb_model = lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                random_state=self.random_state,
                verbosity=-1,
            )
            self.lgb_model.fit(X, y_log_rpm)

        elif self.model_type == "engineered_lgbm":
            feat_df = add_features(train_df)
            self.lgb_model = lgb.LGBMRegressor(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=30,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=self.random_state,
                verbosity=-1,
            )
            self.lgb_model.fit(feat_df[TREE_COLS], y_log_rpm)

        elif self.model_type == "structural_ridge":
            feat_df = add_features(train_df)
            self.ridge_model = _build_structural_ridge(alpha=self.ridge_alpha)
            self.ridge_model.fit(feat_df, y_log_rpm)

        elif self.model_type == "hybrid":
            feat_df = add_features(train_df)
            # Stage 1: Structural Ridge learns smooth curves, geography, drift & quarter-end ramp
            self.ridge_model = _build_structural_ridge(alpha=self.ridge_alpha)
            self.ridge_model.fit(feat_df, y_log_rpm)

            # Stage 2: Shallow, regularized LightGBM learns non-linear leftovers (NO time trend feature)
            residuals = y_log_rpm - self.ridge_model.predict(feat_df)
            self.lgb_model = lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.03,
                num_leaves=15,
                min_child_samples=40,
                reg_alpha=1.0,
                reg_lambda=5.0,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=self.random_state,
                verbosity=-1,
            )
            self.lgb_model.fit(feat_df[RESID_TREE_COLS], residuals)

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict posted_rate in dollars."""
        dist = df["distance"].to_numpy(dtype=float)

        if self.model_type == "baseline_raw_lgbm":
            X = _make_raw_baseline_features(df)
            return self.lgb_model.predict(X)

        if self.model_type == "log_rpm_lgbm":
            X = _make_raw_baseline_features(df)
            return np.exp(self.lgb_model.predict(X)) * dist

        feat_df = add_features(df)

        if self.model_type == "engineered_lgbm":
            return np.exp(self.lgb_model.predict(feat_df[TREE_COLS])) * dist

        if self.model_type == "structural_ridge":
            return np.exp(self.ridge_model.predict(feat_df)) * dist

        # Hybrid: Ridge base prediction + LightGBM residual adjustment
        pred_log_rpm = self.ridge_model.predict(feat_df) + self.lgb_model.predict(feat_df[RESID_TREE_COLS])
        return np.exp(pred_log_rpm) * dist