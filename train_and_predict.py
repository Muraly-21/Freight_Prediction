from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.cleaning import clean_features, filter_target_outliers
from src.model import FreightRateModel

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def main() -> None:
    print("1. Loading datasets...")
    train_raw = pd.read_csv(DATA_DIR / "train-test.csv")
    val_raw = pd.read_csv(DATA_DIR / "validation.csv")
    template = pd.read_csv(DATA_DIR / "validation-predictions-template.csv")
    dec_inputs = pd.read_csv(DATA_DIR / "december-chart-inputs.csv")

    print("2. Cleaning training & validation data (fit strictly on train)...")
    train_clean, clean_stats = clean_features(train_raw)
    train_clean = filter_target_outliers(train_clean)
    val_clean, _ = clean_features(val_raw, **clean_stats)
    print(f"   Clean train rows: {len(train_clean):,} | Validation rows: {len(val_clean):,}")

    print("3. Training final Hybrid model on 100% of cleaned Jan–Oct data (all 64 cities)...")
    final_model = FreightRateModel(model_type="hybrid", ridge_alpha=5.0, random_state=42)
    final_model.fit(train_clean)

    # --- Deliverable A: validation_predictions.csv ---
    print("4. Generating validation predictions (Nov–Dec 2025)...")
    val_preds = final_model.predict(val_clean)

    pred_map = pd.Series(val_preds, index=val_clean["load_id"])
    submission = template[["load_id"]].copy()
    submission["predicted_rate"] = submission["load_id"].map(pred_map).round(2)

    out_val_path = ROOT / "validation_predictions.csv"
    submission.to_csv(out_val_path, index=False)
    print(f"   Saved {out_val_path.name} ({len(submission):,} rows)")

    # Sanity diagnostics for Nov–Dec predictions
    val_diag = val_clean[["load_id", "date", "pickup", "delivery", "distance", "equipment"]].copy()
    val_diag["predicted_rate"] = val_preds
    val_diag["pred_rpm"] = val_diag["predicted_rate"] / val_diag["distance"]
    val_diag["month"] = pd.to_datetime(val_diag["date"]).dt.month

    train_cities = set(train_raw["pickup"]).union(set(train_raw["delivery"]))
    val_diag["is_unseen_city"] = (~val_diag["pickup"].isin(train_cities)) | (~val_diag["delivery"].isin(train_cities))

    print("\n--- Validation Prediction Sanity Summary ---")
    print(
        f"   Predicted Rate ($): min=${val_diag['predicted_rate'].min():.2f} | "
        f"median=${val_diag['predicted_rate'].median():.2f} | "
        f"mean=${val_diag['predicted_rate'].mean():.2f} | "
        f"max=${val_diag['predicted_rate'].max():.2f}"
    )
    print(
        f"   Predicted $/mi:     min=${val_diag['pred_rpm'].min():.2f} | "
        f"mean=${val_diag['pred_rpm'].mean():.2f} | "
        f"max=${val_diag['pred_rpm'].max():.2f}"
    )
    print("\n   Mean Predicted $/mi by Month (compare Oct actual ~$2.21/mi):")
    print(val_diag.groupby("month")[["predicted_rate", "pred_rpm"]].mean().round(3).to_string())
    print("\n   Mean Predicted $/mi: Seen Cities vs. Unseen Cities:")
    print(val_diag.groupby("is_unseen_city")[["predicted_rate", "pred_rpm"]].mean().round(3).to_string())

    # --- Deliverable B: december_chart_predictions.csv (input for score.py) ---
    print("\n5. Predicting 31 fixed December rows (Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb)...")
    city_coords = (
        pd.concat([
            train_raw[["pickup", "pickup_lat", "pickup_lon"]],
            val_raw[["pickup", "pickup_lat", "pickup_lon"]],
        ])
        .drop_duplicates("pickup")
        .set_index("pickup")
    )

    daily_dec_mi = (
        val_clean.assign(date_dt=pd.to_datetime(val_clean["date"]))
        .groupby("date_dt")["market_index"]
        .mean()
    )

    dec_features = dec_inputs.copy()
    dec_features["date_dt"] = pd.to_datetime(dec_features["date"])
    dec_features["pickup_lat"] = dec_features["pickup"].map(city_coords["pickup_lat"])
    dec_features["pickup_lon"] = dec_features["pickup"].map(city_coords["pickup_lon"])
    dec_features["delivery_lat"] = dec_features["delivery"].map(city_coords["pickup_lat"])
    dec_features["delivery_lon"] = dec_features["delivery"].map(city_coords["pickup_lon"])
    dec_features["market_index"] = dec_features["date_dt"].map(daily_dec_mi)

    assert dec_features[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index"]].notna().all().all(), (
        "Missing coordinates or market_index for December chart inputs!"
    )

    dec_preds = final_model.predict(dec_features)

    # Keep the exact 7 columns and column order required by score.py
    dec_out = dec_inputs[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    dec_out["predicted_rate"] = np.round(dec_preds, 2)

    out_dec_csv = ROOT / "december_chart_predictions.csv"
    dec_out.to_csv(out_dec_csv, index=False)
    print(f"   Saved {out_dec_csv.name} ({len(dec_out)} rows)")
    print(
        f"   Dec market_index range: {dec_features['market_index'].min():.3f} to "
        f"{dec_features['market_index'].max():.3f} (mean {dec_features['market_index'].mean():.3f})"
    )
    print(
        f"   Dec 1: ${dec_out['predicted_rate'].iloc[0]:.2f} -> "
        f"Dec 31: ${dec_out['predicted_rate'].iloc[-1]:.2f} "
        f"(change: {(dec_out['predicted_rate'].iloc[-1] / dec_out['predicted_rate'].iloc[0] - 1) * 100:+.2f}%)"
    )

   

if __name__ == "__main__":
    main()