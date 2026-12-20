# Spotter AI — Freight Spot-Rate Prediction

End-to-end machine learning pipeline forecasting truckload spot rates (`posted_rate`) for 12,000 out-of-time loads across November–December 2025, including 8 markets unseen during training.

Using a **Hybrid Structural Ridge + Residual LightGBM** architecture, forward temporal validation MAE dropped **40.5%** from the raw LightGBM baseline (`$59.35` → **`$35.34` MAE / `1.504%` MAPE** on Jan–Aug → Sep–Oct).

For the full methodology, data-quality audit, validation strategy, ablation results, and charts (including the `score.py` December forecast), see [`docs/Spotter_Freight_Rate_Report.pdf`](docs/Spotter_Freight_Rate_Report.pdf).

## Repository Structure

* `src/` — Modular pipeline code (`cleaning.py`, `features.py`, `validation.py`, `model.py`)
* `notebooks/` — Exploratory data analysis (`01_data_exploration.ipynb`) and validation/modeling experiments (`02_validation_and_modeling.ipynb`)
* `docs/` — Final technical report (`Spotter_Freight_Rate_Report.pdf`, `.docx`, and `report_draft.md`)
* `figures/` — EDA, validation, ablation, and residual diagnostic charts
* `scorer_results/` — Official December fixed-lane prediction chart (`candidate_december.png`)
* `train_and_predict.py` — Retrains the final Hybrid model on cleaned Jan–Oct data and generates prediction CSVs
* `score.py` — Official validation and December chart generation script
* `build_report.py` — Compiles `docs/report_draft.md` and figures into the final PDF/DOCX report
* `validation_predictions.csv` & `december_chart_predictions.csv` — Final verified prediction outputs

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Place the assessment input files inside a `data/` directory in the repository root:
   * `data/train-test.csv`
   * `data/validation.csv`
   * `data/validation-predictions-template.csv`
   * `data/december-chart-inputs.csv`

## How to Run

1. **Train the final model and generate predictions:**
   ```bash
   python train_and_predict.py
   ```
   Outputs `validation_predictions.csv` (12,000 rows) and `december_chart_predictions.csv` (31 rows).

2. **Validate prediction files and generate the December chart:**
   ```bash
   python score.py --predictions validation_predictions.csv --december-predictions december_chart_predictions.csv --output-dir scorer_results
   ```
   Verifies both CSVs and outputs `scorer_results/candidate_december.png`.
