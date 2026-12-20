# Spotter AI Freight Spot-Rate Prediction — Technical Report

## Executive Summary
This report details an end-to-end modeling pipeline forecasting truckload spot rates (`posted_rate`) for 12,000 out-of-time loads across November–December 2025, including 8 geographic markets unseen during training. Exploratory and residual diagnostics uncovered four key traps and pricing mechanisms: (1) `quote_signal` flips sign across months and collapses to noise in validation, so it must be dropped; (2) negative weights are sign-flipped glitches (`abs(weight)`) and missing `market_index` values are best recovered via same-day means; (3) rates follow a smooth US `(lat, lon)` surface, steady upward annual drift, and a repeating ~+4% quarter-end surge (Mar/Jun/Sep → Dec); and (4) a sustained +1.2% market step-up begins on October 3 across all equipment types.

Evaluated on a leak-free forward temporal holdout (Jan–Aug → Sep–Oct), an 8-city unseen-market stress test, and 3-fold expanding-window CV, iterative engineering cut forward MAE by **40.5%**—from **$59.35** (raw LightGBM baseline) to **$35.34 (1.504% MAPE)** using a **Hybrid Structural Ridge + Residual LightGBM** architecture. All 12,000 validation predictions and 31 December lane predictions passed Spotter's official `score.py` verifier cleanly.

## 1. Initial Data Exploration & First Observations

I began by profiling `train_test.csv` (48,000 labeled loads), `validation.csv` (12,000 unlabeled loads), and `december_chart_inputs.csv` (31 fixed-route daily inputs for December 2025) to compare their schemas, time coverage, and feature distributions before writing any modeling code.

| Dataset | Rows | Date Range | Unique Cities | Missing Columns / Values |
| :--- | ---: | :--- | ---: | :--- |
| `train_test.csv` | 48,000 | 2025-01-01 to 2025-10-31 | 64 | `weight` (300), `market_index` (374) |
| `validation.csv` | 12,000 | 2025-11-01 to 2025-12-31 | 72 (+8 unseen) | `weight` (165), `market_index` (249) |
| `december_chart_inputs.csv` | 31 | 2025-12-01 to 2025-12-31 | 2 (Lexington → Fort Wayne) | No lat/lon, `market_index`, or `quote_signal` |

Four immediate questions emerged from this first pass that shaped the rest of the investigation:
1. **Strict temporal boundary:** Validation sits entirely in the two months *after* training (Nov–Dec 2025), so any validation strategy must test forward-in-time generalization rather than random row shuffling.

2. **Unseen geographic markets:** Eight cities in validation (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) never appear in training, meaning models relying purely on city names or lane IDs will struggle on those loads.

3. **Visible data anomalies:** Both datasets contain negative `weight` values (down to -47,500 lb) and missing values in `weight` and `market_index`. Plotting `posted_rate / distance` (Figure 1) also revealed sharp outlier tails below $1.00/mi and up to $14.13/mi, whereas the middle 98% of loads fall smoothly between $1.67/mi and $3.18/mi.

4. **Distribution shift check needed:** `market_index` averages 1.08 in Jan–Oct versus 0.93 in Nov–Dec, and `quote_signal` has noticeably lower variance in validation (std 0.22 vs. 0.29 in training)—flagging both features for deeper inspection next.

![alt text](../figures/01_initial_rate_distributions.png)


## 2. Data Quality Audit & Remediation

Digging into the anomalies flagged during initial exploration uncovered four distinct data-quality issues—each verified quantitatively before writing reusable cleaning logic in `src/cleaning.py`.

| Issue Identified | Evidence in Data | Remediation Applied |
| :--- | :--- | :--- |
| **Corrupted / Drifted `quote_signal`** | Month-by-month correlation with clean RPM flips between `+0.99` (Jan/Feb/Mar/Jun/Sep) and `-0.99` (Apr/May/Jul/Oct), collapses to noise in Aug (`corr = -0.02`, `std = 0.22`), and exhibits the exact same noise distribution (`mean = 2.05, std = 0.22`) across all equipment types in Nov–Dec validation. Absent from `december_chart_inputs.csv`. | **Dropped completely** from all splits to prevent severe leakage/drift failure on validation. |
| **Negative & Missing `weight`** | Negative weights appear in 0.61% of training (292 rows) and 1.21% of validation (145 rows). Taking `abs(weight)` restores the exact positive weight distribution (`median ~31.7k vs 31.5k lb`) and positive RPM correlation (`+0.16 vs +0.19`). Missing in 300 train / 165 val rows. | Applied `weight.abs()`, added a missing indicator, and imputed missing entries using the training median (`31,496 lb`). |
| **Extreme `posted_rate` Outliers** | Rate-per-mile exhibits clean empty gaps below `$1.20/mi` (335 rows, down to `$0.33/mi`) and above `$4.00/mi` (340 rows, up to `$14.13/mi`). | Filtered **training data only** to `$1.20 <= rpm <= $4.00` (retaining 47,325 / 48,000 rows, or 98.59%). |
| **Missing `market_index`** | Missing in 374 train (0.78%) and 249 val (2.08%) rows. Within-day spread is tiny (`std ≈ 0.025`) compared to across-day movement; same-day mean imputation reduces imputation MAE by **7.3×** vs. global mean (`0.0198` vs `0.1441`). | Imputed missing values with the **same-day average `market_index`** (falling back to training median only if an entire day were missing). |

Additional sanity checks confirmed that all 72 unique cities map to consistent `(lat, lon)` coordinates with zero conflicts and that `distance` has no invalid values (short routes are floored at 70.0 miles).

![alt text](../figures/02_quote_signal_trap.png)


## 3. Pricing Drivers & Train/Validation Split Strategy

### 3.1 Core Pricing Drivers Discovered
Exploratory modeling on the cleaned development set revealed five strong structural drivers of rate-per-mile (`posted_rate / distance`), summarized in Figures 3 and 4:
1. **Non-linear distance decay:** Short-haul trips (<150 mi) average ~$2.85–$2.97/mi while long-haul trips (>2,500 mi) taper smoothly down to ~$1.89/mi.
2. **Equipment hierarchy:** Dry Van averages $2.09/mi, Flatbed $2.26/mi, and Reefer $2.36/mi.
3. **Cargo weight S-curve:** Rates climb steadily with weight between 15k and 42k lb before flattening near legal limits.
4. **Smooth geographic pricing surface:** After controlling for distance, equipment, weight, and `market_index`, city premiums vary smoothly across latitude and longitude—highest in Texas/Gulf Coast (+2.4% to +2.8%) and lowest in the Northeast/Great Lakes (-2.8% to -3.7%). This spatial smoothness is crucial for pricing the 8 unseen cities in `validation.csv`.
5. **Upward time drift & repeating quarter-end surges:** Plotting daily residuals after controlling for all non-date features exposed an upward annual drift (~+7.5%/yr) **plus a repeating quarter-end surge** in March, June, and September where rates ramp up by ~+4.1%–4.4% over the month and reset sharply on day 1 of the next quarter (Apr 1: -4.41%, Jul 1: -4.08%, Oct 1: -4.20%). Since December is the end of Q4, capturing this pattern is essential for out-of-time accuracy and the December chart.

![alt text](../figures/03_core_pricing_drivers.png)

![alt text](../figures/04_temporal_drift_and_quarter_surge.png)

### 3.2 Why a Random Train/Test Split Is Invalid
A standard random 80/20 split is severely misleading on this dataset for three reasons:
* **Temporal leakage:** Shuffling rows lets the model interpolate between adjacent dates (e.g., training on Oct 29 and Oct 31 to predict Oct 30), masking the difficulty of forecasting two months ahead.
* **Hides the `quote_signal` trap:** Under a random split, a baseline tree model achieves an artificially low **$33.31 MAE (1.43% MAPE)**—and keeping `quote_signal` appears to *improve* error to **$27.45 MAE (1.16% MAPE)**. On a realistic forward temporal split (Jan–Aug → Sep–Oct), error nearly doubles to **$57.44 MAE (2.40% MAPE)**, and when `quote_signal` degrades to noise (matching Nov–Dec validation), keeping it worsens MAE to **$60.27 (2.53% MAPE)**.
* **Zero exposure to unseen cities:** Random splits place all 64 cities in both train and validation, whereas **12.1% of `validation.csv` loads (1,447 / 12,000)** touch one of the 8 cities absent from training.

### 3.3 Leak-Free Validation Architecture (`src/validation.py`)
To mirror Spotter's exact Nov–Dec test conditions, I evaluate every model and feature change across three complementary leak-free protocols (all cleaning statistics and target outlier filters are fit strictly on training folds only, while metrics—MAE, RMSE, and MAPE—are reported in original dollars on `posted_rate`):
1. **Primary Forward Temporal Holdout:** Train on **Jan–Aug 2025 (37,946 clean loads)** → Validate on **Sep–Oct 2025 (9,379 loads)**. This matches the exact 2-month forecast horizon of Nov–Dec and specifically tests whether the model generalizes the quarter-end surge learned from Q1 (Mar) and Q2 (Jun) to an unseen quarter-end month (Q3 Sep).
2. **Spatial-Temporal Unseen-City Stress Test:** Within the same Jan–Aug → Sep–Oct split, hold out **8 cities** from training (`28,019` train loads across 56 cities) and track metrics separately on **seen-city Sep–Oct loads (6,902)** vs. **unseen-city Sep–Oct loads (2,477)** to verify geographic generalization.
3. **3-Fold Expanding-Window Temporal CV:** Three sequential 2-month forward folds (**May–Jun**, **Jul–Aug**, **Sep–Oct**) to confirm that improvements hold consistently across seasons rather than overfitting one holdout window.


## 4. Iterative Feature Engineering, Model Selection & Residual Diagnostics

### 4.1 Step-by-Step Ablation Study (Primary Temporal Holdout: Jan–Aug → Sep–Oct)
Rather than jumping straight to a single black-box model, I iterated one modeling decision at a time and tracked out-of-time performance on `posted_rate` ($):

| Stage / Model | MAE ($) | RMSE ($) | MAPE (%) | What Changed & Why |
| :--- | ---: | ---: | ---: | :--- |
| 1. Baseline LightGBM (raw `$` target) | $59.35 | $86.10 | 2.524% | Raw features predicting dollar rate directly |
| 2. LightGBM + `log(RPM)` target | $58.01 | $84.57 | 2.411% | Predicting `log(posted_rate / distance)` puts short & long hauls on a consistent percentage scale |
| 3. LightGBM + Engineered Features | $42.04 | $60.43 | 1.786% | Added `log_distance`, `100/distance`, geographic corridor features, `days_since_start`, and `quarter_end_ramp` (−$15.97 MAE) |
| 4. Structural Ridge + Splines | $35.61 | $51.28 | 1.533% | Cubic splines (`distance`, `weight`, `market_index`), 2D `(lat, lon)` polynomial surface, regularized city effects, and linear time extrapolation (−$6.43 MAE vs. pure trees) |
| **5. Hybrid (Ridge + Residual LGBM)** | **$35.34** | **$51.09** | **1.504%** | Shallow regularized LightGBM learns non-linear load leftovers (`days_since_start` excluded so trees never disrupt Ridge's time extrapolation) |

Overall, iterative engineering reduced forward-in-time MAE by **40.5%** (`$59.35 → $35.34`).

### 4.2 Unseen-City & 3-Fold Expanding-Window CV Verification
To confirm the Hybrid architecture generalizes both geographically and across seasons, I stress-tested the top three contenders on the 8 held-out cities and all three expanding-window folds:

| Model | Seen-City MAE ($) | Unseen-City MAE ($) | Fold 1 (May–Jun) | Fold 2 (Jul–Aug) | Fold 3 (Sep–Oct) | Mean 3-Fold CV MAE ($) | Mean CV MAPE (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Engineered LightGBM | $41.66 | $45.89 | $49.71 | $46.89 | $42.04 | $46.21 | 1.956% |
| Structural Ridge + Splines | $35.69 | $40.06 | $36.08 | $37.55 | $35.61 | $36.41 | 1.534% |
| **Hybrid (Ridge + Residual LGBM)** | **$35.34** | **$40.01** | **$35.14** | **$36.69** | **$35.34** | **$35.72** | **1.509%** |

The **Hybrid model** ranked first on every single test—cutting unseen-city error by **$5.88/load** over pure LightGBM and winning all three expanding-window folds.

*(Insert Figure: `figures/05_model_comparison_sep_oct.png`)*

### 4.3 Error Diagnostics & October 3 Regime Shift Discovery
Inspecting the daily Sep–Oct tracking curve (Figure 5) and plotting daily residuals across all 10 months (Figure 6) revealed a final subtle finding:
* Throughout **September**, Hybrid tracked actual daily rates with **0.00% average bias** (`$2.2007` actual vs. `$2.1997` predicted), accurately capturing both the Q3 end-of-month ramp and the Oct 1 reset.
* Beginning **October 3**, actual rates stepped up uniformly by **~+1.2%** across all three equipment types (`Dry Van`, `Flatbed`, `Reefer`), distances, and weights, and remained elevated through October 31.
* Retraining on full Jan–Oct without modeling this break still left a **+0.63% under-prediction** on Oct 3–31 and distorted the annual drift slope. Adding a clean structural-break indicator (`post_oct3_regime = date >= 2025-10-03`) leaves Jan–Aug validation completely untouched while allowing the final Jan–Oct model to transition seamlessly into Nov–Dec.

![alt text](../figures/06_october_regime_shift.png)


## 5. Final Predictions, December Behavior & Next Steps

### 5.1 Final Model Training & Official `score.py` Verification
With the Hybrid architecture locked in, the final model was retrained on 100% of cleaned Jan–Oct 2025 data (`47,325` loads across all 64 training cities) using `train_and_predict.py`, generating `validation_predictions.csv` (12,000 loads) and `december_chart_predictions.csv` (31 fixed December days). Both files passed `score.py` with zero errors.

### 5.2 Out-of-Sample Sanity Diagnostics (Nov–Dec 2025)
* **Realistic distribution:** Predicted rates span **$196.76 to $7,160.91** (median **$2,088.22**, mean **$2,412.72**), corresponding to **$1.71–$3.76/mi** (mean **$2.24/mi**), with zero NaNs, negatives, or runaway outliers.
* **Seamless Oct → Nov transition & Q4 surge:** November averages **$2.207/mi** (`$2,382.68`), matching October's actual level (`~$2.21/mi`) cleanly thanks to `post_oct3_regime`, before December climbs to **$2.268/mi** (`$2,441.16`) during the Q4 end-of-quarter surge.
* **Strong unseen-city stability:** The 1,447 validation loads touching the 8 brand-new cities average **$2.251/mi** (`$2,440.33`), closely aligned with seen-city loads at **$2.237/mi** (`$2,408.93`).

### 5.3 Fixed December Lane Trajectory (`candidate_december.png`)
On Spotter's fixed test lane (*Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb*), predicted rates climb **+4.95%** across December—from **$838.20** on Dec 1 to **$879.68** on Dec 31—capturing both the recurring Q4 quarter-end ramp and realistic weekly mid-week peaks vs. weekend troughs driven by cyclical day-of-week effects and December's daily `market_index`.

![alt text](../scorer_results/candidate_december.png)

### 5.4 Limitations & Production Next Steps
* **Macro regime monitoring:** Structural breaks like the October 3 (+1.2%) step-up cannot be anticipated before they occur; in production, a rolling 7-day residual monitor should trigger automated recalibration or exponentially weighted recent-window refits.
* **Holiday & external signals:** Incorporating explicit US federal holiday calendars (Thanksgiving, Christmas week), regional diesel fuel indices, and load-to-truck ratio feeds would further tighten Q4 forecast intervals.
* **Prediction intervals:** Wrapping the Hybrid point forecast with conformalized quantile residuals would provide dispatchers with calibrated dollar confidence bands per quote.