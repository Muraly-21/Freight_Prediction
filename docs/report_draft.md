# Freight Rate Prediction — Technical Report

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

**Figure 1**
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

**Figure 2**
![alt text](../figures/02_quote_signal_trap.png)

