# Antbox ChurnGuard — Customer Churn & Retention Policy Optimizer

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-Regularised_XGBoost-189AB4)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Leakage_Tests-pytest_passing-2EA44F)](tests/test_leakage.py)

An end-to-end, zero-leakage churn prediction and budget-constrained retention decision system built on the **UCI Online Retail II** dataset (Dec 2009 – Dec 2011). Designed to answer three practical questions for a business owner: *Who is likely to leave? Who is worth spending money to save? And how much net profit does the campaign generate?*

- **Live App:** `https://antbox-churnguard.streamlit.app/`
- **Repository:** `https://github.com/aayushmansingh051/antbox-churn-retention`

---

## Executive Recommendation

> We recommend **Policy C (Expected Value targeting)** at a **10% quarterly budget cap** (`192` customers, `$2,880` spend), which generates an estimated **`+$3,518.93` net profit (`+122.2%` ROI)** on the out-of-time test window (`2011-09-01`) — outperforming simple Recency targeting (`-$1,544.77`) by **`+$5,063.70`**. Targeting customers strictly on churn risk alone (`-$1,179.03`) or inactivity wastes retention spend on low-margin buyers who do not spend enough to cover the `$15` offer cost. The biggest risk is our assumed **25% save rate**, so we recommend running a small randomized holdout test first to measure the true uplift before scaling the full campaign.

---

## Table of Contents

1. [Key Results Summary](#key-results-summary)
2. [Part A — Data Cleaning & Reconciliation](#part-a--data-cleaning--reconciliation)
3. [Part B — Zero-Leakage Chronological Backtest](#part-b--zero-leakage-chronological-backtest)
4. [Part C — Churn Model vs. Baseline](#part-c--churn-model-vs-baseline)
5. [Part D — Budget-Constrained Retention Policies](#part-d--budget-constrained-retention-policies)
6. [Stretch Enhancements](#stretch-enhancements)
7. [Interactive Dashboard Features](#interactive-dashboard-features)
8. [Repository Structure](#repository-structure)
9. [Local Setup & Reproducibility (Windows PowerShell)](#local-setup--reproducibility-windows-powershell)
10. [Limitations & Next Steps](#limitations--next-steps)

---

## Key Results Summary

| Metric / Deliverable | Value (`2011-09-01` Out-of-Time Test Window) |
| :--- | :--- |
| **Cleaned Ledger** | `1,067,371` raw rows → `797,815` valid rows (`$16,289,991.29` net revenue, reconciled) |
| **Test Population** | `1,923` active customers (`31.88%` observed churn rate) |
| **Model (Regularised XGBoost)** | ROC-AUC **`0.771`** · PR-AUC **`0.581`** · Brier **`0.192`** |
| **Baseline (Recency Rule)** | ROC-AUC `0.596` · PR-AUC `0.394` · Brier `0.249` |
| **Best Policy (C · Expected Value)** | **`+$3,518.93`** net profit · **`+122.2%` ROI** (at 10% cap, `$15` cost, `30%` margin, `25%` save rate) |
| **Leakage Audit** | `pytest tests/test_leakage.py` passing (`InvoiceDate < cutoff` strictly enforced) |

---

## Part A — Data Cleaning & Reconciliation

All 5 real-world dataset traps in **UCI Online Retail II** are identified, logged, and reconciled in `artifacts/data_quality_report.json`:

1. **Missing `CustomerID`s:** Dropped transactions without an identifiable customer ID before building customer-level tables.
2. **Cancelled Invoices (`C`-prefixed & negative quantities):** Flagged and separated (`18,390` cancelled records flagged) so refunds and reversals are handled cleanly without corrupting historical purchase counts.
3. **Extreme Wholesale Buyers:** Preserved in the cleaned ledger while flagged (`is_wholesale`) for slice audits so high-volume buyers don't silently skew retail targeting decisions.
4. **Multi-Country Customers:** Identified and tracked (`13` customers appearing across multiple countries) when constructing the single customer-level table.
5. **Strong Q4 Seasonality:** Measured and surfaced (`35.3%` Q4 revenue share) so drift checks explicitly compare Q4 against the rest of the year.

- **Rows In:** `1,067,371`
- **Rows Out (Cleaned Ledger):** `797,815`
- **Net Revenue Out:** `$16,289,991.29`
- **Unique Customers:** `5,939`
- **Reconciliation Check:** `reconciled: true`

---

## Part B — Zero-Leakage Chronological Backtest

- **3 Expanding Chronological Cutoffs:** `2011-03-01`, `2011-06-01`, and `2011-09-01`, each predicting churn strictly in the next 90-day horizon `[cutoff, cutoff + 90 days)`.
- **No Random Splitting:** Earlier cutoffs are used for training; future horizons are held out strictly out-of-time with no overlapping customer horizons across train and test.
- **Late Cancellations Handled:** Pre-cutoff features filter strictly on `InvoiceDate < cutoff` before aggregating, ensuring an order placed before the cutoff and cancelled after it is invisible to the feature builder.
- **Active Customer Definition:** Customers with at least one valid pre-cutoff purchase in the lookback window (excluding cancellation-only or missing-ID records), covering both new 1-order and repeat buyers so retention ROI reflects the full active customer base.
- **Automated Verification:** `pytest tests/test_leakage.py` proves that injecting or mutating post-cutoff orders/cancellations produces zero change in pre-cutoff features.

---

## Part C — Churn Model vs. Baseline

A **regularised XGBoost** classifier (gradient-boosted trees with L1/L2 regularisation) is benchmarked against a simple **Recency rule** (`recency_days`) on the final out-of-time test window (`2011-09-01`, `1,923` customers, `31.88%` churn rate):

| Model | ROC-AUC | PR-AUC (Average Precision) | Brier Score (lower is better) |
| :--- | :---: | :---: | :---: |
| **Baseline (Recency Rule)** | `0.596` | `0.394` | `0.249` |
| **Regularised XGBoost** | **`0.771`** | **`0.581`** | **`0.192`** |
| **Lift vs. Baseline** | **`+0.175`** | **`+0.187`** | **`-0.057`** |

> **Why `0.581` PR-AUC is strong (not random):** Random guessing equals `0.500` for ROC-AUC, but for **PR-AUC** random guessing equals the **churn rate (`0.319`)**. Scoring `0.581` is nearly double random and **`+0.187`** above the Recency baseline.

A full reliability (calibration) chart is saved at `artifacts/reliability_chart.png` and displayed inside the **Model performance** view of the dashboard.

---

## Part D — Budget-Constrained Retention Policies

Using the assignment defaults (**10% customer cap = `192` contacts**, **`$15` offer cost**, **`30%` gross margin**, **`25%` save rate**, and each customer's `last_90_spend` as expected spend):

$$\text{Expected Net Value (EV)} = P(\text{churn}) \times \text{save rate} \times \text{margin} \times \text{expected spend} - \text{cost}$$

| Policy | Ranking Rule | Contacts | Spend | Net Profit | ROI |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A. Heuristic** | Days since last purchase (`recency_days`) | `192` | `$2,880.00` | `-$1,544.77` | `-53.6%` |
| **B. Churn-only** | Predicted `P(churn)` alone | `192` | `$2,880.00` | `-$1,179.03` | `-40.9%` |
| **C. Expected Value** | Rank by EV, target only `EV > 0` up to cap | `192` | `$2,880.00` | **`+$3,518.93`** | **`+122.2%`** |

---

## Stretch Enhancements

Four optional stretch diagnostics are implemented and surfaced in the app:

- **Probability Calibration (Platt Scaling):** Reduces Expected Calibration Error (ECE) from **`0.1081 → 0.0419`** and Brier score from **`0.1833 → 0.1717`**.
- **Bootstrap 95% Confidence Intervals & Break-Even Heatmap:** `1,000` bootstrap resamples for policy profit CIs plus an interactive save-rate × margin break-even heatmap.
- **Distribution Drift Audit:** Population Stability Index (PSI) and Kolmogorov–Smirnov (KS) statistics across chronological windows (`Q2 → Q3`).
- **Slice Audit:** Performance and calibration breakdowns across **wholesale vs. retail**, **single vs. repeat**, and **UK vs. international** customers.

---

## Interactive Dashboard Features

The deployed Streamlit app reads pre-computed artifacts (`artifacts/`) for fast loading on free hosting:

- **Live Campaign Controls (Sidebar):** Sliders for **Customer cap (%)**, **Cost per contact ($)**, **Gross margin (%)**, and **Save rate (%)**.
- **Live Policy Comparison:** Zero-centered diverging bar chart and summary table comparing Policies **A**, **B**, and **C** in real time.
- **Customer Decision Inspector:** Look up any of the `1,923` test-window `CustomerID`s to see their predicted churn risk, expected net value, formula breakdown, and live **Target / Skip** recommendation.
- **Model Performance & Stretch Diagnostics:** Multi-window backtest metrics, reliability curve, calibration ECE, drift (PSI/KS), slice audit, and bootstrap CIs.

---

## Repository Structure

```text
antbox-churn-retention/
├── app/
│   └── streamlit_app.py            # Deployed interactive Streamlit dashboard
├── artifacts/
│   ├── backtest_by_window.csv      # Metrics across all 3 chronological cutoffs
│   ├── data_quality_report.json    # Reconciled row/revenue audit & 5 traps
│   ├── reliability_chart.png       # Out-of-time calibration curve
│   ├── stretch_results.json        # Calibration, drift, slice & bootstrap CIs
│   └── test_predictions.parquet    # Pre-computed 2011-09-01 customer predictions
├── src/
│   ├── clean.py                    # Data cleaning & reconciliation script
│   ├── train.py                    # Chronological backtest & XGBoost training
│   ├── policy.py                   # Policies A, B, and C net value & ROI engine
│   └── stretch.py                  # Calibration, bootstrap CIs, drift & slices
├── tests/
│   └── test_leakage.py             # Unit tests proving zero future leakage
├── requirements.txt                # Python dependencies for Streamlit Cloud
└── README.md
