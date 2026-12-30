import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import ARTIFACTS_DIR

FEATURE_COLS = [
    "recency_days",
    "frequency",
    "cancel_count",
    "monetary_net",
    "monetary_gross",
    "unique_products",
    "q4_share",
    "is_uk",
    "is_wholesale",
    "tenure_days",
    "avg_order_value",
    "cancel_rate",
    "is_repeat",
    "cutoff_is_q4",
    "last_90_spend",
]


def run_spend_model(panel: pd.DataFrame) -> dict:
    """Quantile regression on log1p(actual_future_spend) for retained customers (churn == 0)."""
    cutoffs = sorted(panel["cutoff_date"].unique())
    test_cutoff = cutoffs[-1]
    feats = [c for c in FEATURE_COLS if c in panel.columns]

    train_df = panel[(panel["cutoff_date"] < test_cutoff) & (panel["churn"] == 0)].copy()
    test_df = panel[(panel["cutoff_date"] == test_cutoff) & (panel["churn"] == 0)].copy()

    X_train = train_df[feats].fillna(0)
    y_train = np.log1p(np.clip(train_df["actual_future_spend"].values, 0, None))
    X_test = test_df[feats].fillna(0)
    y_test = np.clip(test_df["actual_future_spend"].values, 0, None)

    preds_q = {}
    for q in [0.10, 0.50, 0.90]:
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_depth=4, random_state=42
        )
        model.fit(X_train, y_train)
        preds_q[q] = np.expm1(np.clip(model.predict(X_test), 0, 12))

    p10, p50, p90 = preds_q[0.10], preds_q[0.50], preds_q[0.90]
    coverage_80 = float(((y_test >= p10) & (y_test <= p90)).mean())
    mae_median = float(np.mean(np.abs(y_test - p50)))

    out_df = test_df[["CustomerID", "actual_future_spend", "is_wholesale"]].copy()
    out_df["pred_spend_p10"] = np.round(p10, 2)
    out_df["pred_spend_p50"] = np.round(p50, 2)
    out_df["pred_spend_p90"] = np.round(p90, 2)
    out_df.to_parquet(ARTIFACTS_DIR / "spend_predictions.parquet", index=False)

    return {
        "test_cutoff": str(test_cutoff)[:10],
        "retained_test_customers": int(len(test_df)),
        "mae_median_usd": round(mae_median, 2),
        "pi_80_coverage_pct": round(coverage_80 * 100, 1),
    }


def run_shap_analysis(panel: pd.DataFrame) -> dict:
    """Fit regularised XGBoost on pre-test windows and compute global + per-customer SHAP."""
    cutoffs = sorted(panel["cutoff_date"].unique())
    test_cutoff = cutoffs[-1]
    feats = [c for c in FEATURE_COLS if c in panel.columns]

    train_df = panel[panel["cutoff_date"] < test_cutoff].copy()
    test_df = panel[panel["cutoff_date"] == test_cutoff].copy()

    X_train = train_df[feats].fillna(0)
    y_train = train_df["churn"].values
    X_test = test_df[feats].fillna(0)

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Global SHAP summary plot
    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X_test, show=False, max_display=10)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "shap_global.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Global mean |SHAP| ranking
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_features = sorted(
        [{"feature": f, "mean_abs_shap": round(float(v), 4)} for f, v in zip(feats, mean_abs)],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    # Per-customer SHAP breakdown for the first test customer (e.g., 12347)
    idx = 0
    cid = int(test_df["CustomerID"].iloc[idx])
    cust_shap = sorted(
        [
            {
                "feature": f,
                "value": round(float(X_test[f].iloc[idx]), 2),
                "shap": round(float(shap_values[idx, j]), 4),
            }
            for j, f in enumerate(feats)
        ],
        key=lambda x: abs(x["shap"]),
        reverse=True,
    )[:5]

    return {
        "top_global_features": top_features[:8],
        "sample_customer_id": cid,
        "sample_customer_top_drivers": cust_shap,
    }


def main() -> None:
    panel = pd.read_parquet(ARTIFACTS_DIR / "panel_dataset.parquet")
    spend_res = run_spend_model(panel)
    shap_res = run_shap_analysis(panel)

    out = {"spend_model": spend_res, "shap": shap_res}
    (ARTIFACTS_DIR / "stretch_extra_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    print("\n=== EXTRA STRETCH RESULTS SAVED ===")
    print("\n1. Retained Spend Model (log1p quantile regression):")
    print(json.dumps(spend_res, indent=2))
    print("\n2. SHAP Global & Sample Customer:")
    print(json.dumps(shap_res, indent=2))
    print("\nSaved artifacts/spend_predictions.parquet and artifacts/shap_global.png")


if __name__ == "__main__":
    main()