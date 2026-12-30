import json
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import ARTIFACTS_DIR, CUTOFF_DATES

FEATURE_COLS = [
    "recency_days", "tenure_days", "frequency", "cancel_count", "cancel_rate",
    "monetary_net", "monetary_gross", "avg_order_value", "last_90_spend",
    "unique_products", "q4_share", "is_repeat", "is_uk", "is_wholesale", "cutoff_is_q4",
]


def main():
    panel = pd.read_parquet(ARTIFACTS_DIR / "panel_dataset.parquet")

    train_cutoffs = CUTOFF_DATES[:-1]
    test_cutoff = CUTOFF_DATES[-1]

    train_df = panel[panel["cutoff_date"].isin(train_cutoffs)].copy()
    test_df = panel[panel["cutoff_date"] == test_cutoff].copy()

    X_train, y_train = train_df[FEATURE_COLS].fillna(0), train_df["churn"]
    X_test, y_test = test_df[FEATURE_COLS].fillna(0), test_df["churn"]

    # Baseline: Recency-only Logistic Regression
    baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=0.5, max_iter=500)),
    ])
    baseline.fit(X_train[["recency_days"]], y_train)
    p_base = baseline.predict_proba(X_test[["recency_days"]])[:, 1]

    # Main Model: Regularised XGBoost
    model = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)
    p_xgb = model.predict_proba(X_test)[:, 1]

    metrics = {
        "test_cutoff": test_cutoff,
        "test_customers": int(len(test_df)),
        "test_churn_rate": float(round(y_test.mean(), 4)),
        "baseline_recency": {
            "roc_auc": float(round(roc_auc_score(y_test, p_base), 4)),
            "pr_auc": float(round(average_precision_score(y_test, p_base), 4)),
            "brier": float(round(brier_score_loss(y_test, p_base), 4)),
        },
        "xgboost": {
            "roc_auc": float(round(roc_auc_score(y_test, p_xgb), 4)),
            "pr_auc": float(round(average_precision_score(y_test, p_xgb), 4)),
            "brier": float(round(brier_score_loss(y_test, p_xgb), 4)),
        },
    }
    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for label, probs in [("Baseline (Recency)", p_base), ("XGBoost", p_xgb)]:
        frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10)
        ax.plot(mean_pred, frac_pos, marker="o", label=label)
    ax.set_title(f"Reliability Chart (Out-of-Time Test: {test_cutoff})")
    ax.set_xlabel("Predicted churn probability")
    ax.set_ylabel("Observed churn fraction")
    ax.legend()
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "reliability_chart.png", dpi=150)
    plt.close()

    out = test_df[
        ["CustomerID", "recency_days", "frequency", "last_90_spend",
         "actual_future_spend", "churn", "is_uk", "is_wholesale"]
    ].copy()
    out["p_churn"] = p_xgb
    out["p_base"] = p_base
    out.to_parquet(ARTIFACTS_DIR / "test_predictions.parquet", index=False)

    print("Training complete! Metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()