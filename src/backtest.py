"""Walk-forward backtest: for each cutoff, train only on earlier cutoffs."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import (ARTIFACTS_DIR, CUTOFF_DATES, DEFAULT_COST,
                        DEFAULT_MARGIN, DEFAULT_SAVE_RATE)
from src.policy import compare_policies
from src.train import FEATURE_COLS


def main():
    panel = pd.read_parquet(ARTIFACTS_DIR / "panel_dataset.parquet")
    rows = []
    for i, cutoff in enumerate(CUTOFF_DATES[1:], start=1):
        train = panel[panel["cutoff_date"].isin(CUTOFF_DATES[:i])]
        test = panel[panel["cutoff_date"] == cutoff].copy()

        base = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
        base.fit(train[["recency_days"]], train["churn"])
        model = XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=2.0, random_state=42, eval_metric="logloss",
        )
        model.fit(train[FEATURE_COLS].fillna(0), train["churn"])

        p_base = base.predict_proba(test[["recency_days"]])[:, 1]
        test["p_churn"] = model.predict_proba(test[FEATURE_COLS].fillna(0))[:, 1]
        _, _, comp = compare_policies(test, 10, DEFAULT_COST, DEFAULT_MARGIN, DEFAULT_SAVE_RATE)

        row = {"cutoff": cutoff, "customers": len(test),
               "churn_rate": test["churn"].mean()}
        for name, p in [("base", p_base), ("model", test["p_churn"])]:
            row[f"{name}_roc_auc"] = roc_auc_score(test["churn"], p)
            row[f"{name}_pr_auc"] = average_precision_score(test["churn"], p)
            row[f"{name}_brier"] = brier_score_loss(test["churn"], p)
        for letter, profit in zip("ABC", comp["Net Profit ($)"]):
            row[f"profit_{letter}"] = profit
        rows.append(row)

    result = pd.DataFrame(rows).round(4)
    result.to_csv(ARTIFACTS_DIR / "backtest_by_window.csv", index=False)
    print(result.T.to_string())


if __name__ == "__main__":
    main()