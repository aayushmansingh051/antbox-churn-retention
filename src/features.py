import pandas as pd
from src.config import ARTIFACTS_DIR, CUTOFF_DATES, HORIZON_DAYS, LOOKBACK_DAYS


def build_features_for_cutoff(
    tx: pd.DataFrame,
    cutoff_str: str,
    horizon_days: int = HORIZON_DAYS,
    lookback_days: int = LOOKBACK_DAYS,
    include_target: bool = True,
) -> pd.DataFrame:
    """
    Leak-free feature builder for a single cutoff date.
    - Features only see rows where InvoiceDate < cutoff, so later cancellations are excluded.
    - Active rule: at least 1 purchase in the 90 days before the cutoff.
    - Target: churn = 1 if no purchase in [cutoff, cutoff + horizon_days).
    """
    cutoff = pd.Timestamp(cutoff_str)
    lookback_start = cutoff - pd.Timedelta(days=lookback_days)
    horizon_end = cutoff + pd.Timedelta(days=horizon_days)
    last_90_start = cutoff - pd.Timedelta(days=90)

    hist = tx[(tx["InvoiceDate"] >= lookback_start) & (tx["InvoiceDate"] < cutoff)].copy()
    if hist.empty:
        return pd.DataFrame()

    recent_buys = hist[
        (~hist["IsCancelled"])
        & (hist["LineRevenue"] > 0)
        & (hist["InvoiceDate"] >= last_90_start)
    ]
    hist = hist[hist["CustomerID"].isin(recent_buys["CustomerID"].unique())]

    feats = hist.groupby("CustomerID", as_index=False).agg(
        last_purchase=("InvoiceDate", lambda s: s[hist.loc[s.index, "LineRevenue"] > 0].max()),
        first_purchase=("InvoiceDate", lambda s: s[hist.loc[s.index, "LineRevenue"] > 0].min()),
        frequency=("Invoice", lambda s: s[~hist.loc[s.index, "IsCancelled"]].nunique()),
        cancel_count=("Invoice", lambda s: s[hist.loc[s.index, "IsCancelled"]].nunique()),
        monetary_net=("LineRevenue", "sum"),
        monetary_gross=("LineRevenue", lambda s: s[s > 0].sum()),
        unique_products=("StockCode", "nunique"),
        q4_share=("IsQ4", "mean"),
        is_uk=("Country", lambda s: s.mode().iloc[0] == "United Kingdom"),
    )

    # Wholesale flag uses only pre-cutoff history
    threshold = feats["monetary_gross"].quantile(0.99)
    feats["is_wholesale"] = (feats["monetary_gross"] > threshold).astype(int)

    feats["recency_days"] = (cutoff - feats["last_purchase"]).dt.days.astype(float)
    feats["tenure_days"] = (cutoff - feats["first_purchase"]).dt.days.astype(float)
    feats["avg_order_value"] = feats["monetary_gross"] / feats["frequency"].clip(lower=1)
    feats["cancel_rate"] = feats["cancel_count"] / (feats["frequency"] + feats["cancel_count"]).clip(lower=1)
    feats["is_repeat"] = (feats["frequency"] >= 2).astype(int)
    feats["is_uk"] = feats["is_uk"].astype(int)
    feats["cutoff_is_q4"] = int(cutoff.month in [10, 11, 12])

    # Last-90-day net spend (expected spend in Part D)
    last_90 = (
        hist[hist["InvoiceDate"] >= last_90_start]
        .groupby("CustomerID")["LineRevenue"]
        .sum()
        .clip(lower=0)
        .rename("last_90_spend")
    )
    feats = feats.merge(last_90, on="CustomerID", how="left")
    feats["last_90_spend"] = feats["last_90_spend"].fillna(0.0)
    feats["cutoff_date"] = cutoff_str

    if include_target:
        fut = tx[(tx["InvoiceDate"] >= cutoff) & (tx["InvoiceDate"] < horizon_end)]
        fut_pos = fut[~fut["IsCancelled"]].groupby("CustomerID")["LineRevenue"].sum()
        retained_ids = set(fut_pos[fut_pos > 0].index)
        feats["churn"] = (~feats["CustomerID"].isin(retained_ids)).astype(int)
        fut_net = fut.groupby("CustomerID")["LineRevenue"].sum().clip(lower=0).rename("actual_future_spend")
        feats = feats.merge(fut_net, on="CustomerID", how="left")
        feats["actual_future_spend"] = feats["actual_future_spend"].fillna(0.0)

    return feats.drop(columns=["last_purchase", "first_purchase"])


def build_panel_dataset() -> None:
    tx = pd.read_parquet(ARTIFACTS_DIR / "transactions_cleaned.parquet")
    frames = []
    for c in CUTOFF_DATES:
        f = build_features_for_cutoff(tx, c, include_target=True)
        print(f"Cutoff {c}: {len(f)} active customers")
        frames.append(f)
    panel = pd.concat(frames, ignore_index=True)
    panel.to_parquet(ARTIFACTS_DIR / "panel_dataset.parquet", index=False)
    print(f"Saved panel dataset: {len(panel)} customer-cutoff rows.")


if __name__ == "__main__":
    build_panel_dataset()