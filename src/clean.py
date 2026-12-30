import json
import numpy as np
import pandas as pd
from src.config import RAW_EXCEL_PATH, ARTIFACTS_DIR


def load_raw_data(path=RAW_EXCEL_PATH) -> pd.DataFrame:
    """Load both sheets from UCI Online Retail II Excel file."""
    s1 = pd.read_excel(path, sheet_name="Year 2009-2010", engine="openpyxl")
    s2 = pd.read_excel(path, sheet_name="Year 2010-2011", engine="openpyxl")
    df = pd.concat([s1, s2], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    if "Customer ID" in df.columns:
        df = df.rename(columns={"Customer ID": "CustomerID"})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Description"] = df["Description"].astype(str).str.strip()
    df["LineRevenue"] = df["Quantity"] * df["Price"]
    return df


def run_cleaning_pipeline() -> None:
    print("Loading raw Excel sheets (this takes ~30-60s)...")
    df = load_raw_data()

    report = {
        "rows_in": int(len(df)),
        "revenue_in": float(round(df["LineRevenue"].sum(), 2)),
        "steps": [],
    }

    def log_step(name: str, before_df: pd.DataFrame, after_df: pd.DataFrame):
        removed = len(before_df) - len(after_df)
        rev_diff = before_df["LineRevenue"].sum() - after_df["LineRevenue"].sum()
        report["steps"].append({
            "step": name,
            "rows_removed": int(removed),
            "rows_remaining": int(len(after_df)),
            "revenue_removed": float(round(rev_diff, 2)),
            "revenue_remaining": float(round(after_df["LineRevenue"].sum(), 2)),
        })

    # 1. Exact duplicates
    before = df
    df = df.drop_duplicates()
    log_step("remove_exact_duplicates", before, df)

    # 2. Trap 1: Missing Customer IDs
    before = df
    df = df.dropna(subset=["CustomerID"]).copy()
    df["CustomerID"] = df["CustomerID"].astype(int).astype(str)
    log_step("remove_missing_customer_id", before, df)

    # 3. Non-positive Unit Price
    before = df
    df = df[df["Price"] > 0].copy()
    log_step("remove_non_positive_price", before, df)

    # 4. Trap 2: Flag cancellations (kept with timestamps for leak-free backtest)
    df["IsCancelled"] = df["Invoice"].str.startswith("C") | (df["Quantity"] < 0)

    # 5. Trap 4: Resolve multi-country customers (primary = mode country)
    primary_country = (
        df.groupby("CustomerID")["Country"]
        .agg(lambda s: s.mode().iloc[0])
        .rename("PrimaryCountry")
    )
    df = df.merge(primary_country, on="CustomerID", how="left")
    df["IsUK"] = df["PrimaryCountry"] == "United Kingdom"

    # 6. Trap 5: Flag Q4 seasonality (Oct, Nov, Dec)
    df["IsQ4"] = df["InvoiceDate"].dt.month.isin([10, 11, 12])

    # Save cleaned transaction ledger
    df.to_parquet(ARTIFACTS_DIR / "transactions_cleaned.parquet", index=False)

    # Build one-row-per-customer summary table
    cust_summary = (
        df.groupby(["CustomerID", "PrimaryCountry", "IsUK"], as_index=False)
        .agg(
            first_date=("InvoiceDate", "min"),
            last_date=("InvoiceDate", "max"),
            gross_orders=("Invoice", lambda s: s[~s.str.startswith("C")].nunique()),
            cancel_orders=("Invoice", lambda s: s[s.str.startswith("C")].nunique()),
            gross_revenue=("LineRevenue", lambda s: s[s > 0].sum()),
            cancel_revenue=("LineRevenue", lambda s: s[s < 0].sum()),
            net_revenue=("LineRevenue", "sum"),
        )
    )
    cust_summary.to_parquet(ARTIFACTS_DIR / "customer_table.parquet", index=False)

    # Audit & reconciliation totals
    report["rows_out_ledger"] = int(len(df))
    report["revenue_out_ledger"] = float(round(df["LineRevenue"].sum(), 2))
    report["customer_table_net_revenue"] = float(round(cust_summary["net_revenue"].sum(), 2))
    report["reconciled"] = bool(
        np.isclose(report["revenue_out_ledger"], report["customer_table_net_revenue"], atol=0.05)
    )
    report["unique_customers"] = int(len(cust_summary))
    report["cancelled_rows_flagged"] = int(df["IsCancelled"].sum())
    report["cancelled_revenue_flagged"] = float(
        round(df.loc[df["IsCancelled"], "LineRevenue"].sum(), 2)
    )
    report["multi_country_customers"] = int(
        (df.groupby("CustomerID")["Country"].nunique() > 1).sum()
    )
    q4 = df["InvoiceDate"].dt.month.isin([10, 11, 12])
    report["q4_revenue_share"] = round(
        float(df.loc[q4, "LineRevenue"].sum() / df["LineRevenue"].sum()), 3
    )

    with open(ARTIFACTS_DIR / "data_quality_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("Cleaning complete! Reconciled:", report["reconciled"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_cleaning_pipeline()