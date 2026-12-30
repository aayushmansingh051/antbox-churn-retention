import pandas as pd


def compute_expected_value(
    df: pd.DataFrame,
    offer_cost: float,
    margin: float,
    save_rate: float,
) -> pd.DataFrame:
    out = df.copy()
    out["expected_spend"] = out["last_90_spend"].clip(lower=0.0)
    out["ev"] = (out["p_churn"] * save_rate * margin * out["expected_spend"]) - offer_cost
    return out


def evaluate_subset(
    sub_df: pd.DataFrame,
    offer_cost: float,
    margin: float,
    save_rate: float,
) -> dict:
    targeted = len(sub_df)
    total_cost = targeted * offer_cost
    saved_value = (sub_df["churn"] * save_rate * margin * sub_df["expected_spend"]).sum()
    net_profit = saved_value - total_cost
    roi = (net_profit / total_cost * 100.0) if total_cost > 0 else 0.0
    return {
        "Targeted": int(targeted),
        "Spend ($)": round(float(total_cost), 2),
        "Net Profit ($)": round(float(net_profit), 2),
        "ROI (%)": round(float(roi), 1),
    }


def compare_policies(
    df: pd.DataFrame,
    budget_pct: float,
    offer_cost: float,
    margin: float,
    save_rate: float,
):
    scored = compute_expected_value(df, offer_cost, margin, save_rate)
    max_targets = max(1, int(len(scored) * (budget_pct / 100.0)))

    pol_a = evaluate_subset(
        scored.sort_values("recency_days", ascending=False).head(max_targets),
        offer_cost, margin, save_rate,
    )
    pol_b = evaluate_subset(
        scored.sort_values("p_churn", ascending=False).head(max_targets),
        offer_cost, margin, save_rate,
    )
    pol_c_candidates = scored[scored["ev"] > 0].sort_values("ev", ascending=False).head(max_targets)
    pol_c = evaluate_subset(pol_c_candidates, offer_cost, margin, save_rate)

    comp = pd.DataFrame([
        {"Policy": "A. Heuristic (Recency)", **pol_a},
        {"Policy": "B. Churn-only (P(churn))", **pol_b},
        {"Policy": "C. Expected Value (EV > 0)", **pol_c},
    ])
    return scored, pol_c_candidates, comp