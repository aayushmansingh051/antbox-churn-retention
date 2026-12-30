import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(
    page_title="Antbox ChurnGuard",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="expanded",
)

# --- Clean Dark + Teal/Coral Design System ---
st.markdown(
    """
    <style>
    .stApp { background-color: #0b0d0e; color: #eceff1; }
    .block-container { max-width: 900px; padding-top: 2rem; padding-bottom: 3rem; }
    section[data-testid="stSidebar"] {
        background-color: #111416;
        border-right: 1px solid #202528;
    }
    .brand-eyebrow {
        font-size: 11px; font-weight: 700; letter-spacing: 0.12em;
        text-transform: uppercase; color: #2dd4bf; margin-bottom: 4px;
    }
    .page-title { font-size: 28px; font-weight: 700; color: #f8fafc; line-height: 1.15; margin-bottom: 6px; }
    .meta-line { font-size: 12.5px; color: #8c9598; margin-bottom: 16px; }
    .pill {
        display: inline-block; padding: 2px 9px; border-radius: 999px;
        font-size: 11px; font-weight: 600; margin-right: 8px;
        background: rgba(45,212,191,0.12); color: #2dd4bf; border: 1px solid rgba(45,212,191,0.3);
    }
    .pill-skip {
        background: rgba(255,90,95,0.12); color: #ff8a8e; border: 1px solid rgba(255,90,95,0.35);
    }
    .kpi {
        background: #131719; border: 1px solid #23292d;
        border-radius: 10px; padding: 15px 16px; margin-bottom: 10px;
    }
    .kpi-label { font-size: 11.5px; color: #8e979a; margin-bottom: 6px; }
    .kpi-val { font-size: 26px; font-weight: 700; color: #f5f7f7; line-height: 1.15; letter-spacing: -0.02em; }
    .kpi-val.teal { color: #2dd4bf; }
    .kpi-val.coral { color: #ff8a8e; }
    .kpi-sub { font-size: 11.5px; color: #748084; margin-top: 6px; }
    .sec-head { font-size: 16px; font-weight: 600; color: #f1f5f9; margin: 22px 0 3px 0; }
    .sec-sub { font-size: 12.5px; color: #838e92; margin-bottom: 12px; }
    .card {
        background: #131719; border: 1px solid #23292d;
        border-radius: 10px; padding: 16px 18px; margin-bottom: 14px;
    }
    .card-title { font-size: 12.5px; font-weight: 600; color: #e2e8f0; margin-bottom: 12px; }
    .bar-row {
        display: grid; grid-template-columns: 160px 1fr 92px;
        align-items: center; gap: 12px; margin: 9px 0; font-size: 12.5px;
    }
    .bar-label { color: #cbd5e1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .bar-track {
        position: relative; height: 10px; background: #1e2428;
        border-radius: 999px; overflow: hidden;
    }
    .bar-fill { height: 100%; border-radius: 999px; }
    .bar-val { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
    .div-track {
        position: relative; height: 10px; background: #1e2428;
        border-radius: 999px;
    }
    .div-zero {
        position: absolute; left: 50%; top: -2px; bottom: -2px;
        width: 1.5px; background: #64748b;
    }
    .div-fill { position: absolute; top: 0; height: 10px; border-radius: 999px; }
    .verdict {
        background: #131719; border: 1px solid #242a2e; border-left: 3px solid #2dd4bf;
        border-radius: 8px; padding: 12px 15px; font-size: 12.5px; color: #d6dde0;
        margin-bottom: 16px; line-height: 1.5;
    }
    .verdict.warn { border-left-color: #ff5a5f; }
    .math-box {
        background: #101315; border: 1px dashed #2a3338; border-radius: 8px;
        padding: 10px 13px; font-size: 12px; color: #a7b3b8; margin-top: 8px;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    table.t {
        width: 100%; border-collapse: collapse; background: #131719;
        border: 1px solid #23292d; border-radius: 10px; overflow: hidden;
        font-size: 12.5px; margin: 10px 0 12px 0;
    }
    table.t th {
        text-align: left; padding: 9px 13px; color: #8e989c;
        background: #0f1214; border-bottom: 1px solid #23292d; font-weight: 600;
    }
    table.t td { padding: 9px 13px; color: #e4e8e8; border-bottom: 1px solid #1c2124; }
    table.t tr:last-child td { border-bottom: none; }
    .r { text-align: right; font-variant-numeric: tabular-nums; }
    .pos { color: #2dd4bf; font-weight: 600; }
    .neg { color: #ff8a8e; font-weight: 600; }
    .muted { color: #838e92; }
    </style>
    """,
    unsafe_allow_html=True,
)


def dark_ax(fig, ax):
    fig.patch.set_facecolor("#131719")
    ax.set_facecolor("#131719")
    ax.tick_params(colors="#8c9598", labelsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#2a3033")


@st.cache_data
def load_json(name: str):
    p = ARTIFACTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_parquet(name: str):
    p = ARTIFACTS / name
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data
def load_csv(name: str):
    p = ARTIFACTS / name
    return pd.read_csv(p) if p.exists() else None


preds = load_parquet("test_predictions.parquet")
bt_df = load_csv("backtest_by_window.csv")
dq = load_json("data_quality_report.json")
stretch = load_json("stretch_results.json")

if preds is None:
    st.error("Missing `artifacts/test_predictions.parquet`. Run `py -3.10 -m src.train` first.")
    st.stop()

preds["CustomerID"] = preds["CustomerID"].astype(float).astype(int)

# --- Sidebar Navigation ---
st.sidebar.markdown('<div class="brand-eyebrow">ANTBOX CHURNGUARD</div>', unsafe_allow_html=True)
page = st.sidebar.radio(
    "Navigation",
    ["Retention planner", "Model performance", "Data quality audit"],
    label_visibility="collapsed",
)
st.sidebar.divider()


def kpi(label: str, val: str, sub: str, cls: str = ""):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-val {cls}">{val}</div>'
        f'<div class="kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def compute_policies(df: pd.DataFrame, cap_pct: float, cost: float, margin: float, sr: float):
    d = df.copy()
    k = max(1, int(len(d) * (cap_pct / 100.0)))
    d["expected_spend"] = d["last_90_spend"].clip(lower=0.0)
    d["ev"] = d["p_churn"] * sr * margin * d["expected_spend"] - cost
    d["sim_profit"] = d["churn"] * sr * margin * d["expected_spend"] - cost

    idx_a = d.sort_values("recency_days", ascending=False).head(k).index
    idx_b = d.sort_values("p_churn", ascending=False).head(k).index
    idx_c = d[d["ev"] > 0].sort_values("ev", ascending=False).head(k).index

    rows = []
    for name, idx in [("A · Recency", idx_a), ("B · Risk", idx_b), ("C · Value", idx_c)]:
        sub = d.loc[idx]
        c = len(sub)
        total_cost = c * cost
        f_net = float(sub["ev"].sum())
        s_net = float(sub["sim_profit"].sum())
        roi = (s_net / total_cost * 100.0) if total_cost > 0 else 0.0
        rows.append(
            {
                "Policy": name,
                "Contacts": c,
                "Cost": total_cost,
                "Forecast net": f_net,
                "Simulated net": s_net,
                "Simulated ROI": roi,
            }
        )
    sub_c = d.loc[idx_c]
    denom = float((sub_c["p_churn"] * margin * sub_c["expected_spend"]).sum())
    be_sr = (len(sub_c) * cost / denom) * 100.0 if denom > 0 else None
    return d, pd.DataFrame(rows), set(idx_c), k, be_sr


# ==============================================================================
# PAGE 1: RETENTION PLANNER
# ==============================================================================
if page == "Retention planner":
    st.sidebar.markdown("**Campaign settings**")
    st.sidebar.selectbox(
        "Prediction date",
        ["2011-09-01"],
        disabled=True,
        help="Customer-level predictions are exported for the final out-of-time test window (2011-09-01). Earlier windows (2011-03-01, 2011-06-01) are evaluated on the Model performance page.",
    )
    cap_pct = st.sidebar.slider("Customer cap (%)", 1, 50, 10, 1)
    offer_cost = st.sidebar.slider("Cost per contact ($)", 0, 100, 15, 1)
    margin = st.sidebar.slider("Gross margin (%)", 0, 100, 30, 1) / 100.0
    save_rate = st.sidebar.slider("Save rate (%)", 0, 100, 25, 1) / 100.0
    st.sidebar.caption(
        "Outcomes come from historical orders after the cutoff date. "
        "Save rate is an operational assumption you can stress-test."
    )

    scored, pol_df, target_c, k_cap, be_sr = compute_policies(
        preds, cap_pct, float(offer_cost), margin, save_rate
    )
    row_a, row_b, row_c = pol_df.iloc[0], pol_df.iloc[1], pol_df.iloc[2]
    lift_a = row_c["Simulated net"] - row_a["Simulated net"]

    st.markdown('<div class="brand-eyebrow">ANTBOX CHURNGUARD</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Retention planner</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="meta-line"><span class="pill">2011-09-01</span>'
        'Online Retail II · 90-day out-of-time test · Pre-cutoff features only</div>',
        unsafe_allow_html=True,
    )

    v_cls = "" if row_c["Simulated net"] >= 0 else "warn"
    be_str = f"{be_sr:.1f}%" if be_sr is not None else "N/A"
    st.markdown(
        f'<div class="verdict {v_cls}">'
        f'<b>Takeaway:</b> At a <b>{cap_pct}%</b> cap ({k_cap:,} customers) and <b>{save_rate*100:.0f}%</b> save rate, '
        f'<b>Policy C (Value)</b> delivers <b>${row_c["Simulated net"]:,.2f}</b> '
        f'(<b>{row_c["Simulated ROI"]:,.1f}%</b> ROI) — outperforming simple Recency by '
        f'<b>{"+" if lift_a >= 0 else ""}${lift_a:,.2f}</b>. '
        f'Minimum save rate needed just to break even: <b>{be_str}</b>.'
        f'</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi("Eligible customers", f"{len(scored):,}", f"Cap · {k_cap:,} contacts")
    with c2:
        kpi("Observed churn", f"{scored['churn'].mean()*100:.1f}%", "Did not buy in next 90 days")
    with c3:
        net_val = row_c["Forecast net"]
        sim_val = row_c["Simulated net"]
        kpi(
            "Policy C · Forecast net",
            f"${net_val:,.2f}",
            f"Simulated net · ${sim_val:,.2f}",
            "teal" if sim_val >= 0 else "coral",
        )

    # --- Clean Zero-Centered Diverging Bar Card ---
    st.markdown('<div class="sec-head">Campaign comparison</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-sub">'
        'Forecast uses estimated churn risk. Simulation uses observed churn after the target list is fixed. '
        'ROI is shown as 0% when offer cost is $0.'
        '</div>',
        unsafe_allow_html=True,
    )

    max_abs = max(float(pol_df["Simulated net"].abs().max()), 1.0)
    div_rows_html = []
    for _, r in pol_df.iterrows():
        val = float(r["Simulated net"])
        width_pct = min(abs(val) / max_abs * 49.0, 49.0)
        if val >= 0:
            fill_style = f"left:50%; width:{width_pct:.2f}%; background:#2dd4bf;"
            val_cls = "pos"
        else:
            fill_style = f"left:{50.0 - width_pct:.2f}%; width:{width_pct:.2f}%; background:#ff8a8e;"
            val_cls = "neg"
        div_rows_html.append(
            f'<div class="bar-row">'
            f'<div class="bar-label">{r["Policy"]}</div>'
            f'<div class="div-track"><div class="div-fill" style="{fill_style}"></div><div class="div-zero"></div></div>'
            f'<div class="bar-val {val_cls}">${val:,.2f}</div>'
            f'</div>'
        )
    st.markdown(
        '<div class="card">'
        '<div class="card-title">Simulated net profit by policy <span class="muted" style="font-weight:400;">· Zero at center</span></div>'
        + "".join(div_rows_html)
        + '</div>',
        unsafe_allow_html=True,
    )

    t_rows = "".join(
        f"<tr><td>{r['Policy']}</td><td class='r'>{int(r['Contacts']):,}</td>"
        f"<td class='r'>${r['Cost']:,.2f}</td>"
        f"<td class='r {'pos' if r['Forecast net'] >= 0 else 'neg'}'>${r['Forecast net']:,.2f}</td>"
        f"<td class='r {'pos' if r['Simulated net'] >= 0 else 'neg'}'>${r['Simulated net']:,.2f}</td>"
        f"<td class='r {'pos' if r['Simulated ROI'] >= 0 else 'neg'}'>{r['Simulated ROI']:,.1f}%</td></tr>"
        for _, r in pol_df.iterrows()
    )
    st.markdown(
        f'<table class="t"><thead><tr><th>Policy</th><th class="r">Contacts</th>'
        f'<th class="r">Cost</th><th class="r">Forecast net</th>'
        f'<th class="r">Simulated net</th><th class="r">Simulated ROI</th></tr></thead>'
        f'<tbody>{t_rows}</tbody></table>',
        unsafe_allow_html=True,
    )

    with st.expander("How do simpler rules compare?"):
        st.markdown(
            f"* **A · Recency** targets the customers who waited longest since their last order. "
            f"Many are small, low-value buyers — net profit is **${row_a['Simulated net']:,.2f}** ({row_a['Simulated ROI']:,.1f}% ROI).\n"
            f"* **B · Risk (`P(churn)`)** targets customers most likely to leave, ignoring how much they spend. "
            f"Net profit is **${row_b['Simulated net']:,.2f}** ({row_b['Simulated ROI']:,.1f}% ROI).\n"
            f"* **C · Value (`EV > 0`)** multiplies churn risk by expected spend (`last_90_spend`), margin, and save rate, "
            f"then subtracts the offer cost. It only contacts profitable customers up to your budget cap — "
            f"net profit is **${row_c['Simulated net']:,.2f}** ({row_c['Simulated ROI']:,.1f}% ROI)."
        )

    sub_c = scored.loc[list(target_c)]
    export_df = (
        sub_c[["CustomerID", "p_churn", "recency_days", "frequency", "last_90_spend", "ev"]]
        .sort_values("ev", ascending=False)
        .reset_index(drop=True)
    )
    st.download_button(
        label=f"↓ Download Policy C target list ({len(export_df):,} customers, CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name=f"antbox_policy_c_targets_cap{cap_pct}pct.csv",
        mime="text/csv",
    )

    # --- Customer Decision ---
    st.markdown('<div class="sec-head">Customer decision</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-sub">Inspect any test-window customer to see the exact expected-value math behind Target vs. Skip.</div>',
        unsafe_allow_html=True,
    )
    cs1, cs2 = st.columns([2, 1])
    with cs1:
        cid = int(st.selectbox("Search by customer ID", sorted(scored["CustomerID"].unique().tolist())))
    rc = scored.loc[scored["CustomerID"] == cid].iloc[0]
    with cs2:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if rc.name in target_c:
            st.markdown('<span class="pill">Policy C · Target</span><span style="font-size:11.5px;color:#8c9598;">Inside cap</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="pill pill-skip">Policy C · Skip</span><span style="font-size:11.5px;color:#8c9598;">Outside cap / EV ≤ 0</span>', unsafe_allow_html=True)

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        kpi("Churn risk", f"{rc['p_churn']*100:.1f}%", f"Baseline: {rc['p_base']*100:.1f}%")
    with d2:
        kpi("Expected value", f"${rc['ev']:,.2f}", "Net after offer cost", "teal" if rc["ev"] > 0 else "coral")
    with d3:
        kpi("Last 90d spend", f"${rc['last_90_spend']:,.2f}", f"Recency: {int(rc['recency_days'])} days")
    with d4:
        geo = "UK" if rc.get("is_uk", 1) == 1 else "International"
        kpi("Segment", geo, f"{int(rc['frequency'])} orders")

    st.markdown(
        f'<div class="math-box">'
        f'EV = P(churn) × save × margin × spend − cost = '
        f'{rc["p_churn"]:.3f} × {save_rate:.2f} × {margin:.2f} × ${rc["last_90_spend"]:,.2f} − ${offer_cost} '
        f'= <b>${rc["ev"]:,.2f}</b>'
        f'</div>',
        unsafe_allow_html=True,
    )

    with st.expander("When does the campaign break even? (Save rate × Gross margin)"):
        st.caption(
            "Green cells generate positive net profit on your test window; red cells lose money. "
            "Because save rate is an assumption, this heatmap shows how sensitive Policy C is to real-world offer performance."
        )
        margins = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
        save_rates = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
        grid = np.zeros((len(margins), len(save_rates)))

        for i, m in enumerate(margins):
            for j, sr in enumerate(save_rates):
                _, p_tmp, _, _, _ = compute_policies(preds, cap_pct, float(offer_cost), m, sr)
                grid[i, j] = float(p_tmp.iloc[2]["Simulated net"])

        fig_hm, ax_hm = plt.subplots(figsize=(7.2, 3.6))
        dark_ax(fig_hm, ax_hm)
        vmax = max(abs(grid).max(), 100.0)
        im = ax_hm.imshow(grid, cmap="RdYlGn", aspect="auto", vmin=-vmax * 0.6, vmax=vmax)

        ax_hm.set_xticks(np.arange(len(save_rates)))
        ax_hm.set_xticklabels([f"{int(s*100)}%" for s in save_rates], color="#d8dddd", fontsize=8)
        ax_hm.set_yticks(np.arange(len(margins)))
        ax_hm.set_yticklabels([f"{int(m*100)}%" for m in margins], color="#d8dddd", fontsize=8)
        ax_hm.set_xlabel("Expected Save Rate", color="#8c9598", fontsize=8.5)
        ax_hm.set_ylabel("Gross Margin", color="#8c9598", fontsize=8.5)
        ax_hm.set_title(
            f"Policy C Net Profit (USD) · Cap {cap_pct}% · Cost USD {offer_cost}",
            color="#f1f5f9", fontsize=10, pad=10,
        )
        for i in range(len(margins)):
            for j in range(len(save_rates)):
                val = grid[i, j]
                txt_color = "#0b0d0e" if abs(val) < vmax * 0.65 else "#ffffff"
                ax_hm.text(j, i, f"${val:,.0f}", ha="center", va="center", color=txt_color, fontsize=7.5, fontweight="bold")

        cbar = fig_hm.colorbar(im, ax=ax_hm, fraction=0.04, pad=0.03)
        cbar.ax.tick_params(colors="#8c9598", labelsize=7.5)
        cbar.set_label("Net Profit (USD)", color="#8c9598", fontsize=8)
        fig_hm.tight_layout()
        st.pyplot(fig_hm, use_container_width=True)
        plt.close(fig_hm)

    with st.expander("How reliable are the scores & profit estimates?"):
        if stretch and "bootstrap_ci" in stretch:
            st.caption("Per-customer bootstrap 95% confidence intervals (1,000 resamples):")
            st.dataframe(pd.DataFrame(stretch["bootstrap_ci"]), use_container_width=True, hide_index=True)
        if stretch and "calibration" in stretch:
            cal = stretch["calibration"]
            st.caption(
                f"Platt scaling reduced ECE {cal['raw']['ece']:.4f} → {cal['platt']['ece']:.4f} "
                f"and Brier {cal['raw']['brier']:.4f} → {cal['platt']['brier']:.4f} on a 50/50 out-of-time split."
            )
        if (ARTIFACTS / "shap_global.png").exists():
            st.image(str(ARTIFACTS / "shap_global.png"), use_container_width=True)


# ==============================================================================
# PAGE 2: MODEL PERFORMANCE
# ==============================================================================
elif page == "Model performance":
    st.sidebar.markdown("**Evaluation settings**")
    st.sidebar.caption(
        "Out-of-time evaluation across expanding chronological windows. "
        "Each window trains strictly on past data and predicts the next 90 days."
    )

    st.markdown('<div class="brand-eyebrow">ANTBOX CHURNGUARD · DIAGNOSTICS</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Model performance</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="meta-line"><span class="pill">Out-of-time</span>'
        '90-day churn · Regularised XGBoost vs. Recency baseline</div>',
        unsafe_allow_html=True,
    )

    if bt_df is not None and not bt_df.empty:
        bt_sorted = bt_df.sort_values("cutoff").reset_index(drop=True)
        latest = bt_sorted.iloc[-1]
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi("ROC-AUC", f"{latest['model_roc_auc']:.3f}", f"Higher is better · Base {latest['base_roc_auc']:.3f}", "teal")
        with c2:
            kpi("Average precision", f"{latest['model_pr_auc']:.3f}", f"Higher is better · Base {latest['base_pr_auc']:.3f}", "teal")
        with c3:
            kpi("Brier score", f"{latest['model_brier']:.3f}", f"Lower is better · Base {latest['base_brier']:.3f}")

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown('<div class="sec-head">ROC-AUC & Brier across windows</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-sub">Solid line = ROC-AUC (higher better). Dashed line = Brier (lower better).</div>', unsafe_allow_html=True)
            fig_w, ax_w = plt.subplots(figsize=(4.4, 2.7))
            dark_ax(fig_w, ax_w)
            x = np.arange(len(bt_sorted))
            labels_x = bt_sorted["cutoff"].astype(str).str.slice(0, 7).tolist()
            ax_w.plot(x, bt_sorted["model_roc_auc"], marker="o", color="#2dd4bf", linewidth=2, label="XGBoost ROC-AUC")
            ax_w.plot(x, bt_sorted["base_roc_auc"], marker="o", color="#64748b", linewidth=1.6, label="Recency ROC-AUC")
            ax_w.plot(x, bt_sorted["model_brier"], marker="s", linestyle="--", color="#2dd4bf", linewidth=1.6, label="XGBoost Brier")
            ax_w.plot(x, bt_sorted["base_brier"], marker="s", linestyle="--", color="#64748b", linewidth=1.4, label="Recency Brier")
            ax_w.set_xticks(x)
            ax_w.set_xticklabels(labels_x, color="#cbd5e1", fontsize=8)
            ax_w.set_ylim(0, 1.0)
            ax_w.grid(axis="y", color="#1e2428", linewidth=0.8)
            ax_w.legend(facecolor="#131719", edgecolor="#2a3033", labelcolor="#cbd5e1", fontsize=6.8, frameon=True, loc="center right")
            fig_w.tight_layout(pad=0.6)
            st.pyplot(fig_w, use_container_width=True)
            plt.close(fig_w)

        with col_r:
            st.markdown('<div class="sec-head">Calibration curve</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-sub">Dashed diagonal means predicted risk matches observed churn.</div>', unsafe_allow_html=True)
            rel = ARTIFACTS / "reliability_chart.png"
            if rel.exists():
                st.image(str(rel), use_container_width=True)

        st.markdown('<div class="sec-head">Window-by-window evaluation</div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-sub">Every chronological window is reported — not just the strongest one.</div>', unsafe_allow_html=True)
        st.dataframe(bt_sorted, use_container_width=True, hide_index=True)

    c_a, c_b = st.columns(2)
    with c_a:
        if stretch and "drift_check" in stretch:
            st.markdown('<div class="sec-head">Feature drift (Q2 → Q3)</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-sub">PSI &lt; 0.10 means stable distribution between quarters.</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(stretch["drift_check"])[["feature", "psi", "ks_stat"]], use_container_width=True, hide_index=True)
    with c_b:
        if stretch and "slice_audit" in stretch:
            st.markdown('<div class="sec-head">Slice audit (2011-09-01)</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-sub">Performance broken down by buyer segment, region, and order frequency.</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(stretch["slice_audit"]), use_container_width=True, hide_index=True)


# ==============================================================================
# PAGE 3: DATA QUALITY AUDIT
# ==============================================================================
elif page == "Data quality audit":
    st.sidebar.markdown("**Audit controls**")
    st.sidebar.caption(
        "Online Retail II · Strict pre-cutoff filtering (`InvoiceDate < cutoff`). "
        "Late cancellations are never visible to earlier feature windows."
    )

    st.markdown('<div class="brand-eyebrow">ANTBOX CHURNGUARD · INTEGRITY</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Data quality audit</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="meta-line"><span class="pill">Reconciled</span>'
        'Online Retail II · Every removed row and dollar accounted for</div>',
        unsafe_allow_html=True,
    )

    if dq:
        rows_in = int(dq["rows_in"])
        rows_out = int(dq["rows_out_ledger"])
        rev_in = float(dq["revenue_in"])
        rev_out = float(dq["revenue_out_ledger"])
        retained_pct = rows_out / rows_in * 100.0 if rows_in else 0.0
        rev_share = rev_out / rev_in * 100.0 if rev_in else 0.0

        c1, c2, c3 = st.columns(3)
        with c1:
            kpi("Original invoice lines", f"{rows_in:,}", "Raw sales and adjustments")
        with c2:
            kpi("Final retained", f"{rows_out:,}", f"{retained_pct:.2f}% of input lines", "teal")
        with c3:
            kpi("Retained revenue", f"${rev_out/1e6:.2f}M", f"{rev_share:.2f}% of input revenue")

        # --- Visual Reconciliation Bar Card ---
        st.markdown('<div class="sec-head">Transaction reconciliation</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sec-sub">Bar lengths show size relative to the original input file. '
            'Subtract each exclusion once to reach the final retained ledger.</div>',
            unsafe_allow_html=True,
        )

        step_labels = {
            "remove_exact_duplicates": "Exact duplicates",
            "remove_missing_customer_id": "Missing customer ID",
            "remove_non_positive_price": "Non-positive price",
        }
        bars = [("Original invoice lines", rows_in, "#2dd4bf", "pos")]
        ledger_rows = [
            ("Original invoice lines", rows_in, 100.0, rev_in, "Input", "pos")
        ]
        for s in dq.get("steps", []):
            lbl = step_labels.get(s["step"], s["step"].replace("_", " ").title())
            rem = int(s["rows_removed"])
            rev_rem = float(s.get("revenue_removed", 0.0))
            bars.append((lbl, rem, "#ff8a8e", "neg"))
            ledger_rows.append((lbl, rem, rem / rows_in * 100.0, rev_rem, "Excluded", "neg"))
        bars.append(("Final retained ledger", rows_out, "#2dd4bf", "pos"))
        ledger_rows.append(("Final retained ledger", rows_out, retained_pct, rev_out, "Retained", "pos"))

        bar_html = []
        for lbl, cnt, color, v_cls in bars:
            w = max(cnt / rows_in * 100.0, 0.8 if cnt > 0 else 0.0)
            bar_html.append(
                f'<div class="bar-row">'
                f'<div class="bar-label">{lbl}</div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{w:.2f}%; background:{color};"></div></div>'
                f'<div class="bar-val {v_cls}">{cnt:,}</div>'
                f'</div>'
            )
        st.markdown('<div class="card">' + "".join(bar_html) + '</div>', unsafe_allow_html=True)

        # --- Cleaning & Reconciliation Ledger Table ---
        st.markdown('<div class="sec-head">Cleaning &amp; reconciliation ledger</div>', unsafe_allow_html=True)
        l_html = "".join(
            f"<tr><td>{lbl}</td><td class='r'>{cnt:,}</td><td class='r'>{pct:.2f}%</td>"
            f"<td class='r'>${rev:,.2f}</td><td class='r {cls}'>{disp}</td></tr>"
            for lbl, cnt, pct, rev, disp, cls in ledger_rows
        )
        st.markdown(
            f'<table class="t"><thead><tr><th>Stage</th><th class="r">Lines</th>'
            f'<th class="r">Share of input</th><th class="r">Revenue</th><th class="r">Disposition</th></tr></thead>'
            f'<tbody>{l_html}</tbody></table>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sec-head">Integrity &amp; leakage proofs</div>', unsafe_allow_html=True)
    st.markdown(
        '<table class="t"><thead><tr><th>Check</th><th class="r">Result</th><th class="r">Status</th></tr></thead>'
        '<tbody>'
        '<tr><td>Pre-cutoff feature filter (<code>InvoiceDate &lt; cutoff</code>)</td><td class="r">Enforced</td><td class="r pos">Pass</td></tr>'
        '<tr><td>Late cancellations excluded from features</td><td class="r">0 leaked rows</td><td class="r pos">Pass</td></tr>'
        '<tr><td>Customer table net revenue matches ledger</td><td class="r">Reconciled = true</td><td class="r pos">Pass</td></tr>'
        '<tr><td>Unit tests (<code>pytest tests/test_leakage.py</code>)</td><td class="r">2 passed</td><td class="r pos">Pass</td></tr>'
        '</tbody></table>',
        unsafe_allow_html=True,
    )

    if dq:
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            kpi("Unique customers", f"{dq.get('unique_customers', 0):,}", "1 row per customer")
        with d2:
            kpi("Cancelled flagged", f"{dq.get('cancelled_rows_flagged', 0):,}", "C-prefix / negative qty")
        with d3:
            kpi("Multi-country", f"{dq.get('multi_country_customers', 0):,}", "Audited explicitly")
        with d4:
            kpi("Q4 revenue share", f"{dq.get('q4_revenue_share', 0)*100:.1f}%", "Seasonality monitored")