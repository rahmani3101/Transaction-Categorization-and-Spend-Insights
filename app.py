import io
import re
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from datetime import datetime, timezone

MODEL_PATH = "models/pipeline_v2_300k.joblib"                 
RISK_MODEL_PATH = "models/risk_anomaly_pipeline_v1.joblib"    
AMOUNT_BINS = None  

# Canonical columns expected downstream
REQUIRED_CANON = ["timestamp", "merchant", "amount"]
OPTIONAL_CANON = ["city", "state", "category"]

# Alias map (normalized: lowercase, remove non-alphanum). Extend as needed.

ALIASES = {
    "timestamp": {
        "transdatetranstime","transactiontime","transactiondatetime",
        "datetime","date","time","timestamp","transtime","transdatetime",
        "transdate","transtimestamp"
    },
    "merchant": {
        "merchant","merchantname","vendor","payee","description","narration",
        "merchantdesc","merchantdescription","merchanttext","merchant_details",
        "merchant_name"
    },
    "amount": {
        "amount","amt","amnt","transactionamount","txnamount","value",
        "debit","credit","amountinr","amtinr","totalamount","amount_rs",
        "amountinrs","txn_amt","amountrs"
    },
    "city": {"city","merchantcity","billingcity","txncity"},
    "state": {"state","merchantstate","region","province","txnstate"},
    "category": {"category","label","class","txncategory","merchantcategory"},
}

# ---------------- Utilities: schema detection ----------------
def _normalize_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())

def guess_schema_columns(df: pd.DataFrame):
    """
    Return mapping canonical -> original column name in df (or None if not found),
    plus a list of missing required canonicals.
    """
    norm_map = {_normalize_col(c): c for c in df.columns}
    found = {}

    # Exact/alias matching
    for canon, alias_set in ALIASES.items():
        match = None
        for norm, orig in norm_map.items():
            if norm == canon or norm in alias_set:
                match = orig
                break
        found[canon] = match

    # Heuristic fallbacks
    # amount: try any column containing 'amount'
    if found["amount"] is None:
        for norm, orig in norm_map.items():
            if "amount" in norm:
                found["amount"] = orig
                break
    # timestamp: any date/time-like column
    if found["timestamp"] is None:
        for norm, orig in norm_map.items():
            if "date" in norm or "time" in norm or norm.endswith("ts") or "timestamp" in norm:
                found["timestamp"] = orig
                break
    # merchant: description-like field
    if found["merchant"] is None:
        for norm, orig in norm_map.items():
            if "desc" in norm or "narrat" in norm or "vendor" in norm or "payee" in norm or "merchant" in norm:
                found["merchant"] = orig
                break

    missing_req = [c for c in REQUIRED_CANON if found.get(c) is None]
    return found, missing_req

def align_to_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detects and renames columns to canonical names expected by the pipeline.
    Raises a clear error if required columns are missing.
    """
    mapping, missing = guess_schema_columns(df)
    if missing:
        raise ValueError(
            "Missing required columns after auto-detection: "
            f"{missing}. Rename headers or provide recognizable aliases."
        )
    rename_map = {
        mapping["timestamp"]: "timestamp",
        mapping["merchant"]: "merchant",
        mapping["amount"]: "amount",
    }
    for opt in OPTIONAL_CANON:
        if mapping.get(opt):
            rename_map[mapping[opt]] = opt

    df_out = df.rename(columns=rename_map)
    keep = [c for c in ["timestamp","merchant","amount","city","state","category"] if c in df_out.columns]
    return df_out[keep] if keep else df_out

# ---------------- Feature engineering (match training) ----------------
def build_features(df: pd.DataFrame):
    df = df.copy()
    # Parse & clean
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["merchant"] = (
        df["merchant"].fillna("")
        .str.lower()
        .str.replace(r"[^\w\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    before = len(df)
    df = df.dropna(subset=["timestamp","amount"]).reset_index(drop=True)
    dropped = before - len(df)

    # Features
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["hour"] = df["timestamp"].dt.hour
    df["log_amount"] = np.log1p(df["amount"])

    # amount_bin: fixed edges if provided, else per-batch qcut
    if AMOUNT_BINS:
        df["amount_bin"] = pd.cut(df["amount"], bins=AMOUNT_BINS, labels=False, include_lowest=True)
    else:
        try:
            df["amount_bin"] = pd.qcut(df["amount"], q=4, labels=False, duplicates="drop")
        except Exception:
            df["amount_bin"] = pd.cut(
                df["amount"],
                bins=[-np.inf, 10, 50, 200, np.inf],
                labels=False,
                include_lowest=True,
            )
    return df, dropped

# ---------------- Insights helpers ----------------
def make_facts(out_df: pd.DataFrame) -> pd.DataFrame:
    facts = out_df.copy()
    facts["timestamp"] = pd.to_datetime(facts["timestamp"], errors="coerce")
    facts = facts.dropna(subset=["timestamp","amount"]).reset_index(drop=True)
    facts["date"] = facts["timestamp"].dt.date
    facts["week"] = facts["timestamp"].dt.to_period("W").astype(str)
    facts["month"] = facts["timestamp"].dt.to_period("M").astype(str)
    return facts

def recurring_detection(facts: pd.DataFrame):
    """
    Simple recurring detection heuristic:
    - At least 3 transactions for a merchant
    - Median interval ~ monthly (26-33 days)
    - Low amount variation (CV < 0.2)
    """
    if facts.empty:
        return pd.DataFrame(columns=["merchant","count","median_interval_days","amount_cv","last_seen","next_estimated"])
    df = facts.sort_values("timestamp").copy()
    g = df.groupby("merchant", as_index=False)
    # intervals between consecutive tx per merchant
    intervals = (
        df.groupby("merchant")["timestamp"]
        .apply(lambda s: s.sort_values().diff().dropna().dt.days)
    )
    if intervals.empty:
        return pd.DataFrame(columns=["merchant","count","median_interval_days","amount_cv","last_seen","next_estimated"])
    med_interval = intervals.groupby(level=0).median().rename("median_interval_days")
    # coefficient of variation for amounts per merchant

    amt_stats = g["amount"].agg(["mean","std","count"]).rename(columns={"mean":"mu","std":"sigma"})
    amt_stats["amount_cv"] = amt_stats.apply(lambda r: (r["sigma"] / r["mu"]) if r["mu"] and r["sigma"] is not None else np.nan, axis=1)
    last_seen = g["timestamp"].max().rename(columns={"timestamp":"last_seen"})
    rec = amt_stats.join(med_interval, how="left").merge(last_seen, on="merchant", how="left")
    rec = rec.rename(columns={"count":"count"})
    rec["median_interval_days"] = rec["median_interval_days"].fillna(np.inf)

    # filters
    mask = (
        (rec["count"] >= 3) &
        (rec["median_interval_days"].between(26, 33)) &
        (rec["amount_cv"].fillna(1.0) < 0.2)
    )
    rec = rec.loc[mask, ["merchant","count","median_interval_days","amount_cv","last_seen"]].copy()
    if not rec.empty:
        rec["next_estimated"] = rec["last_seen"] + rec["median_interval_days"].apply(lambda d: pd.Timedelta(days=float(d)))
    return rec.sort_values(["median_interval_days","merchant"]).reset_index(drop=True)

def anomaly_high_spend(facts: pd.DataFrame, top_n=5):
    """
    Highlight unusually large purchases within each predicted category using z-score.
    Returns top_n anomalies sorted by z-score descending.
    """
    if facts.empty:
        return facts
    by_cat = facts.groupby("pred_category")["amount"]
    mu = by_cat.transform("mean")
    sigma = by_cat.transform("std").replace(0, np.nan)
    facts = facts.copy()
    facts["z"] = (facts["amount"] - mu) / sigma
    out = facts.dropna(subset=["z"]).sort_values("z", ascending=False)
    return out[["timestamp","merchant","amount","pred_category","z"]].head(top_n)

# ---------------- App setup ----------------
st.set_page_config(page_title="Transaction Insights + Risk", layout="wide")
st.title("Transaction Categorization, Spending Insights, and Risk Detection")

st.markdown(
    "- Upload a CSV with flexible headers. The web app auto-detects timestamp, merchant, and amount.\n"
    "- Optional columns: city, state, category (category is used only to compute agreement vs. predictions)."
)

# ---------------- Load models (cached) ----------------
@st.cache_resource(show_spinner="Loading categorization model...")
def load_categorization_model():
    return joblib.load(MODEL_PATH)

@st.cache_resource(show_spinner="Loading risk pipeline...")
def load_risk_pipeline():
    bundle = joblib.load(RISK_MODEL_PATH)  # {"pipe":..., "feature_cols":[...]}
    return bundle["pipe"], bundle["feature_cols"]

# ---------------- Sidebar: main dataset upload ----------------
st.sidebar.header("Data")
main_up = st.sidebar.file_uploader("Upload transactions CSV (shared across tabs)", type=["csv"], key="main_up")
if main_up and "df_main" not in st.session_state:
    try:
        st.session_state["df_main"] = pd.read_csv(main_up)
    except Exception as e:
        st.sidebar.error(f"Could not read CSV: {e}")

# ---------------- Tabs ----------------
tab_insights, tab_risk, tab_budget, tab_gloss = st.tabs(["📊 Insights and Categorization", "🚨 Risk", "🏷️ Budgeting", "📘 Glossary"])

# ---------------- Glossary (always renders) ----------------
with tab_gloss:
    st.header("Glossary")
    st.caption("Plain-English explanations with tiny examples.")
    st.subheader("Anomaly (unsupervised)")
    st.write("- An item that looks unusual compared to recent patterns; the model learns 'normal' from data and flags deviations.")
    st.subheader("IsolationForest score")
    st.write("- Continuous score where higher = more normal, lower = more anomalous; we threshold by percentile to make alerts.")
    st.subheader("Percentile threshold (pct)")
    st.write("- Picks a fixed share to flag. Example: pct=99 → ~1% highest-risk items.")
    st.subheader("High z-score")
    st.write("- Amount far above recent average for the same card, in standard deviations (e.g., z > 4).")
    st.subheader("Velocity spike")
    st.write("- Rolling spend exceeds a longer baseline by a multiplier (e.g., ×4.5).")
    st.subheader("Rapid swipes")
    st.write("- Several transactions within minutes, suggesting testing/bursts.")
    st.subheader("Geo jump")
    st.write("- Customer→merchant distance unusually large for the time gap (e.g., > 1,000 km).")
    st.subheader("Rule-only promotion")
    st.write("- Promote to alert if multiple rules hit, even if score is just below cutoff.")
    st.subheader("Alert rate")
    st.write("- Percentage of total transactions flagged as alerts (target ~1–3%).")

# ---------------- Insights and Categorization ----------------
with tab_insights:
    st.subheader("Transaction Categorization & Spending Insights")

    # Load categorization model
    try:
        pipe = load_categorization_model()
        st.success(f"Categorization model loaded from {MODEL_PATH}")
    except Exception as e:
        st.error(f"Failed to load categorization model: {e}")
        pipe = None

    # Choose data source: main upload here or a local uploader
    df_in = st.session_state.get("df_main")
    if df_in is None:
        up = st.file_uploader("Upload CSV for Insights", type=["csv"], key="insights_up")
        if up:
            try:
                df_in = pd.read_csv(up)
                st.session_state["df_main"] = df_in
            except Exception as e:
                st.error(f"Could not read CSV: {e}")
                df_in = None

    if df_in is None:
        st.info("Upload a CSV in the sidebar or here to begin.")
    else:
        st.subheader("Preview of uploaded data")
        st.dataframe(df_in.head(10), use_container_width=True)

        # Auto-align schema
        try:
            df_aligned = align_to_canonical(df_in)
        except Exception as e:
            st.error(str(e))
            df_aligned = None

        if df_aligned is not None and pipe is not None:
            # Build features
            try:
                df_feat, dropped = build_features(df_aligned)
                if dropped > 0:
                    st.info(f"Dropped {dropped} rows with missing timestamp/amount after cleaning")
            except Exception as e:
                st.error(f"Error during feature engineering: {e}")
                df_feat = None

            # Predict
            if df_feat is not None:
                try:
                    preds = pipe.predict(df_feat)
                except Exception as e:
                    st.error(f"Error during prediction: {e}")
                    preds = None

                if preds is not None:
                    out = df_aligned.copy()
                    out["pred_category"] = preds

                    # Predictions Preview
                    st.subheader("Predictions (first 50 rows)")
                    show_cols = [c for c in ["timestamp","merchant","amount","city","state","pred_category","category"] if c in out.columns]
                    st.dataframe(out[show_cols].head(50), use_container_width=True)

                    # Agreement vs provided labels (optional)
                    if "category" in out.columns:
                        try:
                            agree = (out["pred_category"] == out["category"]).mean()
                            st.metric("Agreement with provided 'category' (uploaded rows)", f"{agree:.2%}")
                        except Exception:
                            pass

                    # Insights
                    facts = make_facts(out)

                    st.markdown("### Summary KPIs")
                    if not facts.empty:
                        total_spend = float(facts["amount"].sum())
                        tx_count = int(len(facts))
                        avg_ticket = float(facts["amount"].mean())
                        dmin, dmax = facts["timestamp"].min(), facts["timestamp"].max()
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Total Spend", f"{total_spend:,.2f}")
                        col2.metric("Transactions", f"{tx_count}")
                        col3.metric("Avg Ticket", f"{avg_ticket:,.2f}")
                        col4.metric("Date Range", f"{dmin:%Y-%m-%d} → {dmax:%Y-%m-%d}")
                    else:
                        st.info("No rows available after cleaning to compute KPIs.")

                    st.markdown("### Spend Over Time")
                    if not facts.empty:
                        ts = facts.set_index("timestamp")["amount"].resample("W").sum().rename("weekly_spend").to_frame()
                        st.line_chart(ts)

                        pivot_w = (
                            facts.pivot_table(
                                index=pd.Grouper(key="timestamp", freq="W"),
                                columns="pred_category",
                                values="amount",
                                aggfunc="sum",
                            ).fillna(0.0)
                        )
                        with st.expander("Weekly Spend by Category (stacked)"):
                            st.area_chart(pivot_w)
                    else:
                        st.info("Not enough data to render time-series charts.")

                    st.markdown("### Category Breakdown")
                    if not facts.empty:
                        by_cat_amt = facts.groupby("pred_category")["amount"].sum().sort_values(ascending=False)
                        by_cat_cnt = facts["pred_category"].value_counts()
                        colA, colB = st.columns(2)
                        with colA:
                            st.bar_chart(by_cat_amt)
                        with colB:
                            st.bar_chart(by_cat_cnt)
                        st.write("Top categories by spend:")
                        st.dataframe(by_cat_amt.head(10).rename("total_spend").to_frame())
                    else:
                        st.info("No categorized rows to summarize.")

                    st.markdown("### Top Merchants")
                    if not facts.empty:
                        cat_filter = st.selectbox("Filter by category (optional)", options=["(All)"] + sorted(facts["pred_category"].unique().tolist()))
                        fdf = facts if cat_filter == "(All)" else facts[facts["pred_category"] == cat_filter]
                        top_merchants = (
                            fdf.groupby("merchant")["amount"].agg(["sum","count"])
                            .rename(columns={"sum":"total_spend","count":"transactions"})
                            .sort_values("total_spend", ascending=False)
                            .head(15)
                        )
                        st.dataframe(top_merchants, use_container_width=True)
                    else:
                        st.info("No merchant data to display.")

                    st.markdown("### Likely Recurring Charges (MVP)")
                    rec = recurring_detection(facts)
                    if rec.empty:
                        st.write("No likely recurring merchants detected yet.")
                    else:
                        rec_disp = rec.copy()
                        rec_disp["amount_cv"] = rec_disp["amount_cv"].round(3)
                        st.dataframe(rec_disp, use_container_width=True)

                    st.markdown("### Unusually High Purchases (by category)")
                    anom = anomaly_high_spend(facts, top_n=5)
                    if anom.empty:
                        st.write("No anomalies detected (or insufficient variance).")
                    else:
                        anom_disp = anom.copy()
                        anom_disp["z"] = anom_disp["z"].round(2)
                        st.dataframe(anom_disp, use_container_width=True)

                    # Download predictions
                    st.markdown("### Download Predictions")
                    csv_buf = io.StringIO()
                    out[show_cols].to_csv(csv_buf, index=False)
                    st.download_button(
                        "Download predictions as CSV",
                        csv_buf.getvalue(),
                        file_name="predictions.csv",
                        mime="text/csv",
                    )

# ---------------- Budgeting ----------------
with tab_budget:
    st.subheader("Budgeting")
    df_main = st.session_state.get("df_main")
    if df_main is None:
        st.info("Upload a CSV in the sidebar to set budgets.")
    else:
        # Align + minimal features to get pred_category via model if not already present
        try:
            df_aligned = align_to_canonical(df_main)
            df_feat, _ = build_features(df_aligned)
            pipe = load_categorization_model()
            preds = pipe.predict(df_feat)
            out = df_aligned.copy()
            out["pred_category"] = preds
        except Exception:
            # Fallback: if model fails, use provided 'category' if exists
            out = df_aligned.copy()
            if "category" in out.columns:
                out["pred_category"] = out["category"].astype(str)
            else:
                out["pred_category"] = "uncategorized"
        facts = make_facts(out)

        st.markdown("### Budget Check")
        if facts.empty:
            st.info("No data available after cleaning.")
        else:
            months = sorted(facts["month"].unique().tolist())
            sel_month = st.selectbox("Select month", options=months, index=len(months)-1 if months else 0)
            mdf = facts[facts["month"] == sel_month]
            if mdf.empty:
                st.info("No data for the selected month.")
            else:
                all_cats = sorted(mdf["pred_category"].unique().tolist())
                default_cats = (
                    mdf.groupby("pred_category")["amount"].sum().sort_values(ascending=False).head(5).index.tolist()
                )
                chosen = st.multiselect("Choose up to 5 categories", options=all_cats, default=default_cats, max_selections=5)
                if not chosen:
                    st.caption("Select categories to define budgets.")
                else:
                    cols = st.columns(len(chosen))
                    for i, cat in enumerate(chosen):
                        key = f"budget_{cat}"
                        if key not in st.session_state:
                            st.session_state[key] = 0.0
                        cols[i].number_input(f"Budget for {cat}", min_value=0.0, value=float(st.session_state[key]), step=100.0, key=key)

                    def clear_budgets():
                        for cat in chosen:
                            st.session_state[f"budget_{cat}"] = 0.0
                    st.button("Clear all budgets", on_click=clear_budgets)

                    by_cat_curr = mdf.groupby("pred_category")["amount"].sum()
                    rows = []
                    for cat in chosen:
                        budget = float(st.session_state[f"budget_{cat}"])
                        actual = float(by_cat_curr.get(cat, 0.0))
                        variance = budget - actual
                        rows.append({"category": cat, "budget": budget, "actual": actual, "variance": variance})
                    if rows:
                        bdf = pd.DataFrame(rows)
                        bdf.loc[len(bdf)] = {
                            "category": "TOTAL",
                            "budget": bdf["budget"].sum(),
                            "actual": bdf["actual"].sum(),
                            "variance": bdf["variance"].sum(),
                        }
                        styled = (
                            bdf.style
                            .background_gradient(subset=["variance"], cmap="RdYlGn")
                            .format({"budget": "₹{:,.0f}", "actual": "₹{:,.0f}", "variance": "₹{:,.0f}"})
                        )
                        st.caption("Variance = budget − actual (positive means under budget)")
                        st.table(styled)



# ---------------- Risk Detection ----------------
with tab_risk:
    st.subheader("Risk Detection (Unsupervised)")
    st.caption("Scores anomalies using a trained pipeline. Threshold by percentile for a fixed alert share, plus interpretable rules.")

    # Sidebar controls for Risk (keep here to avoid cluttering other tabs)
    st.sidebar.subheader("Risk calibration")
    pct = st.sidebar.slider("Alert percentile", 95.0, 99.9, 99.0, 0.1, help="Higher → fewer alerts")
    need_two_rules = st.sidebar.toggle("Require ≥2 rule hits (rule-only)", True)
    z_cut   = st.sidebar.slider("High z-score >", 2.0, 6.0, 4.0, 0.5, help="Flag if amount is this many std devs above recent mean")
    geo_km  = st.sidebar.slider("Geo jump km >", 200, 3000, 1000, 50, help="Flag if customer→merchant distance exceeds this threshold")
    vel_mul = st.sidebar.slider("Velocity spike ×", 1.0, 10.0, 4.5, 0.5, help="Flag if rolling spend exceeds a longer baseline by this multiplier")

    # Data source: reuse Insights dataset or upload separate
    use_ins_risk = st.toggle("Use Insights dataset", value=("df_main" in st.session_state), key="risk_use_ins")
    df_src_risk = st.session_state.get("df_main") if use_ins_risk else None
    if not use_ins_risk:
        risk_up = st.file_uploader("Upload CSV for Risk", type=["csv"], key="risk_up_tab")
        if risk_up:
            try:
                df_src_risk = pd.read_csv(risk_up)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")

    if df_src_risk is None:
        st.info("Provide a dataset via Insights or upload one here to run risk scoring.")
    else:
        # Build features for risk
        def build_risk_features(df: pd.DataFrame) -> pd.DataFrame:
            use_cols = {
                "trans_date_trans_time": "timestamp",
                "merchant": "merchant",
                "category": "category",
                "amt": "amount",
                "city": "city",
                "state": "state",
                "cc_num": "cc_num",
                "unix_time": "unix_time",
                "lat": "cust_lat",
                "long": "cust_long",
                "merch_lat": "merch_lat",
                "merch_long": "merch_long",
            }
            keep = [c for c in use_cols if c in df.columns]
            x = df[keep].rename(columns=use_cols).copy()

            x["timestamp"] = pd.to_datetime(x["timestamp"], errors="coerce")
            for c in ["amount","unix_time","cust_lat","cust_long","merch_lat","merch_long"]:
                if c in x.columns:
                    x[c] = pd.to_numeric(x[c], errors="coerce")
            for c in ["merchant","city","state"]:
                if c in x.columns:
                    x[c] = (x[c].fillna("").str.lower()
                            .str.replace(r"[^\w\s]", " ", regex=True)
                            .str.replace(r"\s+", " ", regex=True).str.strip())
            x = x.dropna(subset=["timestamp","amount"]).reset_index(drop=True)

            has_card = ("cc_num" in x.columns) and x["cc_num"].notna().any()
            sort_keys = ["cc_num","timestamp"] if has_card else ["timestamp"]
            x = x.sort_values(sort_keys)
            group_keys = ["cc_num"] if has_card else None

            def add_roll(g, N=20):
                g = g.sort_values("timestamp").copy()
                g["prev_txn_delta_min"] = g["timestamp"].diff().dt.total_seconds().div(60).fillna(1e6)
                g["roll_cnt_N"]  = g["amount"].rolling(N, min_periods=1).count()
                g["roll_sum_N"]  = g["amount"].rolling(N, min_periods=1).sum()
                g["roll_max_N"]  = g["amount"].rolling(N, min_periods=1).max()
                g["roll_mean_N"] = g["amount"].rolling(N, min_periods=5).mean()
                g["roll_std_N"]  = g["amount"].rolling(N, min_periods=5).std()
                g["amount_z"] = (g["amount"] - g["roll_mean_N"]) / g["roll_std_N"].replace(0, np.nan)
                g["amount_z"] = g["amount_z"].fillna(0)
                return g
            x = x.groupby(group_keys, group_keys=False).apply(add_roll) if group_keys else add_roll(x)

            x["hour"] = x["timestamp"].dt.hour
            x["dayofweek"] = x["timestamp"].dt.dayofweek
            x["is_weekend"] = (x["dayofweek"] >= 5).astype(int)

            alpha = 0.3
            def merch_feats(g):
                g = g.sort_values("timestamp").copy()
                top_share = []
                running_total = 0.0
                counts = {}
                for m in g["merchant"].values:
                    running_total = running_total * (1 - alpha) + 1.0
                    counts[m] = counts.get(m, 0.0) * (1 - alpha) + 1.0
                    top_share.append(max(counts.values()) / max(running_total, 1e-6))
                g["merchant_conc_ewm"] = top_share
                g["repeat_small_charge"] = ((g["amount"] < 5) & (g["prev_txn_delta_min"] < 10)).astype(int)
                g["rapid_swipes"] = (g["prev_txn_delta_min"] < 2).astype(int)
                return g
            x = x.groupby(group_keys, group_keys=False).apply(merch_feats) if group_keys else merch_feats(x)

            def haversine_km(lat1, lon1, lat2, lon2):
                lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
                dlat = lat2 - lat1; dlon = lon2 - lon1
                a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
                c = 2*np.arcsin(np.sqrt(a));  return 6371.0088 * c

            need_geo = all(c in x.columns for c in ["cust_lat","cust_long","merch_lat","merch_long"])
            if need_geo:
                geo_ok = x[["cust_lat","cust_long","merch_lat","merch_long"]].notna().all(axis=1)
                x["geo_missing"] = (~geo_ok).astype(int)
                x["geo_dist_km"] = 0.0
                mask = geo_ok.values
                if mask.any():
                    x.loc[mask, "geo_dist_km"] = haversine_km(
                        x.loc[mask,"cust_lat"].astype(float),
                        x.loc[mask,"cust_long"].astype(float),
                        x.loc[mask,"merch_lat"].astype(float),
                        x.loc[mask,"merch_long"].astype(float),
                    )
            else:
                x["geo_missing"] = 1
                x["geo_dist_km"] = 0.0
            return x

        df_risk = build_risk_features(df_src_risk)

        # Load pipeline and score
        try:
            risk_pipe, feature_cols = load_risk_pipeline()
        except Exception as e:
            st.error(f"Failed to load risk pipeline: {e}")
            risk_pipe, feature_cols = None, None

        if risk_pipe is not None:
            for c in feature_cols:
                if c not in df_risk.columns:
                    df_risk[c] = 0.0
            X = df_risk[feature_cols].fillna(0).values
            decision = risk_pipe.decision_function(X)  # higher = more normal
            risk_score = (-decision - decision.min()) / (decision.max() - decision.min() + 1e-9)
            df_risk["risk_score"] = risk_score

            # Rules and reasons
            long_med = df_risk["roll_sum_N"].rolling(200, min_periods=50).median().fillna(0)
            rules = [
                ("high_z",         df_risk["amount_z"] > z_cut),
                ("rapid_swipes",   df_risk["rapid_swipes"] == 1),
                ("repeat_small",   df_risk["repeat_small_charge"] == 1),
                ("geo_jump",       df_risk["geo_dist_km"] > geo_km),
                ("velocity_spike", df_risk["roll_sum_N"] > (long_med * vel_mul)),
            ]
            reasons_arr = np.vstack([np.where(m, n, "") for n, m in rules]).T
            df_risk["reasons"] = [",".join([r for r in row if r]) if any(row) else "" for row in reasons_arr]

            # Thresholding
            thr = np.percentile(df_risk["risk_score"], pct)
            if need_two_rules:
                rule_count = (reasons_arr != "").sum(axis=1)
                rule_only = (rule_count >= 2)
                is_alert = (df_risk["risk_score"] >= thr) | rule_only
            else:
                is_alert = (df_risk["risk_score"] >= thr) | (df_risk["reasons"] != "")
            df_risk["is_alert"] = is_alert

            # KPIs
            total = len(df_risk); alerts = int(is_alert.sum())
            alert_rate = 100.0 * alerts / max(total, 1)
            k1,k2,k3,k4 = st.columns(4)
            k1.metric("Total txns", f"{total:,}")
            k2.metric("Alerts", f"{alerts:,}")
            k3.metric("Alert rate", f"{alert_rate:.2f}%")
            k4.metric("Risk threshold", f"{thr:.3f}")

            # Alert explorer
            st.subheader("Alert Explorer")
            with st.expander("Filter alerts"):
                colA, colB, colC = st.columns(3)
                by_reason = colA.multiselect("Reason contains", ["high_z","rapid_swipes","repeat_small","geo_jump","velocity_spike"], default=[])
                min_amt   = float(colB.number_input("Min amount", 0.0, 100000.0, 0.0, 10.0))
                city_like = colC.text_input("Merchant/city contains", value="")
            fltr = df_risk["is_alert"].copy()
            if by_reason:
                fltr &= df_risk["reasons"].str.contains("|".join(by_reason), na=False)
            if city_like:
                city_like_l = city_like.strip().lower()
                has_city = "city" in df_risk.columns
                fltr &= (df_risk["merchant"].str.contains(city_like_l, na=False) |
                         (df_risk["city"].str.contains(city_like_l, na=False) if has_city else False))
            fltr &= (df_risk["amount"] >= min_amt)

            cols = [c for c in ["timestamp","merchant","category","amount","city","state","cc_num","risk_score","reasons"] if c in df_risk.columns]
            view = df_risk.loc[fltr, cols].sort_values("risk_score", ascending=False)
            st.dataframe(view.head(500), use_container_width=True, height=420)

            # Reason mix viz
            reason_counts = (df_risk.loc[df_risk["is_alert"], "reasons"]
                             .str.get_dummies(sep=",").sum().sort_values(ascending=False))
            st.caption("Reason mix among alerts")
            st.bar_chart(reason_counts.reset_index().rename(columns={"index":"reason",0:"count"}).set_index("reason"))

            # Downloads
            csv_alerts = view.to_csv(index=False).encode("utf-8")
            st.download_button("Download filtered alerts.csv", csv_alerts, "alerts.csv", "text/csv")

            manifest = {
                "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
                "total_rows": total,
                "alerts": alerts,
                "alert_rate_pct": round(alert_rate, 2),
                "threshold_percentile": float(pct),
                "numeric_threshold": float(thr),
                "rules": {
                    "need_two_rules": bool(need_two_rules),
                    "z_cut": float(z_cut), "geo_km": int(geo_km), "vel_mul": float(vel_mul)
                },
            }
            st.download_button("Download run manifest.json", json.dumps(manifest, indent=2).encode(), "run_manifest.json", "application/json")
        else:
            st.info("Risk pipeline not loaded.")


st.caption("Tip: For exact parity with training, keep column names consistent or rely on auto-detection. "
           "For amount_bin reproducibility across datasets, load fixed bin edges saved during training.")