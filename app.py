import os
import random
import time
import numpy as np
import pandas as pd
import requests
import streamlit as st

# Read Render API URL from Streamlit Secrets (fallback to localhost for local testing)
try:
    API_URL = st.secrets["API_URL"].strip()
    if not API_URL.endswith("/predict"):
        API_URL = API_URL.rstrip("/") + "/predict"
except Exception:
    API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")

st.set_page_config(page_title="PayGuard Risk Operations Console", page_icon="🛡️", layout="centered")

st.title("🛡️ PayGuard — Risk Operations Console")
st.caption("LightGBM (1.47M Txns) • SHAP Feature Attribution • FastAPI Real-Time Inference")

# =========================================================
# SECTION 1: MANUAL TRANSACTION INVESTIGATOR (TOP)
# =========================================================
st.header("🧭 1. Manual Transaction Investigator")
st.write("Configure individual checkout parameters or load a preset profile to inspect real-time scoring and SHAP attribution.")

col_btn1, col_btn2 = st.columns(2)

if "preset" not in st.session_state:
    st.session_state.preset = {
        "amount": 3500.0,
        "quantity": 1,
        "age": 34,
        "account_age": 180,
        "hour": 14,
        "day": 2,
        "mismatch": 0,
        "payment": "debit card",
        "category": "clothing",
        "device": "desktop",
    }

with col_btn1:
    if st.button("💠 Preset: Standard Daytime Checkout", use_container_width=True):
        st.session_state.preset = {
            "amount": 3500.0,
            "quantity": 1,
            "age": 34,
            "account_age": 180,
            "hour": 14,
            "day": 2,
            "mismatch": 0,
            "payment": "debit card",
            "category": "clothing",
            "device": "desktop",
        }

with col_btn2:
    if st.button("☣️ Preset: Midnight Card-Testing Anomaly", use_container_width=True):
        st.session_state.preset = {
            "amount": 95000.0,
            "quantity": 1,
            "age": 23,
            "account_age": 3,
            "hour": 2,
            "day": 6,
            "mismatch": 1,
            "payment": "credit card",
            "category": "electronics",
            "device": "mobile",
        }

p = st.session_state.preset

with st.form("txn_form"):
    c1, c2 = st.columns(2)
    with c1:
        amount = st.number_input(
            "Transaction Amount (₹)",
            min_value=50.0,
            max_value=1500000.0,
            value=float(p["amount"]),
            step=100.0,
        )
        quantity = st.slider("Item Quantity", 1, 10, int(p["quantity"]))
        account_age = st.slider("Account Tenure (Days)", 1, 365, int(p["account_age"]))
        hour = st.slider("Checkout Hour (0–23 IST)", 0, 23, int(p["hour"]))
        mismatch = st.selectbox(
            "Shipping ≠ Billing Address",
            options=[0, 1],
            index=int(p["mismatch"]),
            format_func=lambda x: "Yes — Address Mismatch" if x == 1 else "No — Verified Match",
        )

    with c2:
        age = st.slider("Cardholder Age", 18, 90, int(p["age"]))
        day = st.selectbox(
            "Day of Week",
            options=[0, 1, 2, 3, 4, 5, 6],
            index=int(p["day"]),
            format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d],
        )
        payment_opts = ["credit card", "debit card", "PayPal", "bank transfer"]
        payment = st.selectbox("Payment Instrument", payment_opts, index=payment_opts.index(p["payment"]))

        cat_opts = ["electronics", "clothing", "home & garden", "health & beauty", "toys & games"]
        category = st.selectbox("Merchant Category", cat_opts, index=cat_opts.index(p["category"]))

        dev_opts = ["mobile", "desktop", "tablet"]
        device = st.selectbox("Client Device", dev_opts, index=dev_opts.index(p["device"]))

    submitted = st.form_submit_button("⚡ Evaluate Risk Score", use_container_width=True)

if submitted:
    payload = {
        "transaction_amount": amount,
        "quantity": quantity,
        "customer_age": age,
        "account_age_days": account_age,
        "transaction_hour": hour,
        "day_of_week": day,
        "address_mismatch": mismatch,
        "payment_method": payment,
        "product_category": category,
        "device_used": device,
    }

    try:
        with st.spinner("Evaluating transaction telemetry (allow ~50s on cold start if Render is waking up)..."):
            response = requests.post(API_URL, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()

        st.subheader("⚖️ Enforcement Decision")

        m1, m2, m3 = st.columns(3)
        m1.metric("Risk Score", f"{result['risk_score']} / 100")
        m2.metric("Policy Action", result["action"])
        m3.metric("Engine Latency", f"{result['latency_ms']} ms")

        if result["action"] == "BLOCK":
            st.error("⛔ **HARD BLOCK:** High fraud probability (≥ 90). Authorization declined automatically.")
        elif result["action"] == "STEP_UP_OTP":
            st.warning("🔐 **STEP-UP OTP:** Elevated risk (35–89). Triggering 6-digit 2FA challenge.")
        else:
            st.success("💠 **APPROVED:** Low risk (< 35). Frictionless checkout authorized.")

        st.markdown("#### 🧬 Top 3 SHAP Attribution Drivers")
        for r in result["top_reasons"]:
            icon = "🔺" if r["direction"] == "INCREASED risk" else "🔹"
            st.write(f"{icon} **{r['feature']}** — {r['direction']} (`{r['impact']:+.3f}`)")

    except requests.exceptions.Timeout:
        st.warning("⏳ Render backend is still waking up from idle sleep. Retry in 10 seconds.")
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Connection failed. Verify that `API_URL` is configured in Streamlit Secrets.")
    except requests.exceptions.RequestException as e:
        st.error(f"⚠️ Inference Error: {e}")

st.divider()

# =========================================================
# SECTION 2: LIVE CHECKOUT TRAFFIC MONITOR (BOTTOM)
# =========================================================
st.header("🛰️ 2. Live Checkout Traffic Monitor")
st.write(
    "Streams **15 sequential transactions** to your live FastAPI endpoint: "
    "**Orders 1–5** (baseline daytime traffic), **Orders 6–10** (02:00 AM stolen-card burst), "
    "and **Orders 11–15** (step-up OTP & normal recovery)."
)

if st.button("▶️ Launch Live Traffic Stream", type="primary", use_container_width=True):
    stream_orders = []

    # Wave 1 (Orders 1-5): Baseline afternoon traffic
    for _ in range(5):
        stream_orders.append({
            "transaction_amount": round(random.uniform(900, 6500), 0),
            "quantity": random.choice([1, 2]),
            "customer_age": random.randint(25, 55),
            "account_age_days": random.randint(90, 350),
            "transaction_hour": random.randint(11, 18),
            "day_of_week": random.randint(0, 4),
            "address_mismatch": 0,
            "payment_method": random.choice(["debit card", "credit card", "PayPal"]),
            "product_category": random.choice(["clothing", "home & garden", "health & beauty"]),
            "device_used": random.choice(["desktop", "mobile"]),
        })

    # Wave 2 (Orders 6-10): Sudden 02:00 AM card-testing surge
    for _ in range(5):
        stream_orders.append({
            "transaction_amount": round(random.uniform(75000, 145000), 0),
            "quantity": random.choice([1, 2]),
            "customer_age": random.randint(19, 28),
            "account_age_days": random.randint(1, 5),
            "transaction_hour": random.randint(1, 4),
            "day_of_week": random.choice([5, 6]),
            "address_mismatch": 1,
            "payment_method": "credit card",
            "product_category": "electronics",
            "device_used": "mobile",
        })

    # Wave 3 (Orders 11-15): Mixed OTP & baseline recovery
    for idx in range(5):
        if idx % 2 == 0:
            stream_orders.append({
                "transaction_amount": round(random.uniform(28000, 48000), 0),
                "quantity": 1,
                "customer_age": random.randint(28, 45),
                "account_age_days": random.randint(40, 120),
                "transaction_hour": 23,
                "day_of_week": 5,
                "address_mismatch": 0,
                "payment_method": "credit card",
                "product_category": "electronics",
                "device_used": "mobile",
            })
        else:
            stream_orders.append({
                "transaction_amount": round(random.uniform(1200, 5000), 0),
                "quantity": 1,
                "customer_age": random.randint(30, 60),
                "account_age_days": random.randint(150, 365),
                "transaction_hour": random.randint(10, 17),
                "day_of_week": random.randint(0, 4),
                "address_mismatch": 0,
                "payment_method": "debit card",
                "product_category": "clothing",
                "device_used": "desktop",
            })

    status_box = st.empty()
    kpi_box = st.empty()
    chart_box = st.empty()
    table_box = st.empty()

    history = []
    latencies = []

    try:
        for i, order in enumerate(stream_orders, start=1):
            if i == 1:
                status_box.info("⏳ Dispatching Order #1 (waking Render container if idle, allow ~50s)...")
            else:
                status_box.info(f"📡 Processing live checkout stream — Order #{i} of {len(stream_orders)}")

            req_timeout = 60 if i == 1 else 15
            res = requests.post(API_URL, json=order, timeout=req_timeout)
            res.raise_for_status()
            data = res.json()

            latencies.append(data["latency_ms"])
            top_driver = data["top_reasons"][0]["feature"] if data["top_reasons"] else "-"

            history.append({
                "Order": i,
                "Time": f"{order['transaction_hour']:02d}:00",
                "Amount (₹)": f"₹{order['transaction_amount']:,.0f}",
                "Tenure": f"{order['account_age_days']}d",
                "Risk Score": data["risk_score"],
                "Action": data["action"],
                "Latency (ms)": data["latency_ms"],
                "Primary SHAP Driver": top_driver,
            })

            df_hist = pd.DataFrame(history)

            with kpi_box.container():
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Processed", f"{i} / {len(stream_orders)}")
                k2.metric("💠 Approved", int((df_hist["Action"] == "APPROVE").sum()))
                k3.metric("🔐 Step-Up OTP", int((df_hist["Action"] == "STEP_UP_OTP").sum()))
                k4.metric("⛔ Blocked", int((df_hist["Action"] == "BLOCK").sum()))

            with chart_box.container():
                st.markdown("#### 📈 Real-Time Risk Score Trajectory")
                st.line_chart(df_hist.set_index("Order")[["Risk Score"]], height=230)

            with table_box.container():
                st.markdown("#### 🧾 Live Decision Audit Log")
                st.dataframe(df_hist.iloc[::-1], use_container_width=True, hide_index=True)

            time.sleep(0.35)

        avg_lat = round(sum(latencies) / len(latencies), 1)
        status_box.success(f"💠 Stream complete — 15 orders evaluated at **{avg_lat} ms** mean engine latency.")

    except requests.exceptions.Timeout:
        status_box.warning("⏳ Render container is still booting. Click **Launch Live Traffic Stream** again in 10 seconds.")
    except requests.exceptions.RequestException as e:
        status_box.error(f"⚠️ Stream interrupted: {e}")

st.divider()

# =========================================================
# SECTION 3: POLICY THRESHOLD SIMULATOR & BATCH CSV SCORER
# =========================================================
st.header("🎛️ 3. Policy Threshold Simulator & Batch CSV Scorer")
st.write(
    "Simulate how adjusting enforcement cutoffs impacts customer friction across **294,591 test transactions**, "
    "or upload a batch CSV (up to 50 orders) for automated risk scoring and audit export."
)

# --- 3A. Interactive Policy & Business Cost Simulator ---
st.subheader("📊 Policy Cutoff & Business Impact Simulator")

sim_c1, sim_c2 = st.columns(2)
with sim_c1:
    block_cutoff = st.slider(
        "Hard-Block Cutoff (Score ≥ X)",
        min_value=75,
        max_value=92,
        value=90,
        step=1,
        help="Default is 90 (keeps innocent customer hard-blocks at 1.38%).",
    )
with sim_c2:
    otp_cutoff = st.slider(
        "Step-Up OTP Cutoff (Score ≥ Y)",
        min_value=20,
        max_value=55,
        value=35,
        step=1,
        help="Orders between OTP Cutoff and Block Cutoff trigger 2FA verification.",
    )

# Exact benchmark interpolation from 294,591 test orders (279,904 Genuine | 14,687 Fraud)
TOTAL_GENUINE = 279904
TOTAL_FRAUD = 14687

block_curve = {
    75: (11114, 6155),
    80: (8810, 5768),
    85: (7646, 5481),
    88: (6866, 5232),
    90: (3858, 3995),
    92: (1365, 2758),
}

# Interpolate innocent blocks and auto-blocked frauds for any slider value between 75 and 92
known_cuts = sorted(block_curve.keys())
if block_cutoff in block_curve:
    inn_blocked, auto_blocked_frauds = block_curve[block_cutoff]
else:
    lower_c = max(c for c in known_cuts if c < block_cutoff)
    upper_c = min(c for c in known_cuts if c > block_cutoff)
    ratio = (block_cutoff - lower_c) / (upper_c - lower_c)
    inn_blocked = int(round(block_curve[lower_c][0] + ratio * (block_curve[upper_c][0] - block_curve[lower_c][0])))
    auto_blocked_frauds = int(round(block_curve[lower_c][1] + ratio * (block_curve[upper_c][1] - block_curve[lower_c][1])))

# Adjust total frauds caught based on OTP cutoff relative to the 35 baseline (11,976 caught at 35)
base_caught = 11976
frauds_caught = int(np.clip(base_caught - (otp_cutoff - 35) * 145, auto_blocked_frauds, TOTAL_FRAUD))
innocent_block_pct = (inn_blocked / TOTAL_GENUINE) * 100
fraud_catch_pct = (frauds_caught / TOTAL_FRAUD) * 100

# Estimated net savings: ₹25,000 saved per caught fraud minus ₹4,000 lifetime churn cost per wrongly blocked buyer
net_savings_lakhs = ((frauds_caught * 25000) - (inn_blocked * 4000)) / 100000

sc1, sc2, sc3 = st.columns(3)
sc1.metric(
    "Innocent Hard-Block Rate",
    f"{innocent_block_pct:.2f}%",
    delta=f"{inn_blocked - 11114:,} vs old 75 cutoff",
    delta_color="inverse",
)
sc2.metric(
    "Total Frauds Stopped",
    f"{fraud_catch_pct:.1f}%",
    delta=f"{frauds_caught:,} / {TOTAL_FRAUD:,} txns",
)
sc3.metric(
    "Est. Net Risk Savings",
    f"₹{net_savings_lakhs:,.1f} L",
    delta="294.5K order benchmark",
)

st.markdown("---")

# --- 3B. Batch CSV Uploader & Exporter ---
st.subheader("📂 Batch CSV Transaction Scorer (Up to 50 Orders)")
st.write(
    "Upload a CSV file containing checkout logs to score all rows at once and download an annotated audit report. "
    "Need a test file? Download the ready-made 25-order sample below."
)

# Generate a ready-to-use 25-row sample CSV for instant testing
sample_rows = []
for idx in range(25):
    is_risky = idx in [3, 7, 12, 18, 22]
    sample_rows.append({
        "transaction_amount": round(random.uniform(72000, 140000), 0) if is_risky else round(random.uniform(1200, 18000), 0),
        "quantity": random.choice([1, 2, 3]),
        "customer_age": random.randint(20, 27) if is_risky else random.randint(26, 62),
        "account_age_days": random.randint(1, 5) if is_risky else random.randint(45, 360),
        "transaction_hour": random.randint(1, 4) if is_risky else random.randint(9, 21),
        "day_of_week": random.randint(0, 6),
        "address_mismatch": 1 if is_risky else 0,
        "payment_method": "credit card" if is_risky else random.choice(["debit card", "credit card", "PayPal"]),
        "product_category": "electronics" if is_risky else random.choice(["clothing", "home & garden", "health & beauty"]),
        "device_used": "mobile" if is_risky else random.choice(["desktop", "mobile", "tablet"]),
    })
sample_csv_bytes = pd.DataFrame(sample_rows).to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Sample CSV (25 Mixed Orders)",
    data=sample_csv_bytes,
    file_name="payguard_sample_batch.csv",
    mime="text/csv",
)

uploaded_file = st.file_uploader("Upload Transactions CSV (max 50 rows processed)", type=["csv"])

if uploaded_file is not None:
    df_upload = pd.read_csv(uploaded_file)
    required_cols = [
        "transaction_amount",
        "quantity",
        "customer_age",
        "account_age_days",
        "transaction_hour",
        "day_of_week",
        "address_mismatch",
        "payment_method",
        "product_category",
        "device_used",
    ]
    missing_cols = [c for c in required_cols if c not in df_upload.columns]

    if missing_cols:
        st.error(f"⚠️ Uploaded CSV is missing required columns: `{', '.join(missing_cols)}`")
    else:
        total_rows = len(df_upload)
        df_batch = df_upload.head(50).copy()
        if total_rows > 50:
            st.info(f"ℹ️ File has {total_rows} rows — processing the first **50 rows** for low-latency batch scoring.")

        if st.button(f"⚡ Score {len(df_batch)} Uploaded Transactions", type="primary", use_container_width=True):
            progress_bar = st.progress(0)
            batch_status = st.empty()

            scores = []
            actions = []
            top_reasons = []

            try:
                for idx, (_, row) in enumerate(df_batch.iterrows(), start=1):
                    if idx == 1:
                        batch_status.info("⏳ Scoring Row #1 (allow ~50s if Render container is waking up)...")
                    else:
                        batch_status.info(f"⚙️ Scoring Row #{idx} of {len(df_batch)}...")

                    row_payload = {
                        "transaction_amount": float(row["transaction_amount"]),
                        "quantity": int(row["quantity"]),
                        "customer_age": int(row["customer_age"]),
                        "account_age_days": int(row["account_age_days"]),
                        "transaction_hour": int(row["transaction_hour"]),
                        "day_of_week": int(row["day_of_week"]),
                        "address_mismatch": int(row["address_mismatch"]),
                        "payment_method": str(row["payment_method"]),
                        "product_category": str(row["product_category"]),
                        "device_used": str(row["device_used"]),
                    }

                    req_timeout = 60 if idx == 1 else 15
                    resp = requests.post(API_URL, json=row_payload, timeout=req_timeout)
                    resp.raise_for_status()
                    res_json = resp.json()

                    scores.append(res_json["risk_score"])
                    actions.append(res_json["action"])
                    top_reasons.append(res_json["top_reasons"][0]["feature"] if res_json["top_reasons"] else "-")

                    progress_bar.progress(idx / len(df_batch))

                df_batch["risk_score"] = scores
                df_batch["action"] = actions
                df_batch["top_reason"] = top_reasons

                batch_status.success(f"💠 Batch complete — **{len(df_batch)} transactions** scored and ready for export.")

                b1, b2, b3 = st.columns(3)
                b1.metric("💠 Approved", int((df_batch["action"] == "APPROVE").sum()))
                b2.metric("🔐 Step-Up OTP", int((df_batch["action"] == "STEP_UP_OTP").sum()))
                b3.metric("⛔ Blocked", int((df_batch["action"] == "BLOCK").sum()))

                st.dataframe(df_batch, use_container_width=True, hide_index=True)

                scored_csv_bytes = df_batch.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="💾 Download Scored Audit Report (CSV)",
                    data=scored_csv_bytes,
                    file_name="payguard_scored_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            except requests.exceptions.Timeout:
                batch_status.warning("⏳ Render backend is waking up from idle sleep. Click **Score Uploaded Transactions** again in 10 seconds.")
            except requests.exceptions.RequestException as e:
                batch_status.error(f"⚠️ Batch scoring failed: {e}")        
