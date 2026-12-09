import requests
import streamlit as st
import os

try:
    API_URL = st.secrets["API_URL"]
except Exception:
    API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict") 

st.set_page_config(page_title="PayGuard Fraud Risk Engine", page_icon="🛡️", layout="centered")

st.title("🛡️ PayGuard — Real-Time Fraud Risk Scoring")
st.caption("Powered by LightGBM + SHAP Explainability + FastAPI (<50ms Scoring)")

# Quick 1-click test scenarios for demos
st.subheader("1. Choose a Quick Scenario or Customize Below")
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
    if st.button("🟢 Load Normal Daytime Order", use_container_width=True):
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
    if st.button("🔴 Load Suspicious Midnight Order", use_container_width=True):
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

# Transaction Input Form
st.subheader("2. Transaction Details")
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
        quantity = st.slider("Quantity", 1, 10, int(p["quantity"]))
        account_age = st.slider("Account Age (Days)", 1, 365, int(p["account_age"]))
        hour = st.slider("Transaction Hour (0–23)", 0, 23, int(p["hour"]))
        mismatch = st.selectbox(
            "Shipping != Billing Address?",
            options=[0, 1],
            index=int(p["mismatch"]),
            format_func=lambda x: "Yes (Mismatch)" if x == 1 else "No (Match)",
        )

    with c2:
        age = st.slider("Customer Age", 18, 90, int(p["age"]))
        day = st.selectbox(
            "Day of Week",
            options=[0, 1, 2, 3, 4, 5, 6],
            index=int(p["day"]),
            format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d],
        )
        payment_opts = ["credit card", "debit card", "PayPal", "bank transfer"]
        payment = st.selectbox("Payment Method", payment_opts, index=payment_opts.index(p["payment"]))

        cat_opts = ["electronics", "clothing", "home & garden", "health & beauty", "toys & games"]
        category = st.selectbox("Product Category", cat_opts, index=cat_opts.index(p["category"]))

        dev_opts = ["mobile", "desktop", "tablet"]
        device = st.selectbox("Device Used", dev_opts, index=dev_opts.index(p["device"]))

    submitted = st.form_submit_button("⚡ Score Transaction in Real Time", use_container_width=True)

# Call FastAPI and display results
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
        with st.spinner("Scoring transaction (takes ~50s on the first request if Render is waking up)..."):
            response = requests.post(API_URL, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()

        st.divider()
        st.subheader("3. Real-Time Risk Decision")

        m1, m2, m3 = st.columns(3)
        m1.metric("Risk Score", f"{result['risk_score']} / 100")
        m2.metric("Decision", result["action"])
        m3.metric("API Latency", f"{result['latency_ms']} ms")

        if result["action"] == "BLOCK":
            st.error("🚨 **BLOCKED:** High fraud probability detected. Transaction declined automatically.")
        elif result["action"] == "STEP_UP_OTP":
            st.warning("⚠️ **STEP-UP OTP REQUIRED:** Moderate risk detected. Send 6-digit SMS/App OTP to verify buyer.")
        else:
            st.success("✅ **APPROVED:** Low risk. Seamless checkout completed.")

        st.markdown("### 🔍 Top 3 SHAP Reason Codes (Why the AI decided this)")
        for r in result["top_reasons"]:
            icon = "🔺" if r["direction"] == "INCREASED risk" else "🔹"
            st.write(f"{icon} **{r['feature']}** — {r['direction']} (`{r['impact']:+.3f}`)")

    except requests.exceptions.Timeout:
        st.warning("⏳ Render server is still waking up. Wait 10 seconds and click **Score Transaction in Real Time** again.")
    except requests.exceptions.ConnectionError:
        st.error("❌ Could not connect to the FastAPI backend! Make sure your Render server is live.")
    except requests.exceptions.RequestException as e:
        st.error(f"❌ API Error: {e}")
