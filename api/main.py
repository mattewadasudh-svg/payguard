import time
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel, Field

model = joblib.load("models/payguard_lgbm.joblib")
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]
explainer = shap.TreeExplainer(classifier)

raw_feature_names=preprocessor.get_feature_names_out()
clean_names = [
    name.replace("num__", "").replace("cat__", "").replace("_", " ")
    for name in raw_feature_names
]

app = FastAPI(
    title="PayGuard Real-Time Fraud Risk API",
    description="Scores e-commerce transactions in <50ms with SHAP reason codes.",
    version="1.0.0",
)

class TransactionRequest(BaseModel):
    transaction_amount: float = Field(..., gt=0, example=95000.0, description="Amount in INR (₹)")
    quantity: int = Field(..., ge=1, example=1)
    customer_age: int = Field(..., ge=18, le=120, example=26)
    account_age_days: int = Field(..., ge=0, example=5)
    transaction_hour: int = Field(..., ge=0, le=23, example=2)
    day_of_week: int = Field(..., ge=0, le=6, example=6)
    address_mismatch: int = Field(..., ge=0, le=1, example=1)
    payment_method: str = Field(..., example="credit card")
    product_category: str = Field(..., example="electronics")
    device_used: str = Field(..., example="mobile")
    
    
def assign_action(score: float) -> str:
    if score >= 90:
        return "BLOCK"
    elif score >= 35:
        return "STEP_UP_OTP"
    return "APPROVE"


@app.get("/")
def health_check():
    return {"status": "online", "model": "LightGBM + SHAP"}
    
    
@app.post("/predict")
def predict_fraud(txn: TransactionRequest):
    start_time = time.perf_counter()

    # Normalize INR (₹) to the model's training currency scale
    normalized_amount = txn.transaction_amount / 84.0

    # Compute engineered features
    is_night = 1 if 0 <= txn.transaction_hour <= 5 else 0
    is_new_account = 1 if txn.account_age_days <= 30 else 0
    amount_per_item = normalized_amount / txn.quantity
    is_weekend = 1 if txn.day_of_week >= 5 else 0

    input_df = pd.DataFrame(
        [
            {
                "Transaction Amount": normalized_amount,
                "Quantity": txn.quantity,
                "Customer Age": txn.customer_age,
                "Account Age Days": txn.account_age_days,
                "Transaction Hour": txn.transaction_hour,
                "address_mismatch": txn.address_mismatch,
                "is_night": is_night,
                "is_new_account": is_new_account,
                "amount_per_item": amount_per_item,
                "day_of_week": txn.day_of_week,
                "is_weekend": is_weekend,
                "Payment Method": txn.payment_method,
                "Product Category": txn.product_category,
                "Device Used": txn.device_used,
            }
        ]
    )

    # 4. Predict Risk Score (0-100)
    prob = float(model.predict_proba(input_df)[0, 1])
    risk_score = round(prob * 100, 1)
    action = assign_action(risk_score)

    # 5. Generate Top 3 SHAP Reason Codes
    X_transformed = preprocessor.transform(input_df)
    shap_vals = explainer.shap_values(X_transformed)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    row_shap = shap_vals[0]

    top_indices = np.argsort(np.abs(row_shap))[::-1][:3]
    reasons = []
    for idx in top_indices:
        impact = float(row_shap[idx])
        reasons.append(
            {
                "feature": clean_names[idx],
                "direction": "INCREASED risk" if impact > 0 else "DECREASED risk",
                "impact": round(impact, 3),
            }
        )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return {
        "risk_score": risk_score,
        "action": action,
        "latency_ms": latency_ms,
        "top_reasons": reasons,
    }  
    
    
    
    
    
