import os
import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# 1. Load, Clean & Engineer Features (same exact pipeline as Step 4)
df = pd.read_csv("data/raw/Fraudulent_E-Commerce_Transaction_Data.csv")

median_age = df.loc[df["Customer Age"] >= 18, "Customer Age"].median()
df["Customer Age"] = np.where(df["Customer Age"] < 18, median_age, df["Customer Age"])

df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
df["address_mismatch"] = (df["Shipping Address"] != df["Billing Address"]).astype(int)
df["is_night"] = df["Transaction Hour"].between(0, 5).astype(int)
df["is_new_account"] = (df["Account Age Days"] <= 30).astype(int)
df["amount_per_item"] = df["Transaction Amount"] / df["Quantity"]
df["day_of_week"] = df["Transaction Date"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

df = df.sort_values("Transaction Date").reset_index(drop=True)
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:].copy()

num_features = [
    "Transaction Amount",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Transaction Hour",
    "address_mismatch",
    "is_night",
    "is_new_account",
    "amount_per_item",
    "day_of_week",
    "is_weekend",
]
cat_features = ["Payment Method", "Product Category", "Device Used"]

X_train = train_df[num_features + cat_features]
y_train = train_df["Is Fraudulent"]
X_test = test_df[num_features + cat_features]
y_test = test_df["Is Fraudulent"]

# 2. Train & Save Model Artifact for Production (Step 6)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                class_weight="balanced",
                random_state=42,
                verbose=-1,
            ),
        ),
    ]
)

model.fit(X_train, y_train)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/payguard_lgbm.joblib")
print("Saved trained model to models/payguard_lgbm.joblib\n")

# 3. Convert Probabilities to 0-100 Risk Scores & Apply Tiered Actions
risk_scores = np.round(model.predict_proba(X_test)[:, 1] * 100, 1)

def assign_action(score):
    if score >= 90:
        return "BLOCK"
    elif score >= 35:
        return "STEP_UP_OTP"
    else:
        return "APPROVE"

test_df["risk_score"] = risk_scores
test_df["action"] = [assign_action(s) for s in risk_scores]

print("=== TIERED DECISION BREAKDOWN (294591 TEST ORDERS) ===")
summary = pd.crosstab(
    test_df["action"],
    test_df["Is Fraudulent"].map({0: "Genuine", 1: "Actual_Fraud"}),
    margins=True,
)
print(summary, "\n")

total_frauds = (test_df["Is Fraudulent"] == 1).sum()
caught_frauds = ((test_df["Is Fraudulent"] == 1) & (test_df["action"] != "APPROVE")).sum()
innocent_blocked = ((test_df["Is Fraudulent"] == 0) & (test_df["action"] == "BLOCK")).sum()
total_innocent = (test_df["Is Fraudulent"] == 0).sum()

print(f"Total Frauds Caught (BLOCK + STEP-UP OTP): {caught_frauds}/{total_frauds} ({caught_frauds/total_frauds*100:.1f}%)")
print(f"Innocent Customers Hard-Blocked: {innocent_blocked}/{total_innocent} ({innocent_blocked/total_innocent*100:.2f}%)\n")
# 3B. Threshold Tuning: Find the exact BLOCK cutoff for <1.5% innocent hard-blocks
print("=== THRESHOLD TUNING TABLE (294,591 TEST ORDERS) ===")
print(f"{'Block Cutoff':<14} {'Innocent Blocked':<22} {'Auto-Blocked Frauds':<22} {'Total Frauds Caught (BLOCK+OTP)'}")
print("-" * 92)

for cutoff in [75, 80, 85, 88, 90, 92]:
    inn_blocked = ((test_df["Is Fraudulent"] == 0) & (test_df["risk_score"] >= cutoff)).sum()
    inn_pct = inn_blocked / total_innocent * 100

    auto_frauds = ((test_df["Is Fraudulent"] == 1) & (test_df["risk_score"] >= cutoff)).sum()
    total_caught = ((test_df["Is Fraudulent"] == 1) & (test_df["risk_score"] >= 35)).sum()
    caught_pct = total_caught / total_frauds * 100

    print(f"{cutoff:<14} {inn_blocked:>6}/{total_innocent} ({inn_pct:5.2f}%)   {auto_frauds:>6}/{total_frauds}           {total_caught:>6}/{total_frauds} ({caught_pct:5.1f}%)")
print()
# 4. SHAP Explainability: Generate Human-Readable Reason Codes
X_test_transformed = model.named_steps["preprocessor"].transform(X_test)
raw_feature_names = model.named_steps["preprocessor"].get_feature_names_out()
clean_names = [
    name.replace("num__", "").replace("cat__", "").replace("_", " ")
    for name in raw_feature_names
]

explainer = shap.TreeExplainer(model.named_steps["classifier"])
shap_values = explainer.shap_values(X_test_transformed)
if isinstance(shap_values, list):
    shap_values = shap_values[1]

def explain_order(row_idx):
    row_raw = X_test.iloc[row_idx]
    row_shap = shap_values[row_idx]
    score = test_df["risk_score"].iloc[row_idx]
    action = test_df["action"].iloc[row_idx]
    actual = "FRAUD" if y_test.iloc[row_idx] == 1 else "GENUINE"

    # Sort features by strongest impact (absolute SHAP value)
    top_indices = np.argsort(np.abs(row_shap))[::-1][:3]
    print(f"Order #{row_idx} | Actual: {actual} | Risk Score: {score}/100 -> Action: {action}")
    print(f"  Details: Amount=₹{row_raw['Transaction Amount'] * 84:,.2f}, AccountAge={row_raw['Account Age Days']}d, Hour={row_raw['Transaction Hour']}:00, Device={row_raw['Device Used']}")
    print("  Top 3 SHAP Reason Codes:")
    for idx in top_indices:
        direction = "INCREASED risk" if row_shap[idx] > 0 else "DECREASED risk"
        print(f"    - {clean_names[idx]}: {direction} (impact: {row_shap[idx]:+.2f})")
    print()

print("=== LIVE SHAP EXPLANATIONS ===")
# Pick one high-risk blocked order and one low-risk approved order
blocked_idx = np.where(test_df["action"] == "BLOCK")[0][0]
approved_idx = np.where(test_df["action"] == "APPROVE")[0][0]

explain_order(blocked_idx)
explain_order(approved_idx)
