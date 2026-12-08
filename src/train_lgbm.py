import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
)
from lightgbm import LGBMClassifier

# 1. Load & Clean Data
df = pd.read_csv("data/raw/Fraudulent_E-Commerce_Transaction_Data_2.csv")

median_age = df.loc[df["Customer Age"] >= 18, "Customer Age"].median()
df["Customer Age"] = np.where(df["Customer Age"] < 18, median_age, df["Customer Age"])

# 2. Feature Engineering (Create Smarter Clues)
df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
df["address_mismatch"] = (df["Shipping Address"] != df["Billing Address"]).astype(int)
df["is_night"] = df["Transaction Hour"].between(0, 5).astype(int)
df["is_new_account"] = (df["Account Age Days"] <= 30).astype(int)
df["amount_per_item"] = df["Transaction Amount"] / df["Quantity"]
df["day_of_week"] = df["Transaction Date"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# 3. Same Time-Aware Split (80% Past, 20% Future — 100% Fair Comparison!)
df = df.sort_values("Transaction Date").reset_index(drop=True)
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:]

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
cat_features = [
    "Payment Method",
    "Product Category",
    "Device Used",
]

X_train = train_df[num_features + cat_features]
y_train = train_df["Is Fraudulent"]

X_test = test_df[num_features + cat_features]
y_test = test_df["Is Fraudulent"]

# 4. Build LightGBM Pipeline (Trees don't need StandardScaler!)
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

# 5. Train & Evaluate
model.fit(X_train, y_train)

y_probs = model.predict_proba(X_test)[:, 1]
y_preds = model.predict(X_test)

roc_auc = roc_auc_score(y_test, y_probs)
pr_auc = average_precision_score(y_test, y_probs)

print("=== LIGHTGBM + FEATURE ENGINEERING RESULTS ===")
print(f"ROC-AUC : {roc_auc:.4f}  (Baseline was 0.7591)")
print(f"PR-AUC  : {pr_auc:.4f}  (Baseline was 0.3129)\n")
print(classification_report(y_test, y_preds, target_names=["Genuine (0)", "Fraud (1)"]))

# 6. See Which Clues Mattered Most
feature_names = model.named_steps["preprocessor"].get_feature_names_out()
importances = model.named_steps["classifier"].feature_importances_
imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
print("=== TOP 8 MOST IMPORTANT CLUES ===")
print(imp_df.sort_values("importance", ascending=False).head(8).to_string(index=False))
