import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
)

# 1. Load & Clean Data
df = pd.read_csv("data/raw/Fraudulent_E-Commerce_Transaction_Data_2.csv")

# Fix the impossible Customer Age bug we found in EDA (replace ages < 18 with median)
median_age = df.loc[df["Customer Age"] >= 18, "Customer Age"].median()
df["Customer Age"] = np.where(df["Customer Age"] < 18, median_age, df["Customer Age"])

# 2. Time-Aware Split (Sort by date: train on past 80%, test on future 20%)
df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
df = df.sort_values("Transaction Date").reset_index(drop=True)

split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:]

# 3. Select Features (drop raw unique IDs & target)
num_features = [
    "Transaction Amount",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Transaction Hour",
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

# 4. Build Preprocessing + Baseline Model Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        # class_weight="balanced" tells the model to pay extra attention to the rare fraud class
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ]
)

# 5. Train & Evaluate
model.fit(X_train, y_train)

# predict_proba gives the probability of fraud (0.0 to 1.0)
y_probs = model.predict_proba(X_test)[:, 1]
y_preds = model.predict(X_test)

roc_auc = roc_auc_score(y_test, y_probs)
pr_auc = average_precision_score(y_test, y_probs)

print(f"Train size: {len(train_df)} | Test size: {len(test_df)}")
print(f"Test Fraud Rate: {y_test.mean()*100:.2f}%\n")
print("=== BASELINE LOGISTIC REGRESSION RESULTS ===")
print(f"ROC-AUC : {roc_auc:.4f}")
print(f"PR-AUC  : {pr_auc:.4f}\n")
print(classification_report(y_test, y_preds, target_names=["Genuine (0)", "Fraud (1)"]))
