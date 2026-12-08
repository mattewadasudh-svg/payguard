import pandas as pd

# 1. Load the dataset
df = pd.read_csv("data/raw/Fraudulent_E-Commerce_Transaction_Data_2.csv")

print("=== 1. FIRST 3 ROWS ===")
print(df.head(3))

print("\n=== 2. DATA TYPES & MISSING VALUES ===")
info_df = pd.DataFrame({
    "dtype": df.dtypes,
    "missing_count": df.isnull().sum(),
    "unique_values": df.nunique()
})
print(info_df)

print("\n=== 3. CLASS BALANCE (FRAUD vs GENUINE) ===")
counts = df["Is Fraudulent"].value_counts()
percents = df["Is Fraudulent"].value_counts(normalize=True) * 100
print(pd.DataFrame({"count": counts, "percent": percents.round(2)}))

print("\n=== 4. NUMERIC SUMMARY (CHECK FOR WEIRD VALUES) ===")
print(df.describe().T[["min", "mean", "50%", "max"]].round(2))

print("\n=== 5. QUICK FRAUD CLUES (FRAUD vs GENUINE AVERAGES) ===")
df["address_mismatch"] = (df["Shipping Address"] != df["Billing Address"]).astype(int)
clues = df.groupby("Is Fraudulent")[[
    "Transaction Amount",
    "Account Age Days",
    "Transaction Hour",
    "Customer Age",
    "address_mismatch"
]].mean().round(2)
print(clues)
