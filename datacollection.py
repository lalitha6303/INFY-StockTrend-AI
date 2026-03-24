# ==============================
# MILESTONE 1
# Data Collection & Inspection
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------
# 1️⃣ Data Collection
# ------------------------------
df = pd.read_csv(r"C:\Users\ASUS\Desktop\stockMarket_AiPred\INFY.csv")

print("Dataset loaded successfully")
print("Shape:", df.shape)

# ------------------------------
# 2️⃣ Basic Inspection
# ------------------------------
print("\nColumn names:")
print(df.columns)

print("\nData types:")
print(df.dtypes)

print("\nFirst 5 rows:")
print(df.head())

# ------------------------------
# 3️⃣ Duplicate Check
# ------------------------------
duplicates = df.duplicated().sum()
print("\nNumber of duplicate rows:", duplicates)

# (Optional: only report, not mandatory to drop in M1)

# ------------------------------
# 4️⃣ Missing Value Analysis
# ------------------------------
print("\nMissing values in each column:")
print(df.isna().sum())

# ------------------------------
# 5️⃣ Outlier Detection (Visualization only)
# ------------------------------
plt.figure(figsize=(6,4))
sns.boxplot(x=df['Close'])
plt.title("Outlier Detection for Close Price")
plt.show()

print("\nMilestone 1 completed: Data inspected successfully.")
# ==============================

print("\nPreprocessing completed successfully!")
