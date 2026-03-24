# ============================================
# MILESTONE 2: Data Treatment & Preparation
# ============================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import pickle

# --------------------------------------------
# 1️⃣ Load Dataset
# --------------------------------------------
df = pd.read_csv("INFY.csv")

print("Original shape:", df.shape)

# --------------------------------------------
# 2️⃣ Remove Duplicates
# --------------------------------------------
df.drop_duplicates(inplace=True)

# --------------------------------------------
# 3️⃣ Handle Missing Values
# --------------------------------------------
df.ffill(inplace=True)
df.dropna(inplace=True)

# --------------------------------------------
# 4️⃣ Outlier Removal (IQR)
# --------------------------------------------
Q1 = df['Close'].quantile(0.25)
Q3 = df['Close'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df['Close'] >= lower) & (df['Close'] <= upper)]

# --------------------------------------------
# 5️⃣ Feature Engineering
# --------------------------------------------
df['Daily_Return'] = df['Close'].pct_change()
df['MA7'] = df['Close'].rolling(7).mean()
df['MA30'] = df['Close'].rolling(30).mean()

df.dropna(inplace=True)

# --------------------------------------------
# 6️⃣ Target Variable
# --------------------------------------------
df['Target'] = df['Close'].shift(-1)
df.dropna(inplace=True)

# --------------------------------------------
# 7️⃣ Feature Selection
# --------------------------------------------
features = [
    'Open','High','Low','Close','Volume',
    'Daily_Return','MA7','MA30'
]

X = df[features]
y = df['Target']

# --------------------------------------------
# 8️⃣ Scaling
# --------------------------------------------
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# --------------------------------------------
# 9️⃣ Train-Test Split
# --------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, shuffle=False
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# --------------------------------------------
# 🔟 Save files (.pkl)
# --------------------------------------------

pickle.dump(X_train, open("X_train.pkl","wb"))
pickle.dump(X_test, open("X_test.pkl","wb"))
pickle.dump(y_train, open("y_train.pkl","wb"))
pickle.dump(y_test, open("y_test.pkl","wb"))
pickle.dump(scaler, open("scaler.pkl","wb"))

print("\n✅ Preprocessing completed and data saved as .pkl files")