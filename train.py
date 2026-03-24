# ============================================
# MODEL TRAINING
# ============================================

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------
# 1️⃣ Load Preprocessed Data
# --------------------------------------------
X_train = pickle.load(open("X_train.pkl","rb"))
X_test = pickle.load(open("X_test.pkl","rb"))
y_train = pickle.load(open("y_train.pkl","rb"))
y_test = pickle.load(open("y_test.pkl","rb"))

print("Data loaded successfully")

# --------------------------------------------
# 2️⃣ Train Model
# --------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

print("Model training completed")
pickle.dump(model,open("model.pkl","wb"))

# --------------------------------------------
# 3️⃣ Prediction
# --------------------------------------------
y_pred = model.predict(X_test)

# --------------------------------------------
# 4️⃣ Evaluation
# --------------------------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n📊 Model Performance")
print("MAE :", round(mae,4))
print("MSE :", round(mse,4))
print("RMSE:", round(rmse,4))
print("R2 Score:", round(r2,4))
y_pred = model.predict(X_test)
# --------------------------------------------
# Actual vs Predicted Values
# --------------------------------------------
comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\nActual vs Predicted Values (First 20 rows):")
print(comparison.head(20))


# --------------------------------------------
# 5️⃣ Plot
# --------------------------------------------
plt.figure(figsize=(10,5))
plt.plot(y_test.values[:100], label="Actual")
plt.plot(y_pred[:100], label="Predicted")
plt.legend()
plt.title("Actual vs Predicted")
plt.show()

print("\n✅ Training completed")