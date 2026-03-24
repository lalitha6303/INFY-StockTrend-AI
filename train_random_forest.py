import pickle
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load data
X_train = pickle.load(open("X_train.pkl","rb"))
X_test = pickle.load(open("X_test.pkl","rb"))
y_train = pickle.load(open("y_train.pkl","rb"))
y_test = pickle.load(open("y_test.pkl","rb"))

# Train model
model = RandomForestRegressor(n_estimators=100)

model.fit(X_train,y_train)

# Predict
y_pred = model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test,y_pred)
rmse = np.sqrt(mean_squared_error(y_test,y_pred))
r2 = r2_score(y_test,y_pred)

print("Random Forest Performance")
print("MAE:",mae)
print("RMSE:",rmse)
print("R2:",r2)

# Save model
pickle.dump(model,open("rf_model.pkl","wb"))

print("Random Forest model saved")