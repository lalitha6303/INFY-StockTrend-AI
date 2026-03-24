import pickle
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

X_train = pickle.load(open("X_train.pkl","rb"))
X_test = pickle.load(open("X_test.pkl","rb"))
y_train = pickle.load(open("y_train.pkl","rb"))
y_test = pickle.load(open("y_test.pkl","rb"))

model = GradientBoostingRegressor()

model.fit(X_train,y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test,y_pred)
rmse = np.sqrt(mean_squared_error(y_test,y_pred))
r2 = r2_score(y_test,y_pred)

print("Gradient Boosting Performance")
print("MAE:",mae)
print("RMSE:",rmse)
print("R2:",r2)

pickle.dump(model,open("gb_model.pkl","wb"))

print("Gradient Boosting model saved")