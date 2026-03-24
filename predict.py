import pickle
import numpy as np

model = pickle.load(open("model.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))

# new stock values
data = [[1750,1765,1740,1758,4500000,0.01,1752,1745]]

data_scaled = scaler.transform(data)

prediction = model.predict(data_scaled)

print("Predicted next day price:",prediction[0])