import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("dataset/train.csv")

# Features
x = data[["GrLivArea", "BedroomAbvGr", "FullBath"]]

# Target
y = data["SalePrice"]

# Create model
model = LinearRegression()

# Train model
model.fit(x, y)

# New house data
sample_house = pd.DataFrame({
    "GrLivArea": [2000],
    "BedroomAbvGr": [3],
    "FullBath": [2]
})

# Prediction
prediction = model.predict(sample_house)

# Output
print("Predicted House Price:", prediction)