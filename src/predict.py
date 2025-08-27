import pandas as pd
import pickle

# ----- Load Test Data -----
test_data = pd.read_csv("data/test.csv")

# Same features jo train.py me use kiye the
features = ["GrLivArea", "BedroomAbvGr", "FullBath", "GarageCars", "YearBuilt"]

X_test = test_data[features]

# ----- Handle Missing Values -----
X_test = X_test.fillna(X_test.median())   # missing values ko median se bhar rahe hain

# ----- Load Trained Model -----
with open("models/house_model.pkl", "rb") as f:
    model = pickle.load(f)

# ----- Predict -----
predictions = model.predict(X_test)

# ----- Save Predictions -----
output = pd.DataFrame({
    "Id": test_data["Id"],     # Kaggle style
    "SalePrice": predictions
})

output.to_csv("data/predict.csv", index=False)

print("✅ Predictions saved to data/predict.csv")
