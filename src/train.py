import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import os

# ----- Load Data -----
data = pd.read_csv("data/train.csv")

# ----- Features & Target -----
# Features tum apne hisaab se badha bhi sakte ho
features = ["GrLivArea", "BedroomAbvGr", "FullBath", "GarageCars", "YearBuilt"]
X = data[features]
y = data["SalePrice"]

# ----- Train-Test Split -----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----- Model Training -----
model = LinearRegression()
model.fit(X_train, y_train)

# ----- Evaluation -----
y_pred = model.predict(X_test)
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# ----- Save Model -----
os.makedirs("models", exist_ok=True)
with open("models/house_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model training complete! Model saved to models/house_model.pkl")
