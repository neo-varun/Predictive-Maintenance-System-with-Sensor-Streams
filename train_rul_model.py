import os
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/processed_dataset.csv")

features = [
    "temperature",
    "vibration",
    "pressure",
    "temp_mean",
    "vib_mean",
    "pressure_mean",
]

X = df[features]
y = df["RUL"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05)

model.fit(X_train, y_train)

preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)

print("MAE:", mae)

model.save_model("models/rul_predictor.json")

print("RUL Model Saved")
