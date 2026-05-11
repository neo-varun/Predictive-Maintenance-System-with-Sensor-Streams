import os
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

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
y = df["failure"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.05, eval_metric="logloss"
)

model.fit(X_train, y_train)

preds = model.predict(X_test)

print(classification_report(y_test, preds))

print("Accuracy:", accuracy_score(y_test, preds))
print("Precision:", precision_score(y_test, preds))
print("Recall:", recall_score(y_test, preds))
print("F1 Score:", f1_score(y_test, preds))

model.save_model("models/failure_predictor.json")

print("Failure Prediction Model Saved")
