import os
import pandas as pd
from sklearn.ensemble import IsolationForest

os.makedirs("data", exist_ok=True)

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

iso = IsolationForest(contamination=0.02, random_state=42)

df["anomaly"] = iso.fit_predict(X)

print(df["anomaly"].value_counts())

df.to_csv("data/anomaly_output.csv", index=False)

print("Anomaly Detection Completed")
