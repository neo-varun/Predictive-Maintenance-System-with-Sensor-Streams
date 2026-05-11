import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

os.makedirs("data", exist_ok=True)

np.random.seed(42)

rows = 15000
machines = ["M1", "M2", "M3", "M4"]

data = []

start_time = datetime.now()

for i in range(rows):

    machine_id = np.random.choice(machines)

    timestamp = start_time + timedelta(seconds=i)

    temperature = np.random.normal(70, 5)
    vibration = np.random.normal(0.3, 0.08)
    pressure = np.random.normal(30, 3)

    failure = 0

    if np.random.rand() < 0.05:
        temperature += np.random.uniform(15, 30)
        vibration += np.random.uniform(0.4, 0.8)
        pressure += np.random.uniform(10, 20)

    if temperature > 95 or vibration > 0.9 or pressure > 50:
        failure = 1

    rul = max(
        0, 100 - ((temperature - 70) * 0.8 + vibration * 50 + (pressure - 30) * 0.5)
    )

    data.append(
        [
            timestamp,
            machine_id,
            round(temperature, 2),
            round(vibration, 3),
            round(pressure, 2),
            failure,
            round(rul, 2),
        ]
    )

df = pd.DataFrame(
    data,
    columns=[
        "timestamp",
        "machine_id",
        "temperature",
        "vibration",
        "pressure",
        "failure",
        "RUL",
    ],
)

for col in ["temperature", "vibration", "pressure"]:
    mask = np.random.rand(len(df)) < 0.01
    df.loc[mask, col] = np.nan

df.to_csv("data/predictive_maintenance_dataset.csv", index=False)

print(df.head())
print("Dataset Created Successfully")
