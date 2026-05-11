import pandas as pd
from scipy.signal import savgol_filter

df = pd.read_csv("data/predictive_maintenance_dataset.csv")

df.ffill(inplace=True)

df["temperature"] = savgol_filter(df["temperature"], 7, 2)
df["vibration"] = savgol_filter(df["vibration"], 7, 2)
df["pressure"] = savgol_filter(df["pressure"], 7, 2)

df["temp_mean"] = df["temperature"].rolling(5).mean()
df["vib_mean"] = df["vibration"].rolling(5).mean()
df["pressure_mean"] = df["pressure"].rolling(5).mean()

df.bfill(inplace=True)

df.to_csv("data/processed_dataset.csv", index=False)

print("Preprocessing Completed")
