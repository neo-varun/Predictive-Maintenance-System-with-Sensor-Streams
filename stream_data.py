import pandas as pd
import time
import json
from inference_pipeline import process_sensor_event

df = pd.read_csv("data/processed_dataset.csv")


def stream_data():

    for _, row in df.iterrows():

        sensor_event = {
            "timestamp": row["timestamp"],
            "machine_id": row["machine_id"],
            "temperature": row["temperature"],
            "vibration": row["vibration"],
            "pressure": row["pressure"],
        }

        print(json.dumps(sensor_event))

        process_sensor_event(sensor_event)

        time.sleep(0.5)


stream_data()
