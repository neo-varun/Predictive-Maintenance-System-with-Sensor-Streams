import numpy as np
import time
import xgboost as xgb
from drift_detection import monitor_drift

failure_model = xgb.XGBClassifier()
failure_model.load_model("models/failure_predictor.json")

rul_model = xgb.XGBRegressor()
rul_model.load_model("models/rul_predictor.json")


def trigger_alert(machine_id, probability, rul):

    print("\n========================")
    print("ALERT GENERATED")
    print("========================")

    print(f"Machine: {machine_id}")
    print(f"Failure Probability: {probability:.2f}")
    print(f"Estimated RUL: {rul:.2f}")


def process_sensor_event(event):

    features = np.array(
        [
            [
                event["temperature"],
                event["vibration"],
                event["pressure"],
                event["temperature"],
                event["vibration"],
                event["pressure"],
            ]
        ]
    )

    start = time.time()

    probability = failure_model.predict_proba(features)[0][1]

    rul = rul_model.predict(features)[0]

    latency = time.time() - start

    print("\n========================")
    print(f"Machine: {event['machine_id']}")
    print(f"Temperature: {event['temperature']}")
    print(f"Vibration: {event['vibration']}")
    print(f"Pressure: {event['pressure']}")
    print(f"Failure Probability: {probability:.2f}")
    print(f"Estimated RUL: {rul:.2f}")
    print(f"Latency: {latency:.4f} sec")

    monitor_drift(event["temperature"])

    if probability > 0.8 or rul < 10:
        trigger_alert(event["machine_id"], probability, rul)
