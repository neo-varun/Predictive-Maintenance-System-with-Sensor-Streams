from river.drift import ADWIN

drift_detector = ADWIN()


def retrain_model():

    print("Collecting recent data...")
    print("Training new model...")
    print("Evaluating model...")
    print("Deploying updated model...")


def monitor_drift(value):

    drift_detector.update(value)

    if drift_detector.drift_detected:
        print("DATA DRIFT DETECTED")
        retrain_model()
