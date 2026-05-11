import os
import sys
import subprocess
import streamlit as st
import pandas as pd

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

if not os.path.exists("data/predictive_maintenance_dataset.csv"):
    subprocess.run([sys.executable, "generate_dataset.py"])

if not os.path.exists("data/processed_dataset.csv"):
    subprocess.run([sys.executable, "preprocess.py"])

if not os.path.exists("models/failure_predictor.json"):
    subprocess.run([sys.executable, "train_failure_model.py"])

if not os.path.exists("models/rul_predictor.json"):
    subprocess.run([sys.executable, "train_rul_model.py"])

if not os.path.exists("data/anomaly_output.csv"):
    subprocess.run([sys.executable, "anomaly_detection.py"])

df = pd.read_csv("data/processed_dataset.csv")

st.set_page_config(page_title="Predictive Maintenance Dashboard", layout="wide")

st.title("Predictive Maintenance Dashboard - Sensor Monitoring")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Temperature Sensor")
    st.line_chart(df[["temperature"]], width="stretch")

with col2:
    st.markdown("### Vibration Sensor")
    st.line_chart(df[["vibration"]], width="stretch")

col3, col4 = st.columns(2)

with col3:
    st.markdown("### Pressure Sensor")
    st.line_chart(df[["pressure"]], width="stretch")

with col4:
    st.markdown("### Machine Failure Count")

    machine_stats = df.groupby("machine_id")["failure"].sum()

    st.bar_chart(machine_stats, width="stretch")

failure_count = df["failure"].sum()

st.metric("Total Failures Detected", int(failure_count))
