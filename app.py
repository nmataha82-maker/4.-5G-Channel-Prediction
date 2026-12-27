import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="5G Channel Prediction", page_icon="📡", layout="wide")

st.title("📡 AI-Based Channel Prediction")
st.subheader("High-Speed 5G Communication")

st.write("""
This project uses an LSTM neural network to predict
the next wireless channel power measurement.
""")

st.divider()

st.header("Model Performance")

col1, col2, col3 = st.columns(3)
col1.metric("MAE", "2.653 dB")
col2.metric("RMSE", "2.719 dB")
col3.metric("AI Model", "LSTM")

st.divider()

st.header("Actual vs Predicted Channel Power")

try:
    data = pd.read_csv("5G_Channel_Prediction_Results.csv")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(data["Actual Power (dBW)"], label="Actual Power")
    ax.plot(data["Predicted Power (dBW)"], label="Predicted Power", linestyle="--")
    ax.set_xlabel("Test Samples")
    ax.set_ylabel("Power (dBW)")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

except FileNotFoundError:
    st.warning("Prediction results CSV file has not been uploaded yet.")

st.divider()

st.header("Project Information")
st.write("**Dataset:** ASU Campus 3.5 GHz")
st.write("**Model:** Long Short-Term Memory (LSTM)")
st.write("**Input:** Previous 10 channel-power measurements")
st.write("**Output:** Next predicted channel-power measurement")
st.write("**Training:** 70% | **Validation:** 15% | **Testing:** 15%")

st.success("Model evaluation completed.")
