import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️"
)

st.title("🛡️ Digital Payment Fraud Detection")

model_path = "artifacts/fraud_model.joblib"

if not os.path.exists(model_path):
    st.error("Model not found. Run train_model.py first.")
    st.stop()

model = joblib.load(model_path)

st.write("Upload your transaction CSV file.")

uploaded_file = st.file_uploader(
    "Upload CSV",
    type=["csv"]
)

features = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    missing = [col for col in features if col not in df.columns]

    if missing:
        st.error("Missing columns: " + ", ".join(missing))
        st.stop()

    probabilities = model.predict_proba(df[features])[:, 1]

    df["Fraud_Probability"] = probabilities
    df["Prediction"] = (probabilities >= 0.5).astype(int)

    df["Status"] = df["Prediction"].map({
        0: "Legitimate",
        1: "Potential Fraud"
    })

    st.metric("Total Transactions", len(df))

    st.metric(
        "Potential Fraud Transactions",
        int(df["Prediction"].sum())
    )

    st.subheader("Transaction Results")

    st.dataframe(df, use_container_width=True)

    st.download_button(
        "Download Results",
        df.to_csv(index=False),
        "fraud_results.csv",
        "text/csv"
    )