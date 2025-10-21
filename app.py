#import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit
import pickle

def load_model():
    with open("model/RFR_model.pkl", "rb") as file:
        model, features = pickle.load(file)
    return model, features

def app():
    st.title("📈 Sales Volume Prediction")
    st.write("Predict Units Sold using a pre-trained RandomForestRegressor model.")

    model, features = load_model()

    # Upload new data for prediction
    uploaded_file = st.file_uploader("Upload new data (.csv)", type=['csv'])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.subheader("Uploaded Data Preview")
        st.dataframe(df.head())

        # Ensure all required features exist
        for col in features:
            if col not in df.columns:
                df[col] = 0  # Fill missing features with 0

        # Predict
        preds = model.predict(df[features])
        df['Predicted_Units_Sold'] = preds

        st.subheader("Predictions")
        st.dataframe(df[['Predicted_Units_Sold']])
        st.line_chart(df['Predicted_Units_Sold'])

if __name__ == "__main__":
    app()