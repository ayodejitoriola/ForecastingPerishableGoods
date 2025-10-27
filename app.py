import streamlit as st
import pandas as pd
import pickle, json, os

# LOAD MODEL 
@st.cache_resource
def load_model():
    with open("model/RFR_model.pkl", "rb") as f:
        model, features = pickle.load(f)
    return model, features

# LOAD REAL SAMPLE DATA
@st.cache_data
def load_sample_data():
    # Load a small portion of the actual dataset used to train the model
    df = pd.read_csv(r"C:\Users\ayode\OneDrive - Planet Education Networks\Desktop\PerishableGoods\clean_data.csv")
    # Drop columns that were target or identifiers
    drop_cols = ['Units_Sold', 'Product_ID', 'Supplier_ID', 'Store_ID']
    df = df.drop(columns=[col for col in drop_cols if col in df.columns], errors='ignore')
    return df.head(10)  # Display first 10 rows as a sample


def app():
    st.title("Sales Volume Prediction App")
    st.write("Predict expected Units Sold using a trained RandomForestRegressor model and real sample data.")

    # Load model and feature schema
    model, features = load_model()

    #Option 1: Upload custom CSV
    uploaded_file = st.file_uploader("Upload a CSV file for prediction", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.subheader("Uploaded Data Preview")
        st.dataframe(df.head())

        # Ensure correct feature alignment
        for col in features:
            if col not in df.columns:
                df[col] = 0
        X = df[features]

        # Make predictions
        preds = model.predict(X)
        df["Predicted_Units_Sold"] = preds

        st.subheader("Prediction Results")
        st.dataframe(df[["Predicted_Units_Sold"]])


    st.markdown("---")

    # ---- Option 2: Use Real Sample Data ----
    st.subheader("Try with Built-in Sample Data")

    if st.button("Use Built-in Data Sample"):
        df_sample = load_sample_data()
        st.write("### Sample Data Preview")
        st.dataframe(df_sample)

        # Align with model features
        for col in features:
            if col not in df_sample.columns:
                df_sample[col] = 0
        X_sample = df_sample[features]

        # Predict
        preds = model.predict(X_sample)
        df_sample["Predicted_Units_Sold"] = preds

        st.success("✅ Predictions generated successfully!")
        st.dataframe(df_sample[["Predicted_Units_Sold"]])


    st.markdown("---")
    st.info("You can upload your own CSV to see custom predictions or use the built-in sample data to test quickly.")

# RUN APP 
if __name__ == "__main__":
    app()