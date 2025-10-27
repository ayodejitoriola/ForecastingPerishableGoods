from sklearn.metrics import root_mean_squared_error, mean_absolute_error, mean_absolute_percentage_error,r2_score
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from lightgbm import LGBMRegressor
import pandas as pd
import seaborn as sns 
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.linear_model import LinearRegression
import pickle
import json
import os

data=pd.read_csvdata= pd.read_csv(r"C:\Users\ayode\OneDrive - Planet Education Networks\Desktop\PerishableGoods\clean_data.csv")
data.head()

def model_performance_classification(model, predictors, target):

    # Make predictions
    y_pred = model.predict(predictors)

    # Compute metrics
    metrics = {
        "RMSE": float(root_mean_squared_error(y_test, y_pred)),
        "MAE": float(mean_absolute_error(y_test, y_pred)),
        "MAPE (%)": float(mean_absolute_percentage_error(y_test, y_pred) * 100),
        "R²": float(r2_score(y_test, y_pred))
    }

    print("\n✅ Model Performance:")
    for k, v in metrics.items():
        print(f"{k}: {v:.3f}")

    return metrics

x=data.drop(['Units_Sold','Product_ID','Supplier_ID', 'Store_ID'],  axis=1)
y=data['Units_Sold']

label_encoders = {}
for col in x.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    x[col] = le.fit_transform(x[col])
    label_encoders[col] = le

x = pd.get_dummies(x, drop_first=True)

x.to_csv(r'C:\Users\ayode\OneDrive - Planet Education Networks\Desktop\PerishableGoods\ForecastingPerishableGoods\train_clean_data.csv', index=False)

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=0)

RFR= RandomForestRegressor().fit(x_train, y_train)

#RFR_Model =model_performance_classification(RFR, x_train, y_train)
metrics = model_performance_classification(RFR, x_test, y_test)

# Save schema separately for Streamlit app
with open("RFR_model.pkl", "wb") as f:
    pickle.dump((RFR, list(x.columns)), f)

# Save schema with metrics
schema = {
    "features_columns": list(x.columns),
    "metrics": metrics
}
with open("schema.json", "w", encoding="utf-8") as f:
    json.dump(schema, f, indent=4)

print("\n Model and schema saved successfully in the 'model' folder.")