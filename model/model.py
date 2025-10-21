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

data=pd.read_csvdata= pd.read_csv(r"C:\Users\ayode\OneDrive - Planet Education Networks\Desktop\PerishableGoods\clean_data.csv")
data.head()

def model_performance_classification(model, predictors, target):

    # Make predictions
    y_pred = model.predict(predictors)

    # Compute metrics
    rmse = root_mean_squared_error(target, y_pred)
    mae = mean_absolute_error(target, y_pred)
    mape = mean_absolute_percentage_error(target, y_pred)
    r2 = r2_score(target, y_pred)

    # Wrap values in lists to avoid scalar DataFrame error
    df_perf = pd.DataFrame({
        "RMSE": [rmse],
        "MAE": [mae],
        "MAPE": [mape*100],
        "R²": [r2]
    })

    return df_perf

x=data.drop(['Units_Sold','Product_ID','Supplier_ID', 'Store_ID'],  axis=1)
y=data['Units_Sold']

label_encoders = {}
for col in x.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    x[col] = le.fit_transform(x[col])
    label_encoders[col] = le

x = pd.get_dummies(x, drop_first=True)

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=0)

RFR= RandomForestRegressor().fit(x_train, y_train)

RFR_Model =model_performance_classification(RFR, x_train, y_train)

with open('RFR_model.pkl', 'wb') as file:
    pickle.dump((RFR_Model, x), file)