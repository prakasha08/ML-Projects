import pandas as pd

df = pd.read_csv(
    "data/house_price_data.csv"
)

X = df[
[
    "area",
    "rooms",
    "location_score",
    "house_age",
    "parking"
]
]
y = df["price"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

from sklearn.linear_model import LinearRegression

linear_model = LinearRegression()

linear_model.fit(
    X_train,
    y_train
)

linear_pred = linear_model.predict(
    X_test
)

from sklearn.metrics import (
    mean_squared_error,
    r2_score
)

import numpy as np

linear_mse = mean_squared_error(
    y_test,
    linear_pred
)

linear_rmse = np.sqrt(
    linear_mse
)

linear_r2 = r2_score(
    y_test,
    linear_pred
)

print("Linear Regression")

print("MSE:", linear_mse)

print("RMSE:", linear_rmse)

print("R2:", linear_r2)

from sklearn.linear_model import Ridge

ridge_model = Ridge(
    alpha=1
)

ridge_model.fit(
    X_train,
    y_train
)

ridge_pred = ridge_model.predict(
    X_test
)

ridge_mse = mean_squared_error(
    y_test,
    ridge_pred
)

ridge_r2 = r2_score(
    y_test,
    ridge_pred
)

print("\nRidge")

print("MSE:", ridge_mse)

print("R2:", ridge_r2)

from sklearn.linear_model import Lasso

lasso_model = Lasso(
    alpha=1
)

lasso_model.fit(
    X_train,
    y_train
)

lasso_pred = lasso_model.predict(
    X_test
)

lasso_mse = mean_squared_error(
    y_test,
    lasso_pred
)

lasso_r2 = r2_score(
    y_test,
    lasso_pred
)

print("\nLasso")

print("MSE:", lasso_mse)

print("R2:", lasso_r2)

print("\nLinear Coefficients")
print(linear_model.coef_)

print("\nRidge Coefficients")
print(ridge_model.coef_)

print("\nLasso Coefficients")
print(lasso_model.coef_)


import joblib
import os

os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    linear_model,
    "models/linear_model.pkl"
)

joblib.dump(
    ridge_model,
    "models/ridge_model.pkl"
)

joblib.dump(
    lasso_model,
    "models/lasso_model.pkl"
)

print("\nModels Saved")