import pandas as pd
import joblib

from sklearn import linear_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# Load dataset
data = pd.read_csv("data\\calories.csv")

# Convert Gender to numeric
data["Gender"] = data["Gender"].map({
    "male": 0,
    "female": 1
})

# Features
X = data[[
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp"
]]

# Target
y = data["Calories"]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Create model
lr = linear_model.LinearRegression()

# Train
lr.fit(X_train, y_train)

# Predict
y_pred = lr.predict(X_test)

# Evaluate
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

print("=" * 40)
print("Model Evaluation")
print("=" * 40)
print(f"R² Score : {r2:.4f}")   # The model explains 96.73% of the variation in calories burned.
print(f"MAE      : {mae:.4f}")  # On average, predictions are off by only 8.44 calories.
print(f"MSE      : {mse:.4f}")  #
print(f"RMSE     : {rmse:.4f}") # Larger errors are still relatively small (RMSE ≈ 11.5).
print("=" * 40)

print("Intercept:", lr.intercept_) # Intercept: 460.48847869007847

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": lr.coef_
})
print(coefficients)

print("****************** SCORE **************************")
print(f"Training Score: {lr.score(X_train, y_train):.4f}")
print(f"Testing Score : {lr.score(X_test, y_test):.4f}")
print("***************************************************")

metrics = {
    "r2_score": r2,
    "mae": mae,
    "mse": mse,
    "rmse": rmse
}

# Save model
joblib.dump(metrics, "model\\metrics.pkl")
joblib.dump(lr, "model\\lr_calories.pkl")
print(" Model Saved ")