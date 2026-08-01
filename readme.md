# Calories Prediction using Multivariate Linear Regression

A machine learning project that predicts calories burned
based on gender, age, height, weight, exercise duration,
heart rate and body temperature.

# Deployed On Streamlit

https://caloriespredictionml-fs8wheprpzr7w8trgnmkqs.streamlit.app/

<!-- ...
...
....
....
....
...
.. -->

## Features

- Multivariate Linear Regression
- Model evaluation
- FastAPI REST API
- HTML/CSS/JavaScript frontend
- Body temperature validation
- Pre-trained model included

## Model Performance

R² Score: 96.73%
MAE: 8.44 calories
RMSE: 11.49 calories

## Requirements

Python 3.x

## Installation

pip install -r requirements.txt

## Run the API

cd backend

python -m uvicorn main:app --reload

Open:

http://127.0.0.1:8000/

## Retrain the model

python train.py
