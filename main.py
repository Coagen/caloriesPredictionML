from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import joblib

app = FastAPI()
model=joblib.load('model\\lr_calories.pkl')
metrics = joblib.load("model\\metrics.pkl")
app.mount(
    "/frontend",
    StaticFiles(directory="frontend"),
    name="frontend"
)
class CaloriesRequest(BaseModel):
    Gender: int
    Age: float
    Height: float
    Weight: float
    Duration: float
    Heart_Rate: float
    Body_Temp: float


@app.get("/")
def home():
    return FileResponse("frontend/index.html")

@app.post("/predict")
def predict_calories(data:CaloriesRequest ):
    input_data=[[
        data.Gender,
        data.Age,
        data.Height,
        data.Weight,
        data.Duration,
        data.Heart_Rate,
        data.Body_Temp,
    ]]
    prediction=model.predict(input_data)

    return {
        "prediction": round(float(prediction[0]), 2),
        "model_performance": {
            "r2_score": round(metrics["r2_score"] * 100, 2),
            "mae": round(metrics["mae"], 2),
            "rmse": round(metrics["rmse"], 2)
        }
    }
