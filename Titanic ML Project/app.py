from fastapi import FastAPI

from predictor import Predict
from schemas import Passenger

app= FastAPI(
    title="Titanic Survival API",
    version="1.0",
)

@app.get("/")
def home():

    return{
        "message":"Titanic Prediction API is running."
    }

@app.post("/predict")
def predict_survival(passenger:Passenger):

    result=Predict(passenger.model_dump())

    return result