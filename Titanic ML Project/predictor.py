import joblib
import pandas as pd

pipeline = joblib.load("model/pipeline.pkl")

def Predict(data: dict):
    df = pd.DataFrame([data])

    prediction = pipeline.predict(df)[0]
    prediction_proba = pipeline.predict_proba(df)[0]

    return {
        "prediction": int(prediction),
        "probability": {
            "No Survival": float(prediction_proba[0]),
            "Survival": float(prediction_proba[1])
        }
    }