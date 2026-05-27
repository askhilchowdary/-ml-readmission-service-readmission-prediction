
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="Readmission Prediction API")

model = joblib.load("artifacts/model.pkl")

class PatientData(BaseModel):
    race: str
    gender: str
    age: str
    time_in_hospital: int
    num_lab_procedures: int
    num_medications: int
    number_outpatient: int
    number_emergency: int
    number_inpatient: int
    diag_1: str

@app.get("/")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: PatientData):
    input_df = pd.DataFrame([data.dict()])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    return {
        "prediction": int(prediction),
        "probability": round(float(probability), 4)
    }
