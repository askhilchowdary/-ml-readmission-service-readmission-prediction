
import joblib
import pandas as pd

def test_model_load():
    model = joblib.load("artifacts/model.pkl")
    assert model is not None

def test_prediction_shape():
    model = joblib.load("artifacts/model.pkl")

    sample = pd.DataFrame([{
        "race": "Caucasian",
        "gender": "Male",
        "age": "[70-80)",
        "time_in_hospital": 5,
        "num_lab_procedures": 40,
        "num_medications": 10,
        "number_outpatient": 0,
        "number_emergency": 0,
        "number_inpatient": 1,
        "diag_1": "250.83"
    }])

    pred = model.predict(sample)

    assert len(pred) == 1
