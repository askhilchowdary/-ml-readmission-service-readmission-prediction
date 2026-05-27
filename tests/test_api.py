
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/")
    assert response.status_code == 200

def test_prediction():
    payload = {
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
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
