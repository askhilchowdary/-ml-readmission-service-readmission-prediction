
# ML Readmission Service

Production-ready ML service for predicting 30-day hospital readmission.

## Features
- Reproducible ML pipeline
- FastAPI inference service
- Dockerized deployment
- MLflow experiment tracking
- Pytest testing suite
- Scikit-learn pipeline

---

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

---

## Train Model

```bash
python src/train.py
```

Artifacts will be saved in:
```bash
artifacts/
```

---

## Run API

```bash
uvicorn api.main:app --reload
```

Open:
http://127.0.0.1:8000/docs

---

## Run Tests

```bash
pytest
```

---

## Docker

Build:
```bash
docker build -t readmission-api .
```

Run:
```bash
docker run -p 8000:8000 readmission-api
```

---

## Dataset

Download dataset from:
https://archive.ics.uci.edu/ml/datasets/diabetes%2b130-us%2bhospitals%2bfor%2byears%2b1999-2008

Place CSV file inside:

```bash
data/raw/
```

Expected filename:
```bash
diabetic_data.csv
```
