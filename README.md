# Fraud Detection API

FastAPI service that scores transactions with a scikit-learn model trained on `data/transactions.csv`.

Run these from the **project root** (the directory that contains `app/`, `data/`, and `models/`).

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app\train.py
```

(On macOS/Linux use `python app/train.py`.)

## Run

```bash
uvicorn app.main:app --reload
```

- Health: `GET http://127.0.0.1:8000/health`
- Score: `POST http://127.0.0.1:8000/predict` with JSON body matching `TransactionFeatures` (see `app/schemas.py`).

## Tests

```bash
pytest tests/ -v
```

The test suite trains the model automatically if `models/model.pkl` is missing.

## Deploy (Render)

This repo includes `render.yaml` for a **Python** web service: install + train on build, then `uvicorn` on `$PORT`. Connect the repository in the Render dashboard and apply the blueprint, or create a Web Service with the same build/start commands from that file.

## Environment

| Variable | Description |
|----------|-------------|
| `FRAUD_MODEL_PATH` | Optional path to the model file (default: `models/model.pkl`). |
