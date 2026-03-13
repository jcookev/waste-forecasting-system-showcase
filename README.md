# Waste Forecasting System (Portfolio Copy)

Production-style machine learning service for monthly waste forecasting by LER code, with multi-horizon predictions (H1/H2/H3), walk-forward validation, and API-ready outputs.

## Why this repo exists

This is a showcase-ready copy of a real project, prepared for portfolio review:

- Private data and trained binaries were removed.
- A synthetic dataset workflow was added for reproducible demos.
- CI smoke tests were added to validate training + prediction flow.

## Core capabilities

- Multi-horizon forecasting (`origin+1`, `origin+2`, `origin+3`).
- Horizon-specific submodels with shared feature semantics.
- Hybrid gating logic (`DORMANT`, `HIGH_CONF`, `SAFEGUARD`, `SOFT_GATE`).
- Bottom-up aggregation from base LER predictions.
- Walk-forward validation to mimic production behavior.

## Tech stack

- Python 3.10+
- pandas, numpy, scikit-learn
- Flask + gunicorn for HTTP serving
- pytest for smoke testing

## Repository structure

```text
waste_forecasting_system_showcase/
  data/                       # ignored from git (safe placeholders only)
  models/                     # ignored from git (safe placeholders only)
  deploy/http_service.py      # Flask API
  scripts/generate_demo_data.py
  tests/test_smoke_training.py
  final_model.py              # core model and validation logic
  data_loader.py              # preprocessing and hierarchy helpers
  prediction.py               # service wrapper and CLI
  train_and_save.py           # train + validate entrypoint
```

## Quick start

### 1) Install

```bash
pip install -r requirements.txt
```

### 2) Generate demo data

```bash
python scripts/generate_demo_data.py --months 30 --seed 42
```

### 3) Train model

```bash
python train_and_save.py --data data/demo_daily_metrics.csv --output models/waste_forecast_model.joblib
```

### 4) Run predictions

```bash
python prediction.py --model models/waste_forecast_model.joblib --data data/demo_daily_metrics.csv
```

## Run tests

```bash
pytest -q
```

## Environment config

Copy `.env.example` to `.env` and adjust values as needed.

Key variables:

- `DATA_FILE`
- `MODEL_FILE`
- `API_HOST`
- `API_PORT`

## API (optional)

```bash
docker build -t waste-forecasting-showcase .
docker run -d -p 8085:80 -v ${PWD}/models:/app/models -v ${PWD}/data:/app/data waste-forecasting-showcase
```

Key endpoints:

- `GET /health`
- `POST /predict`
- `POST /predict/custom`
- `GET /predict/next`
- `GET|POST /predict/aggregate`

## Notes

- For portfolio safety, no proprietary datasets or credentials are included.
- See `docs/portfolio_notes.md` for publication changes.
