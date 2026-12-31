# API Usage & Docker Guide (Week 5, Person B)

> **Status note:** `src/api/main.py` (FastAPI implementation) belongs to **Person A** and is currently empty.
> This document defines the expected contract between A's API and B's `src/modeling/predict.py`, plus how to build and run the container once `src/api/main.py` exposes `app`.

## Model served

- **Registered name:** `ai4i_machine_failure_xgb`
- **Alias:** `validated` (`models:/ai4i_machine_failure_xgb@validated`)
- **Threshold:** read from MLflow tag `decision_threshold` (currently `0.60` for `COST_FN=10`, `COST_FP=1`).
- **Important:** the API must call `src.modeling.predict.load_registered_model()` and `predict_failure()`, **never** `pipeline.predict()` (which would silently use threshold `0.50`).

## Expected API contract (align with Person A)

### `GET /health`

Response (`200 OK`):

```json
{
  "status": "ok",
  "model_name": "ai4i_machine_failure_xgb",
  "model_version": "1",
  "threshold": 0.6
}
```

### `POST /predict`

Input JSON uses the safe feature names from `src/config.py` (`FEATURES`).
(`validate_features()` in `src/modeling/predict.py` also accepts the original AI4I 2020 names via `RENAME_MAP` and ignores leakage/ID columns such as `TWF`, `HDF`, `PWF`, `OSF`, `RNF`, `UDI`, `Product ID`.)

```json
{
  "type": "M",
  "air_temp_k": 298.1,
  "process_temp_k": 308.6,
  "rot_speed_rpm": 1551,
  "torque_nm": 42.8,
  "tool_wear_min": 0
}
```

Response (`200 OK`):

```json
{
  "machine_failure_pred": 0,
  "failure_probability": 0.0021,
  "threshold": 0.6,
  "model_version": "1"
}
```

Validation errors (missing feature, wrong type) should return `422 Unprocessable Entity` (default FastAPI / Pydantic behavior).

## Build the Docker image

From the repository root:

```bash
docker build -t ai4i-maintenance-api:latest .
```

Why `mlflow.db` and `mlruns/` are **not** copied into the image:
- They are excluded by `.dockerignore` so you don't bake mutable tracking data or huge artifacts into the image.
- Instead, mount them at runtime (or point `MLFLOW_TRACKING_URI` to a remote MLflow server).

## Run the container

Once Person A finishes `src/api/main.py`:

```bash
docker run --rm -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db \
  -v "$(pwd)/mlflow.db:/app/mlflow.db" \
  -v "$(pwd)/mlruns:/app/mlruns" \
  ai4i-maintenance-api:latest
```

### Test endpoints

```bash
# Health check
curl http://localhost:8000/health

# Prediction request
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "type": "M",
    "air_temp_k": 298.1,
    "process_temp_k": 308.6,
    "rot_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0
  }'
```

Interactive OpenAPI docs will be available at `http://localhost:8000/docs`.

### Smoke test without FastAPI (works today)

Even while `src/api/main.py` is empty, you can test the registered model inside the container by mounting the raw CSV and MLflow store:

```bash
docker run --rm \
  -e MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db \
  -v "$(pwd)/mlflow.db:/app/mlflow.db" \
  -v "$(pwd)/mlruns:/app/mlruns" \
  -v "$(pwd)/data/raw/ai4i2020.csv:/app/data/raw/ai4i2020.csv:ro" \
  ai4i-maintenance-api:latest \
  python -m src.modeling.predict
```

## Known limits

- Dataset (`AI4I 2020`) is **simulated**: do not claim real industrial accuracy.
- Local SQLite MLflow tracking (`mlflow.db`) requires mounting both `mlflow.db` and `mlruns/` with matching paths inside the container.
- Note on absolute artifact paths: if `mlflow.db` stored a host path like `/home/<user>/.../mlruns/...`, MLflow inside the container may not find the artifact path unless both match or you register using a relative/matching path or run a tracking server.
