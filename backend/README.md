# Demand Intelligence Backend (FastAPI)

## Setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

From the `backend/` directory (so `app.py` resolves the repo root correctly):

```bash
uvicorn app:app --reload --port 8000
```

Verify models resolve and load:

```bash
curl -s http://localhost:8000/health/models
```

You should see `"exists": { "model1": true, ... }` and `"loaded": { "baseline": true, ... }`.

**Important:** Paths are `MKSSS/model1/best_model.pkl`, `MKSSS/model2/ft_transformer_best.pt`, `MKSSS/model3/uplift_model.pkl` relative to the project root (`Path(__file__).parent.parent` from `backend/app.py`).

## Endpoints

- `POST /predict/baseline`
- `POST /predict/influencer`
- `POST /predict/city`
- `POST /predict/final`
- `POST /predict/allocation`
- `GET /health` — liveness
- `GET /health/models` — artifact paths and load status

## Example requests

Baseline:

```bash
curl -s -X POST http://localhost:8000/predict/baseline \
  -H 'Content-Type: application/json' \
  -d '{"features":{"lag_7":10,"lag_30":12,"lag_365":11,"rolling_7":10,"rolling_30":9,"trend_ratio_7_30":1.1,"month":11,"day_of_week":4,"week_of_year":48,"quarter":4,"is_weekend":0,"is_q4":1,"day_of_month":20,"holiday_pipeline":0.8,"brand_enc":0,"category_enc":1}}'
```

Final demand:

```bash
curl -s -X POST http://localhost:8000/predict/final \
  -H 'Content-Type: application/json' \
  -d '{"features":{"lag_7":10,"lag_30":12,"lag_365":11,"rolling_7":10,"rolling_30":9,"trend_ratio_7_30":1.1,"month":11,"day_of_week":4,"week_of_year":48,"quarter":4,"is_weekend":0,"is_q4":1,"day_of_month":20,"holiday_pipeline":0.8,"brand_enc":0,"category_enc":1,"city":"City_B","category":"Luxury"}}'
```

Influencer note:

- The repository does not contain `embed_id_map.pkl`, so `Model 2` expects **pre-encoded** embedding IDs in the request payload (the `*_id` fields from the checkpoint’s `embed_id_cols`). When the backend starts, it reads those columns from `ft_transformer_best.pt`.

