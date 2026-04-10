from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[1]
MODEL1_PATH = ROOT / "model1" / "best_model.pkl"
MODEL2_PATH = ROOT / "model2" / "ft_transformer_best.pt"
MODEL3_PATH = ROOT / "model3" / "uplift_model.pkl"


# From `model1/model1_xgboost.py` (feature engineering pipeline)
BASELINE_FEATURE_COLUMNS: List[str] = [
    "lag_7",
    "lag_30",
    "lag_365",
    "rolling_7",
    "rolling_30",
    "trend_ratio_7_30",
    "month",
    "day_of_week",
    "week_of_year",
    "quarter",
    "is_weekend",
    "is_q4",
    "day_of_month",
    "thanksgiving_pre_decay",
    "thanksgiving_post_decay",
    "blackfriday_pre_decay",
    "blackfriday_post_decay",
    "cybermonday_pre_decay",
    "cybermonday_post_decay",
    "christmas_pre_decay",
    "christmas_post_decay",
    "newyear_pre_decay",
    "newyear_post_decay",
    "mothersday_pre_decay",
    "mothersday_post_decay",
    "valentines_pre_decay",
    "valentines_post_decay",
    "superbowl_pre_decay",
    "superbowl_post_decay",
    "weddingseason_pre_decay",
    "weddingseason_post_decay",
    "backtocollege_pre_decay",
    "backtocollege_post_decay",
    "laborday_pre_decay",
    "laborday_post_decay",
    "days_to_thanksgiving",
    "days_to_christmas",
    "days_to_blackfriday",
    "days_to_mothersday",
    "bfcm_overlap",
    "holiday_pipeline",
    "spring_gifting",
    "ltv_tier_enc",
    "channel_enc",
    "is_gift_buyer",
    "is_registry_buyer",
    "conversion_rate",
    "active_registries",
    "items_fulfilled_this_month",
    "brand_enc",
    "category_enc",
]


class FeaturePayload(BaseModel):
    features: Dict[str, Any] = Field(default_factory=dict)


class AllocationCity(BaseModel):
    city: str
    features: Dict[str, Any] = Field(default_factory=dict)


class AllocationRequest(BaseModel):
    cities: List[AllocationCity]
    inventory: float = Field(gt=0)
    horizon_hours: Literal[6, 24, 48, 72, 96] = 24


class BaselineResponse(BaseModel):
    baseline: float


class InfluencerResponse(BaseModel):
    lift_6h: float
    lift_24h: float
    lift_48h: float
    lift_72h: float
    lift_96h: float
    peak_lift_pct: float
    decay_lambda: float


class CityResponse(BaseModel):
    extra_units: float


class FinalResponse(BaseModel):
    baseline: float
    lift_curve: Dict[str, float]
    city_extra: float
    final_curve: Dict[str, float]
    incremental: Dict[str, float]


class AllocationRow(BaseModel):
    city: str
    demand: float
    allocation: float
    stockout_risk: Literal["low", "medium", "high"]


class AllocationResponse(BaseModel):
    inventory: float
    horizon_hours: int
    total_demand: float
    rows: List[AllocationRow]


app = FastAPI(title="Demand Intelligence API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ],
    # Dev-friendly: Next may bind to 3001 if 3000 is busy.
    allow_origin_regex=r"^http://(localhost|127\.0\.0\.1):\d+$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class _State:
    baseline_model: Any = None
    city_model: Any = None
    influencer_model: Any = None
    influencer_ckpt: Dict[str, Any] | None = None


STATE = _State()


def _as_row_df(features: Dict[str, Any], columns: List[str]) -> pd.DataFrame:
    df = pd.DataFrame([features])
    # Keep only numeric; coercion to float where possible.
    for c in df.columns:
        if isinstance(df.loc[0, c], bool):
            df.loc[0, c] = int(df.loc[0, c])
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.reindex(columns=columns, fill_value=0.0)
    return df


def _baseline_feature_columns(model: Any) -> List[str]:
    if hasattr(model, "feature_names_in_"):
        cols = list(getattr(model, "feature_names_in_"))
        if cols:
            return cols
    return BASELINE_FEATURE_COLUMNS


def predict_baseline(features: Dict[str, Any]) -> float:
    if STATE.baseline_model is None:
        raise RuntimeError("Baseline model not loaded")
    cols = _baseline_feature_columns(STATE.baseline_model)
    X = _as_row_df(features, cols)
    pred = float(np.asarray(STATE.baseline_model.predict(X))[0])
    return max(0.0, pred)


def _city_feature_columns(model: Any) -> List[str]:
    for attr in ("feature_name_", "feature_names_in_"):
        if hasattr(model, attr):
            v = getattr(model, attr)
            try:
                cols = list(v)
                if cols:
                    return cols
            except Exception:
                pass
    # As a fallback, assume the canonical one-hot set from the notebook.
    # This only works if training matched exactly.
    return [
        "day_of_year",
        "month",
        "median_income",
        "median_home_price",
        "affordability_ratio",
        "income_velocity_30d",
        "price_velocity_30d",
        "rolling_units_30d",
        "city_City_B",
        "city_City_C",
        "category_Standard",
    ]


def predict_city_extra(features: Dict[str, Any]) -> float:
    """
    Model 3 expects the raw (non-dummy) fields and we apply `pd.get_dummies`
    similar to `model3/conti.py` then align to the model's training columns.
    """
    if STATE.city_model is None:
        raise RuntimeError("City model not loaded")

    base: Dict[str, Any] = dict(features)
    # Provide defaults for common fields so UI can stay minimal.
    base.setdefault("city", "City_A")
    base.setdefault("category", "Luxury")
    base.setdefault("day_of_year", 1)
    base.setdefault("month", 1)
    base.setdefault("median_income", 50000)
    base.setdefault("median_home_price", 350000)
    base.setdefault("affordability_ratio", float(base["median_home_price"]) / max(float(base["median_income"]), 1.0))
    base.setdefault("income_velocity_30d", 0.0)
    base.setdefault("price_velocity_30d", 0.0)
    base.setdefault("rolling_units_30d", 10.0)

    df = pd.DataFrame([base])
    df = pd.get_dummies(df, columns=["city", "category"], drop_first=True)
    df = df.apply(pd.to_numeric, errors="coerce")

    cols = _city_feature_columns(STATE.city_model)
    X = df.reindex(columns=cols, fill_value=0.0)
    pred = float(np.asarray(STATE.city_model.predict(X))[0])
    return float(np.clip(pred, 0.0, 50.0))


def _load_influencer_model():
    # Imported lazily so `uvicorn --reload` still starts even if torch isn't installed yet.
    import torch

    try:
        from tab_transformer_pytorch import FTTransformer
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Missing dependency: tab-transformer-pytorch. Install backend requirements."
        ) from e

    # PyTorch 2.6+ defaults weights_only=True; full training checkpoints need False.
    try:
        ckpt = torch.load(MODEL2_PATH, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(MODEL2_PATH, map_location="cpu")
    categories = ckpt.get("categories")
    num_cols = ckpt.get("num_cols")
    model_cfg = ckpt.get("model_cfg") or {}

    if not categories or not num_cols:
        raise RuntimeError("Model2 checkpoint missing categories/num_cols; cannot rebuild architecture.")

    model = FTTransformer(
        categories=categories,
        num_continuous=len(num_cols),
        dim_out=2,  # peak_lift_pct + decay_lambda
        **model_cfg,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def predict_influencer(features: Dict[str, Any]) -> Dict[str, float]:
    if STATE.influencer_model is None or STATE.influencer_ckpt is None:
        raise RuntimeError("Influencer model not loaded")

    import torch

    num_cols: List[str] = list(STATE.influencer_ckpt["num_cols"])
    embed_id_cols: List[str] = list(STATE.influencer_ckpt.get("embed_id_cols", []))

    # We require *_id values already encoded (embed_id_map.pkl is not present in repo).
    row: Dict[str, Any] = dict(features)
    for c in embed_id_cols:
        row.setdefault(c, 0)
    for c in num_cols:
        row.setdefault(c, 0.0)

    cat = torch.tensor([[int(row[c]) for c in embed_id_cols]], dtype=torch.long)
    num = torch.tensor([[float(row[c]) for c in num_cols]], dtype=torch.float32)

    with torch.no_grad():
        out = STATE.influencer_model(cat, num)  # [1,2]

    peak_pct = float(out[0, 0].item())
    lam = float(out[0, 1].item())
    peak = peak_pct / 100.0

    def lift_at(hours: int) -> float:
        return float(peak * math.exp(-lam * (hours / 24.0)))

    return {
        "lift_6h": lift_at(6),
        "lift_24h": lift_at(24),
        "lift_48h": lift_at(48),
        "lift_72h": lift_at(72),
        "lift_96h": lift_at(96),
        "peak_lift_pct": peak_pct,
        "decay_lambda": lam,
    }


@app.on_event("startup")
def _startup():
    if not MODEL1_PATH.exists():
        raise RuntimeError(f"Missing model1 artifact at {MODEL1_PATH}")
    if not MODEL2_PATH.exists():
        raise RuntimeError(f"Missing model2 artifact at {MODEL2_PATH}")
    if not MODEL3_PATH.exists():
        raise RuntimeError(f"Missing model3 artifact at {MODEL3_PATH}")

    # Model 1 (XGBoost via joblib/pickle)
    try:
        STATE.baseline_model = joblib.load(MODEL1_PATH)
    except Exception:
        with open(MODEL1_PATH, "rb") as f:
            STATE.baseline_model = pickle.load(f)

    # Model 3 (LightGBM via pickle)
    with open(MODEL3_PATH, "rb") as f:
        STATE.city_model = pickle.load(f)

    # Model 2 (PyTorch)
    STATE.influencer_model, STATE.influencer_ckpt = _load_influencer_model()


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/health/models")
def health_models():
    """Resolved paths + load flags (useful to verify artifacts from the repo root)."""
    return {
        "repo_root": str(ROOT),
        "paths": {
            "model1_baseline": str(MODEL1_PATH),
            "model2_influencer": str(MODEL2_PATH),
            "model3_city": str(MODEL3_PATH),
        },
        "exists": {
            "model1": MODEL1_PATH.exists(),
            "model2": MODEL2_PATH.exists(),
            "model3": MODEL3_PATH.exists(),
        },
        "loaded": {
            "baseline": STATE.baseline_model is not None,
            "influencer": STATE.influencer_model is not None,
            "city": STATE.city_model is not None,
        },
    }


@app.post("/predict/baseline", response_model=BaselineResponse)
def predict_baseline_endpoint(payload: FeaturePayload):
    try:
        return {"baseline": predict_baseline(payload.features)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/influencer", response_model=InfluencerResponse)
def predict_influencer_endpoint(payload: FeaturePayload):
    try:
        return predict_influencer(payload.features)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/city", response_model=CityResponse)
def predict_city_endpoint(payload: FeaturePayload):
    try:
        return {"extra_units": predict_city_extra(payload.features)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/final", response_model=FinalResponse)
def predict_final_endpoint(payload: FeaturePayload):
    try:
        baseline = predict_baseline(payload.features)
        infl = predict_influencer(payload.features)
        city_extra = predict_city_extra(payload.features)

        lift_curve = {
            "6h": infl["lift_6h"],
            "24h": infl["lift_24h"],
            "48h": infl["lift_48h"],
            "72h": infl["lift_72h"],
            "96h": infl["lift_96h"],
        }
        final_curve = {
            k: float(baseline * (1.0 + v) + city_extra) for k, v in lift_curve.items()
        }
        incremental = {k: float(final_curve[k] - baseline) for k in final_curve}

        return {
            "baseline": baseline,
            "lift_curve": lift_curve,
            "city_extra": city_extra,
            "final_curve": final_curve,
            "incremental": incremental,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/allocation", response_model=AllocationResponse)
def predict_allocation(req: AllocationRequest):
    try:
        rows: List[AllocationRow] = []
        demands: List[float] = []

        for c in req.cities:
            feat = dict(c.features)
            feat["city"] = c.city
            baseline = predict_baseline(feat)
            infl = predict_influencer(feat)
            city_extra = predict_city_extra(feat)

            lift_key = f"lift_{req.horizon_hours}h"
            lift_val = float(infl[lift_key])
            demand = float(baseline * (1.0 + lift_val) + city_extra)
            demands.append(max(0.0, demand))

        total_demand = float(sum(demands))

        if total_demand <= req.inventory:
            allocs = [d * 1.15 for d in demands]
        else:
            allocs = [(d / total_demand) * req.inventory if total_demand > 0 else 0.0 for d in demands]

        for (city_obj, demand, alloc) in zip(req.cities, demands, allocs):
            if alloc >= demand:
                risk: Literal["low", "medium", "high"] = "low"
            elif alloc >= 0.85 * demand:
                risk = "medium"
            else:
                risk = "high"
            rows.append(AllocationRow(city=city_obj.city, demand=demand, allocation=float(alloc), stockout_risk=risk))

        return AllocationResponse(
            inventory=float(req.inventory),
            horizon_hours=int(req.horizon_hours),
            total_demand=total_demand,
            rows=rows,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

