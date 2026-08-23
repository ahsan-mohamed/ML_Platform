"""
FastAPI application: the API layer of the ML platform.

Endpoints:
  GET  /health                       -> liveness check
  GET  /feature-store/registry       -> registered feature definitions
  GET  /feature-store/history        -> ingestion run history
  POST /feature-store/ingest         -> trigger an ingestion run (also runs on a schedule)
  GET  /model/metrics                -> current model performance
  GET  /drift/report                 -> latest feature + prediction drift report
  GET  /drift/history                -> drift score over time (for trend chart)
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import numpy as np
from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import feature_store, model, drift_monitor

REFERENCE_DF = None
DRIFT_HISTORY: list[dict] = []
MODEL_METRICS: dict = {}
DRIFT_FEATURES = ["mean_radius", "mean_texture", "worst_perimeter"]

scheduler = BackgroundScheduler()


def scheduled_ingest():
    """Simulates an automated ingestion job (e.g. cron / Airflow / Kafka consumer)."""
    batch_index = len(feature_store.ingestion_history()) + 1
    # Drift ramps up over time to mimic real-world sensor/pipeline decay
    strength = min(0.05 * batch_index, 1.2)
    batch_df = model.generate_production_batch(
        n=150, batch_index=batch_index, drift_features=DRIFT_FEATURES, drift_strength=strength
    )
    version = feature_store.ingest_batch(batch_df, source="scheduled_stream")
    _run_drift_check(version, batch_df)
    return version


def _run_drift_check(batch_version: int, batch_df):
    global REFERENCE_DF
    feature_cols = [c for c in batch_df.columns if c != "entity_id"]
    feature_drift = drift_monitor.compute_feature_drift(REFERENCE_DF[feature_cols], batch_df[feature_cols])
    status = drift_monitor.overall_drift_status(feature_drift)

    ref_preds = model.predict_batch(REFERENCE_DF)
    cur_preds = model.predict_batch(batch_df)
    pred_drift = drift_monitor.compute_prediction_drift(ref_preds, cur_preds)

    DRIFT_HISTORY.append(
        {
            "batch_version": batch_version,
            "batch_index": batch_version,
            "overall_status": status["status"],
            "features_significant_drift": status["features_significant_drift"],
            "features_moderate_drift": status["features_moderate_drift"],
            "prediction_drift": pred_drift,
            "top_feature_drift": feature_drift[:5],
        }
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global REFERENCE_DF, MODEL_METRICS
    feature_store.init_db()
    for name in model.FEATURE_NAMES:
        feature_store.register_feature(name, "float", "breast_cancer_diagnostic", "cell nuclei measurement")

    MODEL_METRICS = model.train_and_save_model()
    REFERENCE_DF = model.get_reference_dataframe(n=300)

    scheduler.add_job(scheduled_ingest, "interval", seconds=30, id="feature_ingestion", replace_existing=True)
    scheduler.start()

    yield
    scheduler.shutdown()


app = FastAPI(title="ML Platform API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/feature-store/registry")
def get_registry():
    return feature_store.registry()


@app.get("/feature-store/history")
def get_history():
    return feature_store.ingestion_history()


@app.post("/feature-store/ingest")
def trigger_ingest():
    version = scheduled_ingest()
    return {"batch_version": version, "status": "success"}


@app.get("/model/metrics")
def get_model_metrics():
    return MODEL_METRICS


@app.get("/drift/report")
def get_drift_report():
    if not DRIFT_HISTORY:
        return {"message": "No batches ingested yet. POST /feature-store/ingest first."}
    return DRIFT_HISTORY[-1]


@app.get("/drift/history")
def get_drift_history():
    return DRIFT_HISTORY
