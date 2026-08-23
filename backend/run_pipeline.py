"""
Runs the full platform pipeline outside of the API server so we have a
concrete, reproducible artifact of real results (used to generate the
dashboard screenshots and as a smoke test the backend logic works end to end).

Simulates a feature store receiving 10 automated ingestion batches over
time, where 3 features gradually drift (mimicking a real-world upstream
sensor/data-source change), and computes drift + model metrics for each.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app import feature_store, model, drift_monitor

DRIFT_FEATURES = ["mean_radius", "mean_texture", "worst_perimeter"]
N_BATCHES = 10

def main():
    feature_store.init_db()
    for name in model.FEATURE_NAMES:
        feature_store.register_feature(name, "float", "breast_cancer_diagnostic", "cell nuclei measurement")

    print("Training model...")
    metrics = model.train_and_save_model()
    print("Model metrics:", metrics)

    reference_df = model.get_reference_dataframe(n=300)
    ref_preds = model.predict_batch(reference_df)

    history = []
    for i in range(1, N_BATCHES + 1):
        strength = min(0.04 * i, 1.1) if i > 2 else 0.0  # first 2 batches: no drift, then ramp up
        batch_df = model.generate_production_batch(
            n=150, batch_index=i, drift_features=DRIFT_FEATURES, drift_strength=strength
        )
        version = feature_store.ingest_batch(batch_df, source="scheduled_stream")

        feature_cols = [c for c in batch_df.columns if c != "entity_id"]
        feature_drift = drift_monitor.compute_feature_drift(
            reference_df[feature_cols], batch_df[feature_cols]
        )
        status = drift_monitor.overall_drift_status(feature_drift)

        cur_preds = model.predict_batch(batch_df)
        pred_drift = drift_monitor.compute_prediction_drift(ref_preds, cur_preds)

        record = {
            "batch_version": version,
            "batch_index": i,
            "drift_strength_injected": round(strength, 3),
            "overall_status": status["status"],
            "features_significant_drift": status["features_significant_drift"],
            "features_moderate_drift": status["features_moderate_drift"],
            "features_total": status["features_total"],
            "prediction_drift": pred_drift,
            "feature_drift": feature_drift,
        }
        history.append(record)
        print(f"Batch {i}: status={status['status']} sig={status['features_significant_drift']} "
              f"mod={status['features_moderate_drift']} pred_psi={pred_drift['psi']}")

    out = {
        "model_metrics": metrics,
        "ingestion_history": feature_store.ingestion_history(limit=N_BATCHES),
        "drift_history": history,
        "drift_monitored_features": DRIFT_FEATURES,
    }
    out_path = Path(__file__).parent.parent / "pipeline_results.json"
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nWrote results to {out_path}")

if __name__ == "__main__":
    main()
