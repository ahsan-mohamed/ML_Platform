"""
Model module.

Trains a RandomForest classifier on the sklearn breast-cancer diagnostic
dataset (public, well-known benchmark: predict malignant vs benign from
30 cell-nuclei measurements). This stands in for "the model the platform
monitors" -- in a real internship deliverable you'd point this at your
actual production model instead.

Also exposes helpers to generate synthetic "production" batches with
deliberate, controllable distribution shift (mean/variance drift on a
subset of features) so the drift monitor has something real to detect.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

MODEL_PATH = Path(__file__).parent.parent / "data" / "model.joblib"
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

_dataset = load_breast_cancer(as_frame=True)
FEATURE_NAMES = list(_dataset.feature_names)
_full_df = _dataset.frame.copy()
_full_df.columns = [c.replace(" ", "_") for c in _full_df.columns]
FEATURE_NAMES = [c.replace(" ", "_") for c in FEATURE_NAMES]


def train_and_save_model() -> dict:
    X = _full_df[FEATURE_NAMES]
    y = _full_df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    joblib.dump({"model": clf, "features": FEATURE_NAMES}, MODEL_PATH)

    return {"accuracy": round(float(acc), 4), "f1": round(float(f1), 4), "n_train": len(X_train), "n_test": len(X_test)}


def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["features"]


def get_reference_dataframe(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """A stable 'training-time' reference sample used as the drift baseline."""
    sample = _full_df.sample(n=n, random_state=seed).reset_index(drop=True)
    sample.insert(0, "entity_id", [f"ref_{i}" for i in range(len(sample))])
    return sample[["entity_id"] + FEATURE_NAMES]


def generate_production_batch(
    n: int = 150,
    batch_index: int = 0,
    drift_features: list[str] | None = None,
    drift_strength: float = 0.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Simulate a live production batch of feature values arriving at the
    feature store. `drift_strength` (0.0 = no drift) shifts the mean of
    `drift_features` by `drift_strength` standard deviations and inflates
    their variance, mimicking real-world sensor/pipeline drift over time.
    """
    rng = np.random.default_rng(seed if seed is not None else batch_index * 17 + 3)
    sample = _full_df.sample(n=n, random_state=rng.integers(0, 1_000_000)).reset_index(drop=True)

    drift_features = drift_features or []
    for feat in drift_features:
        std = _full_df[feat].std()
        shift = drift_strength * std
        noise_scale = 1.0 + 0.5 * drift_strength
        sample[feat] = sample[feat] + shift + rng.normal(0, std * 0.15 * (1 + drift_strength), size=n)
        sample[feat] = sample[feat] * noise_scale

    sample.insert(0, "entity_id", [f"batch{batch_index}_{i}" for i in range(len(sample))])
    return sample[["entity_id"] + FEATURE_NAMES]


def predict_batch(df: pd.DataFrame) -> np.ndarray:
    clf, features = load_model()
    return clf.predict_proba(df[features])[:, 1]


def evaluate_batch(df_with_features: pd.DataFrame) -> dict:
    """If the batch is a resample of the full labeled dataset, we can compute
    live accuracy/F1 against the true labels for the model-decay panel."""
    clf, features = load_model()
    preds = clf.predict(df_with_features[features])
    return preds
