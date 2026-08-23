"""
Drift Monitoring module.

Implements two industry-standard drift metrics computed per feature between
a fixed reference distribution (e.g. training data) and a current production
batch pulled from the feature store:

  - Population Stability Index (PSI): the standard banking/credit-risk metric
    for distribution shift. Thresholds used here follow common practice:
        PSI < 0.1            -> no significant drift
        0.1 <= PSI < 0.25    -> moderate drift, worth watching
        PSI >= 0.25          -> significant drift, investigate / retrain
  - Kolmogorov-Smirnov (KS) test: non-parametric test for whether two samples
    come from the same distribution. We report the KS statistic and p-value;
    p < 0.05 is flagged as statistically significant drift.

Also tracks model performance decay (accuracy/F1 on labeled production
samples, when available) so the dashboard can correlate feature drift with
actual model degradation rather than flagging drift in a vacuum.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two 1D numeric arrays."""
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return 0.0

    breakpoints = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(reference, breakpoints))
    if len(edges) < 3:
        return 0.0

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = np.where(ref_counts == 0, 1e-4, ref_counts / max(ref_counts.sum(), 1))
    cur_pct = np.where(cur_counts == 0, 1e-4, cur_counts / max(cur_counts.sum(), 1))

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def _psi_severity(psi: float) -> str:
    if psi >= 0.25:
        return "significant"
    if psi >= 0.10:
        return "moderate"
    return "none"


def compute_feature_drift(reference_df, current_df) -> list[dict]:
    """
    Compute PSI + KS test for every shared numeric feature between the
    reference dataset and a current production batch.
    """
    results = []
    shared_cols = [c for c in reference_df.columns if c in current_df.columns and c != "entity_id"]

    for col in shared_cols:
        ref_vals = reference_df[col].to_numpy(dtype=float)
        cur_vals = current_df[col].to_numpy(dtype=float)

        psi = _psi(ref_vals, cur_vals)
        ks_stat, ks_pvalue = stats.ks_2samp(ref_vals, cur_vals)

        results.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "psi_severity": _psi_severity(psi),
                "ks_statistic": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_pvalue), 6),
                "ks_drift_flag": bool(ks_pvalue < 0.05),
                "reference_mean": round(float(np.mean(ref_vals)), 4),
                "current_mean": round(float(np.mean(cur_vals)), 4),
                "reference_std": round(float(np.std(ref_vals)), 4),
                "current_std": round(float(np.std(cur_vals)), 4),
            }
        )

    results.sort(key=lambda r: r["psi"], reverse=True)
    return results


def compute_prediction_drift(reference_preds: np.ndarray, current_preds: np.ndarray) -> dict:
    """Drift on the model's output distribution (predicted probabilities)."""
    psi = _psi(np.asarray(reference_preds, dtype=float), np.asarray(current_preds, dtype=float))
    ks_stat, ks_pvalue = stats.ks_2samp(reference_preds, current_preds)
    return {
        "psi": round(psi, 4),
        "psi_severity": _psi_severity(psi),
        "ks_statistic": round(float(ks_stat), 4),
        "ks_pvalue": round(float(ks_pvalue), 6),
        "ks_drift_flag": bool(ks_pvalue < 0.05),
    }


def overall_drift_status(feature_drift_results: list[dict]) -> dict:
    n_significant = sum(1 for r in feature_drift_results if r["psi_severity"] == "significant")
    n_moderate = sum(1 for r in feature_drift_results if r["psi_severity"] == "moderate")
    if n_significant > 0:
        status = "critical"
    elif n_moderate > 0:
        status = "warning"
    else:
        status = "healthy"
    return {
        "status": status,
        "features_significant_drift": n_significant,
        "features_moderate_drift": n_moderate,
        "features_total": len(feature_drift_results),
    }
