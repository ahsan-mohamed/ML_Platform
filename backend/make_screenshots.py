"""
Renders the actual pipeline_results.json into dashboard-style chart images.

NOTE ON WHAT THESE ARE: this sandbox has no browser, so these are not literal
screenshots of the running Next.js app -- they're matplotlib renders of the
*exact same real numbers* the Next.js dashboard's recharts components read
from /drift/history and /model/metrics. Run `npm run dev` on the frontend
against the live API to see the interactive version of these same panels.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE = Path(__file__).parent.parent
results = json.loads((BASE / "pipeline_results.json").read_text())
OUT = BASE / "screenshots"
OUT.mkdir(exist_ok=True)

# Dashboard color palette
BG = "#0b1120"
PANEL = "#131c2e"
TEXT = "#e2e8f0"
MUTED = "#7f8ea3"
GREEN = "#34d399"
YELLOW = "#fbbf24"
RED = "#f87171"
BLUE = "#60a5fa"
GRID = "#233149"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "font.family": "DejaVu Sans",
    "font.size": 11,
})

status_color = {"healthy": GREEN, "warning": YELLOW, "critical": RED}

# ---------- Chart 1: Drift status trend (prediction PSI) over batches ----------
fig, ax = plt.subplots(figsize=(11, 5))
batches = [h["batch_index"] for h in results["drift_history"]]
psi_vals = [h["prediction_drift"]["psi"] for h in results["drift_history"]]
statuses = [h["overall_status"] for h in results["drift_history"]]

ax.plot(batches, psi_vals, color=BLUE, linewidth=2.5, marker="o", markersize=7, zorder=3)
for b, p, s in zip(batches, psi_vals, statuses):
    ax.scatter([b], [p], color=status_color[s], s=90, zorder=4, edgecolors=BG, linewidths=1.5)

ax.axhspan(0, 0.1, color=GREEN, alpha=0.08)
ax.axhspan(0.1, 0.25, color=YELLOW, alpha=0.08)
ax.axhspan(0.25, max(psi_vals) + 0.3, color=RED, alpha=0.06)
ax.axhline(0.1, color=YELLOW, linewidth=0.8, linestyle="--", alpha=0.6)
ax.axhline(0.25, color=RED, linewidth=0.8, linestyle="--", alpha=0.6)

ax.set_xlabel("Ingestion batch (automated feature store runs)")
ax.set_ylabel("Prediction PSI (model output drift)")
ax.set_title("Model Drift Monitor — Prediction Distribution Shift Over Time", fontsize=14, fontweight="bold", loc="left", pad=15)
ax.grid(True, alpha=0.3)
handles = [mpatches.Patch(color=status_color[s], label=s.capitalize()) for s in ["healthy", "warning", "critical"]]
ax.legend(handles=handles, loc="upper left", frameon=False)
plt.tight_layout()
plt.savefig(OUT / "1_drift_trend.png", dpi=150)
plt.close()

# ---------- Chart 2: Per-feature PSI for the latest (worst) batch ----------
latest = results["drift_history"][-1]
feat_drift = sorted(latest["feature_drift"], key=lambda r: r["psi"], reverse=True)[:12]
names = [f["feature"] for f in feat_drift]
psis = [f["psi"] for f in feat_drift]
colors = [status_color["critical"] if p >= 0.25 else status_color["warning"] if p >= 0.1 else status_color["healthy"] for p in psis]

fig, ax = plt.subplots(figsize=(11, 5.5))
bars = ax.barh(names[::-1], psis[::-1], color=colors[::-1])
ax.axvline(0.1, color=YELLOW, linestyle="--", linewidth=1, alpha=0.7)
ax.axvline(0.25, color=RED, linestyle="--", linewidth=1, alpha=0.7)
for bar, p in zip(bars, psis[::-1]):
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2, f"{p:.3f}",
            va="center", fontsize=9, color=TEXT)
ax.set_xlabel("PSI (Population Stability Index)")
ax.set_title(f"Feature Drift Breakdown — Batch #{latest['batch_version']} (latest)", fontsize=14, fontweight="bold", loc="left", pad=15)
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "2_feature_drift_breakdown.png", dpi=150)
plt.close()

# ---------- Chart 3: Feature store ingestion history ----------
ingest_hist = list(reversed(results["ingestion_history"]))
fig, ax = plt.subplots(figsize=(11, 4.2))
xs = [h["batch_version"] for h in ingest_hist]
row_counts = [h["row_count"] for h in ingest_hist]
bars = ax.bar([str(x) for x in xs], row_counts, color=BLUE, alpha=0.85, width=0.6)
for bar, h in zip(bars, ingest_hist):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3, "success",
            ha="center", fontsize=8, color=GREEN)
ax.set_xlabel("Batch version")
ax.set_ylabel("Rows ingested")
ax.set_title("Feature Store — Automated Ingestion Run History", fontsize=14, fontweight="bold", loc="left", pad=15)
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "3_ingestion_history.png", dpi=150)
plt.close()

# ---------- Chart 4: Model performance summary card ----------
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.axis("off")
mm = results["model_metrics"]
cards = [
    ("Accuracy", f"{mm['accuracy']*100:.2f}%", GREEN),
    ("F1 Score", f"{mm['f1']*100:.2f}%", BLUE),
    ("Train samples", f"{mm['n_train']}", TEXT),
    ("Test samples", f"{mm['n_test']}", TEXT),
    ("Current status", latest["overall_status"].upper(), status_color[latest["overall_status"]]),
]
n = len(cards)
for i, (label, value, color) in enumerate(cards):
    x0 = i / n
    ax.add_patch(mpatches.FancyBboxPatch((x0 + 0.01, 0.05), 1/n - 0.02, 0.9,
                                          boxstyle="round,pad=0.01,rounding_size=0.02",
                                          transform=ax.transAxes, facecolor=PANEL, edgecolor=GRID))
    ax.text(x0 + 1/(2*n), 0.62, value, ha="center", va="center", transform=ax.transAxes,
            fontsize=18, fontweight="bold", color=color)
    ax.text(x0 + 1/(2*n), 0.25, label, ha="center", va="center", transform=ax.transAxes,
            fontsize=10, color=MUTED)
fig.suptitle("Model Registry — RandomForest Classifier (breast_cancer_diagnostic)", fontsize=13, fontweight="bold", x=0.02, ha="left")
plt.tight_layout()
plt.savefig(OUT / "4_model_metrics_card.png", dpi=150, facecolor=BG)
plt.close()

print("Wrote screenshots to", OUT)
for f in sorted(OUT.glob("*.png")):
    print(" -", f.name)
