# ML Platform — Automated Feature Store Ingestion & Model Drift Monitoring

An end-to-end MLOps platform: a versioned feature store with scheduled
automated ingestion, a served ML model, and a drift-monitoring layer that
watches both incoming features and model outputs — all surfaced on a live
Next.js dashboard.

Built as a final-year internship project deliverable.

---

## Table of contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Repo layout](#repo-layout)
- [Prerequisites](#prerequisites)
- [Running it locally](#running-it-locally)
- [API reference](#api-reference)
- [Results from the included pipeline run](#results-from-the-included-pipeline-run)
- [Screenshots](#screenshots)
- [Deploying to the cloud](#deploying-to-the-cloud)
- [Troubleshooting](#troubleshooting)
- [Swapping in your own model](#swapping-in-your-own-model)

---

## What it does

1. **Feature store** — a versioned, queryable store (SQLite; interface
   mirrors Feast so it's a drop-in swap later) that automatically ingests a
   new batch of features every 30 seconds via a background scheduler
   (`APScheduler`), keeping full lineage: batch version, timestamp, row
   count, feature count, source, status.
2. **Model** — a `RandomForestClassifier` trained on the sklearn
   breast-cancer diagnostic dataset (30 real-valued features, binary
   target). Swap this for your own trained model in `backend/app/model.py`.
3. **Drift monitor** — every ingested batch is compared against a fixed
   reference distribution using:
   - **PSI** (Population Stability Index) — thresholds: `<0.1` none,
     `0.1–0.25` moderate, `≥0.25` significant
   - **Kolmogorov–Smirnov test** — flags drift at `p < 0.05`

   computed both per-feature and on the model's own prediction
   distribution, rolled up into a `healthy` / `warning` / `critical` status.
4. **Dashboard** — a Next.js + Recharts UI that polls the API every 10s:
   drift trend line, per-feature PSI breakdown, ingestion history table,
   live model metric cards, and a manual "trigger ingestion now" button.

## Architecture

```
 Data source(s)          Feature Store              Drift Monitor
┌────────────────┐      ┌──────────────────┐      ┌─────────────────────┐
│ Simulated       │─────▶│ SQLite, versioned │─────▶│ PSI + KS-test        │
│ streaming       │      │ ingestion runs,   │      │ vs. reference        │
│ batches         │      │ scheduled every   │      │ distribution         │
│ (drift-injected)│      │ 30s               │      └──────────┬──────────┘
└────────────────┘      └──────────────────┘                 │
                                    │                          ▼
                                    │                 ┌─────────────────────┐
                                    └────────────────▶│ Model (RandomForest) │
                                                       │ trained + served      │
                                                       └──────────┬──────────┘
                                                                  │
                                          FastAPI REST API        │
                                                       ┌──────────▼──────────┐
                                                       │ Next.js Dashboard    │
                                                       │ (Recharts, polls     │
                                                       │  every 10s)          │
                                                       └─────────────────────┘
```

## Repo layout

```
backend/
  app/
    feature_store.py     # versioned SQLite feature store + ingestion
    model.py              # trains RandomForest, generates drift-injected batches
    drift_monitor.py       # PSI + KS-test drift computation
    main.py                # FastAPI app, REST endpoints, background scheduler
  run_pipeline.py          # standalone script: runs N batches end-to-end
  make_screenshots.py      # renders dashboard-style charts from pipeline_results.json
  requirements.txt
frontend/
  app/
    page.tsx               # dashboard page (polls backend, renders charts)
    components/
      DriftTrendChart.tsx
      FeatureDriftBar.tsx
    globals.css
  package.json
  vercel.json
render.yaml                 # Render.com deploy config for the backend
pipeline_results.json       # real output from an included 10-batch pipeline run
screenshots/                 # dashboard visualizations rendered from that run
```

## Prerequisites

| Tool | Version | Needed for |
|---|---|---|
| Python | 3.11 or 3.12 (avoid 3.13+ — some ML packages lack prebuilt wheels for it yet) | backend |
| Node.js | 20+ | frontend |

## Running it locally

**1. Backend**

```bash
cd backend
python3 -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

On startup this trains the model, seeds a 300-row reference dataset, and
starts the background scheduler that ingests a new batch (with gradually
increasing injected drift) every 30 seconds. Leave this running.

**2. Frontend** (new terminal)

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000**. It polls the backend every 10 seconds —
within a minute or two you'll see the drift trend line start to move as
ingested batches accumulate. Use the **"Trigger ingestion now"** button on
the dashboard for an instant batch instead of waiting on the 30s scheduler.

**3. (Optional) Reproduce the included results**

```bash
cd backend
python3 run_pipeline.py        # runs 10 batches end-to-end, writes pipeline_results.json
python3 make_screenshots.py    # renders screenshots/*.png from that output
```

## API reference

All served from the backend on port 8000 (proxied by the frontend under `/api/*`):

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/feature-store/registry` | Registered feature definitions |
| GET | `/feature-store/history` | Ingestion run history |
| POST | `/feature-store/ingest` | Trigger an ingestion run on demand |
| GET | `/model/metrics` | Current model accuracy / F1 |
| GET | `/drift/report` | Latest drift report |
| GET | `/drift/history` | Full drift history (what the trend chart reads) |

Interactive Swagger docs are auto-generated by FastAPI at
**http://localhost:8000/docs**.

## Results from the included pipeline run

`run_pipeline.py` was executed end-to-end for 10 ingestion batches, with 3
features (`mean_radius`, `mean_texture`, `worst_perimeter`) subjected to
gradually increasing injected drift starting at batch 3:

| Metric | Value |
|---|---|
| Model accuracy | 94.74% |
| Model F1 score | 95.83% |
| Batches ingested | 10 |
| Batches 1–2 status | healthy / warning (no drift injected yet) |
| Batches 3–10 status | critical (3 features exceed PSI ≥ 0.25) |
| Peak prediction PSI | 1.89 (batch 9) |

Full raw numbers are in `pipeline_results.json`.

## Screenshots

Rendered from the real numbers above (`screenshots/`):

1. `1_drift_trend.png` — prediction PSI over ingestion batches, colored by status
2. `2_feature_drift_breakdown.png` — per-feature PSI for the latest batch
3. `3_ingestion_history.png` — feature store ingestion run history
4. `4_model_metrics_card.png` — model performance summary

## Deploying to the cloud

The easiest free-tier pairing is **Render** (backend, native Python) +
**Vercel** (frontend, Next.js native). Both configs are already in the repo.

### 1. Push this repo to GitHub

```bash
git init && git add . && git commit -m "ML platform"
git remote add origin <your-repo-url>
git push -u origin main
```

### 2. Deploy the backend to Render

1. Go to [render.com](https://render.com) → **New → Blueprint** → connect
   your repo. Render will detect `render.yaml` automatically and build it
   as a native Python service (`pip install -r requirements.txt`, then
   `uvicorn app.main:app --host 0.0.0.0 --port $PORT`).
   - Or manually: **New → Web Service** → runtime **Python 3** → root
     directory `backend` → build command `pip install -r requirements.txt`
     → start command `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
     → health check path `/health`.
2. Once deployed, copy the service URL, e.g. `https://ml-platform-backend.onrender.com`.

### 3. Deploy the frontend to Vercel

1. Go to [vercel.com](https://vercel.com) → **New Project** → import the
   repo → set **root directory** to `frontend`.
2. In **Settings → Environment Variables**, add `BACKEND_INTERNAL_URL` =
   the Render URL from step 2 (e.g. `https://ml-platform-backend.onrender.com`).
   Set it directly in the dashboard — don't reference it as a Vercel
   "Secret" in `vercel.json`, that requires a separate `vercel secrets add`
   step this project doesn't use.
3. Deploy (or redeploy if you added the env var after the first deploy).
   The dashboard's server-side `/api/*` rewrite proxies straight to your
   live backend — no frontend code changes needed.

### Alternatives

- **Railway** or **Fly.io** work as drop-in replacements for Render — both
  can build directly from `backend/requirements.txt` with a similar
  build/start command setup.
- Render's free tier spins down on idle; the first request after a while
  will be slow to wake up. Fine for a demo, not for grading under a timer —
  hit `/health` once before your presentation to warm it up.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Dashboard shows "Loading dashboard…" forever | Backend isn't reachable — check it's running on port 8000 and `BACKEND_INTERNAL_URL` (prod) / `next.config.js` default (dev) points at it |
| `/drift/report` returns "No batches ingested yet" | Wait ~30s for the scheduler, or hit the "Trigger ingestion now" button / `POST /feature-store/ingest` |
| `pip install` fails building `scipy` from source (missing `gfortran`) | You're likely on Python 3.13+ which lacks prebuilt wheels yet — recreate the venv with `python3.11` or `python3.12` instead |
| Port already in use | Change `--port` for uvicorn, or `-p` for `npm run start` / `npm run dev` |

## Swapping in your own model

Replace the training + prediction logic in `backend/app/model.py`
(`train_and_save_model`, `load_model`, `predict_batch`) with your own
model and feature set, update `FEATURE_NAMES`, and everything downstream
(feature store schema, drift monitor, dashboard) adapts automatically —
none of it is hardcoded to the breast-cancer dataset beyond that one file.
