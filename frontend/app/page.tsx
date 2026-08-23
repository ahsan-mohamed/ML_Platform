"use client";

import { useEffect, useState } from "react";
import DriftTrendChart from "./components/DriftTrendChart";
import FeatureDriftBar from "./components/FeatureDriftBar";

const API = "/api";

function StatusPill({ status }: { status: string }) {
  return <span className={`status-pill status-${status}`}>{status}</span>;
}

export default function Dashboard() {
  const [modelMetrics, setModelMetrics] = useState<any>(null);
  const [driftHistory, setDriftHistory] = useState<any[]>([]);
  const [ingestHistory, setIngestHistory] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function loadAll() {
    try {
      const [mm, dh, ih] = await Promise.all([
        fetch(`${API}/model/metrics`).then((r) => {
          if (!r.ok) throw new Error(`/model/metrics returned ${r.status}`);
          return r.json();
        }),
        fetch(`${API}/drift/history`).then((r) => {
          if (!r.ok) throw new Error(`/drift/history returned ${r.status}`);
          return r.json();
        }),
        fetch(`${API}/feature-store/history`).then((r) => {
          if (!r.ok) throw new Error(`/feature-store/history returned ${r.status}`);
          return r.json();
        }),
      ]);
      setModelMetrics(mm);
      setDriftHistory(dh);
      setIngestHistory(ih);
      setError(null);
    } catch (e: any) {
      // Common cause: Render's free tier spins down when idle and the first
      // request after a while can take 30+ seconds to wake it back up.
      setError(e?.message ?? "Failed to reach the backend API");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadAll();
    const interval = setInterval(loadAll, 10000); // poll every 10s for live updates
    return () => clearInterval(interval);
  }, []);

  async function triggerIngest() {
    await fetch(`${API}/feature-store/ingest`, { method: "POST" });
    await loadAll();
  }

  if (loading) {
    return <div className="dashboard"><p>Loading dashboard…</p></div>;
  }

  if (error && !modelMetrics) {
    return (
      <div className="dashboard">
        <div className="panel">
          <h2>Can&apos;t reach the backend</h2>
          <p style={{ color: "#7f8ea3" }}>{error}</p>
          <p style={{ color: "#7f8ea3", fontSize: 13 }}>
            If this is a Render free-tier deployment, the backend may be waking up from
            being idle — this can take 30–60 seconds. It will retry automatically every 10s.
          </p>
          <button
            onClick={loadAll}
            style={{
              background: "#1e293b", color: "#e2e8f0", border: "1px solid #233149",
              borderRadius: 8, padding: "8px 14px", cursor: "pointer", fontSize: 13, marginTop: 8,
            }}
          >
            Retry now
          </button>
        </div>
      </div>
    );
  }

  const latest = driftHistory[driftHistory.length - 1];

  return (
    <div className="dashboard">
      <div className="header">
        <div>
          <h1>ML Platform — Feature Store &amp; Drift Monitor</h1>
          <p>RandomForest classifier · breast_cancer_diagnostic · automated ingestion every 30s</p>
        </div>
        <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
          {latest && <StatusPill status={latest.overall_status} />}
          <button
            onClick={triggerIngest}
            style={{
              background: "#1e293b", color: "#e2e8f0", border: "1px solid #233149",
              borderRadius: 8, padding: "8px 14px", cursor: "pointer", fontSize: 13,
            }}
          >
            Trigger ingestion now
          </button>
        </div>
      </div>

      <div className="grid">
        <div className="card">
          <div className="label">Model accuracy</div>
          <div className="value" style={{ color: "#34d399" }}>{(modelMetrics.accuracy * 100).toFixed(2)}%</div>
        </div>
        <div className="card">
          <div className="label">F1 score</div>
          <div className="value" style={{ color: "#60a5fa" }}>{(modelMetrics.f1 * 100).toFixed(2)}%</div>
        </div>
        <div className="card">
          <div className="label">Batches ingested</div>
          <div className="value">{ingestHistory.length}</div>
        </div>
        <div className="card">
          <div className="label">Features w/ significant drift</div>
          <div className="value" style={{ color: latest?.features_significant_drift > 0 ? "#f87171" : "#34d399" }}>
            {latest?.features_significant_drift ?? 0}
          </div>
        </div>
      </div>

      <div className="panel">
        <h2>Prediction drift over time (PSI)</h2>
        <DriftTrendChart data={driftHistory} />
      </div>

      {latest && (
        <div className="panel">
          <h2>Feature drift breakdown — batch #{latest.batch_version} (latest)</h2>
          <FeatureDriftBar data={latest.top_feature_drift ?? latest.feature_drift ?? []} />
        </div>
      )}

      <div className="panel">
        <h2>Feature store — ingestion run history</h2>
        <table>
          <thead>
            <tr><th>Batch</th><th>Source</th><th>Rows</th><th>Features</th><th>Status</th><th>Ingested at</th></tr>
          </thead>
          <tbody>
            {ingestHistory.map((h) => (
              <tr key={h.batch_version}>
                <td>#{h.batch_version}</td>
                <td>{h.source}</td>
                <td>{h.row_count}</td>
                <td>{h.feature_count}</td>
                <td><span className="badge" style={{ background: "rgba(52,211,153,0.15)", color: "#34d399" }}>{h.status}</span></td>
                <td style={{ color: "#7f8ea3" }}>{new Date(h.finished_at).toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
