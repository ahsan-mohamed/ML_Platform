"""
Feature Store module.

Provides a lightweight, SQLite-backed online/offline feature store with:
  - Versioned feature ingestion (each batch gets a version + timestamp)
  - A registry of feature definitions (name, dtype, source, description)
  - Point-in-time retrieval of the latest feature snapshot per entity
  - Ingestion run history (for observability / the dashboard)

In a production platform this module would be swapped for Feast, Tecton,
or a custom implementation on top of Redis (online) + a warehouse (offline).
The interface here (register / ingest / get_latest_features / ingestion_history)
is deliberately similar so it could be swapped later with minimal churn.
"""

from __future__ import annotations

import sqlite3
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DB_PATH = Path(__file__).parent.parent / "data" / "feature_store.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = _connect()
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS feature_registry (
            feature_name TEXT PRIMARY KEY,
            dtype TEXT NOT NULL,
            source TEXT NOT NULL,
            description TEXT
        );

        CREATE TABLE IF NOT EXISTS feature_values (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id TEXT NOT NULL,
            feature_name TEXT NOT NULL,
            value REAL NOT NULL,
            batch_version INTEGER NOT NULL,
            ingested_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ingestion_runs (
            batch_version INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            finished_at TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            feature_count INTEGER NOT NULL,
            status TEXT NOT NULL,
            source TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


def register_feature(name: str, dtype: str, source: str, description: str = "") -> None:
    conn = _connect()
    conn.execute(
        "INSERT OR REPLACE INTO feature_registry (feature_name, dtype, source, description) "
        "VALUES (?, ?, ?, ?)",
        (name, dtype, source, description),
    )
    conn.commit()
    conn.close()


def ingest_batch(df, source: str = "synthetic_stream") -> int:
    """
    Ingest a pandas DataFrame of features into the store as a new versioned batch.
    df must contain an 'entity_id' column; all other numeric columns are treated
    as features. Returns the new batch_version.
    """
    started = datetime.now(timezone.utc).isoformat()
    conn = _connect()
    cur = conn.cursor()

    feature_cols = [c for c in df.columns if c != "entity_id"]
    cur.execute(
        "INSERT INTO ingestion_runs (started_at, finished_at, row_count, feature_count, status, source) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (started, started, 0, 0, "running", source),
    )
    batch_version = cur.lastrowid
    conn.commit()

    ingested_at = datetime.now(timezone.utc).isoformat()
    rows = []
    for _, row in df.iterrows():
        for feat in feature_cols:
            rows.append((str(row["entity_id"]), feat, float(row[feat]), batch_version, ingested_at))

    cur.executemany(
        "INSERT INTO feature_values (entity_id, feature_name, value, batch_version, ingested_at) "
        "VALUES (?, ?, ?, ?, ?)",
        rows,
    )

    finished = datetime.now(timezone.utc).isoformat()
    cur.execute(
        "UPDATE ingestion_runs SET finished_at = ?, row_count = ?, feature_count = ?, status = ? "
        "WHERE batch_version = ?",
        (finished, len(df), len(feature_cols), "success", batch_version),
    )
    conn.commit()
    conn.close()
    return batch_version


def get_batch_dataframe(batch_version: int):
    import pandas as pd

    conn = _connect()
    cur = conn.execute(
        "SELECT entity_id, feature_name, value FROM feature_values WHERE batch_version = ?",
        (batch_version,),
    )
    rows = cur.fetchall()
    conn.close()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([dict(r) for r in rows])
    return df.pivot(index="entity_id", columns="feature_name", values="value").reset_index()


def get_latest_batch_version() -> Optional[int]:
    conn = _connect()
    row = conn.execute(
        "SELECT MAX(batch_version) as v FROM ingestion_runs WHERE status = 'success'"
    ).fetchone()
    conn.close()
    return row["v"] if row and row["v"] is not None else None


def ingestion_history(limit: int = 20) -> list[dict]:
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM ingestion_runs ORDER BY batch_version DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def registry() -> list[dict]:
    conn = _connect()
    rows = conn.execute("SELECT * FROM feature_registry").fetchall()
    conn.close()
    return [dict(r) for r in rows]
