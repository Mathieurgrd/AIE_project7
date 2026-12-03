"""Persistance BDD des logs de production (SQLite par défaut)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from api.config import PREDICTION_DB

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    endpoint TEXT,
    status TEXT,
    http_status INTEGER,
    proba_default REAL,
    decision TEXT,
    threshold REAL,
    latency_ms REAL,
    n_features_received INTEGER,
    error TEXT,
    error_codes TEXT,
    features_json TEXT,
    payload_json TEXT NOT NULL
);
"""


def get_db_path() -> Path:
    return PREDICTION_DB


def init_db(db_path: Path | None = None) -> Path:
    path = db_path or PREDICTION_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(_SCHEMA)
        conn.commit()
    return path


def insert_prediction(record: dict[str, Any], db_path: Path | None = None) -> None:
    """Insert une ligne de log (features sérialisées en JSON)."""
    path = init_db(db_path)
    features = record.get("features")
    error_codes = record.get("error_codes")
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                ts_utc, endpoint, status, http_status,
                proba_default, decision, threshold, latency_ms,
                n_features_received, error, error_codes,
                features_json, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.get("ts_utc"),
                record.get("endpoint"),
                record.get("status"),
                record.get("http_status"),
                record.get("proba_default"),
                record.get("decision"),
                record.get("threshold"),
                record.get("latency_ms"),
                record.get("n_features_received"),
                record.get("error"),
                json.dumps(error_codes, ensure_ascii=False) if error_codes is not None else None,
                json.dumps(features, ensure_ascii=False, default=str) if features is not None else None,
                json.dumps(record, ensure_ascii=False, default=str),
            ),
        )
        conn.commit()


def fetch_ok_features(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Features des prédictions OK (pour drift)."""
    path = db_path or PREDICTION_DB
    if not path.exists():
        return []
    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            "SELECT features_json FROM predictions WHERE status = 'ok' AND features_json IS NOT NULL"
        ).fetchall()
    out: list[dict[str, Any]] = []
    for (raw,) in rows:
        try:
            feats = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(feats, dict):
            out.append(feats)
    return out


def fetch_ops_rows(db_path: Path | None = None) -> list[dict[str, Any]]:
    path = db_path or PREDICTION_DB
    if not path.exists():
        return []
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT ts_utc, status, http_status, latency_ms, decision, proba_default
            FROM predictions
            ORDER BY id
            """
        ).fetchall()
    return [dict(r) for r in rows]
