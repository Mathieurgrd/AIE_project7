"""Logging production : JSONL (append) + BDD SQLite (persistance requêtable)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from api.config import LOG_DIR, PREDICTION_LOG
from api.db import insert_prediction


def append_prediction_log(record: dict[str, Any]) -> None:
    payload = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        **record,
    }
    # 1) JSONL — simple à inspecter / screenshots
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with PREDICTION_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    # 2) BDD SQLite — persistance structurée (livrable / requêtes drift)
    insert_prediction(payload)
