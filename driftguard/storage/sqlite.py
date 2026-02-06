from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import Dict, Any, Iterable

DB_PATH = Path("data/driftguard.db")

DDL = """
CREATE TABLE IF NOT EXISTS drift_results (
  batch_date TEXT NOT NULL,
  feature TEXT NOT NULL,
  metric TEXT NOT NULL,
  score REAL,
  p_value REAL,
  severity TEXT,
  details_json TEXT,
  PRIMARY KEY (batch_date, feature, metric)
);
"""

def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.execute(DDL)
    con.commit()
    return con

def upsert_rows(con: sqlite3.Connection, rows: Iterable[Dict[str, Any]]) -> None:
    q = """
    INSERT INTO drift_results (batch_date, feature, metric, score, p_value, severity, details_json)
    VALUES (:batch_date, :feature, :metric, :score, :p_value, :severity, :details_json)
    ON CONFLICT(batch_date, feature, metric) DO UPDATE SET
      score=excluded.score,
      p_value=excluded.p_value,
      severity=excluded.severity,
      details_json=excluded.details_json
    """
    con.executemany(q, list(rows))
    con.commit()
