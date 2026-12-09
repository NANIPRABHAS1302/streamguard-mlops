"""Lazy-initialized SQLite store for scored transactions, fraud alerts, drift snapshots, and model metrics."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel

from streamguard.data_generator import TransactionRecord
from streamguard.drift import DriftReport
from streamguard.model import ModelEvaluationReport, PredictionResult


class StoredTransaction(BaseModel):
    """Persisted scored transaction and decision record."""

    id: int
    transaction_id: str
    amount: float
    velocity_1h: int
    distance_km: float
    device_trust_score: float
    merchant_risk: float
    hour_of_day: int
    is_international: int
    account_age_days: int
    fraud_probability: float
    decision: str
    latency_ms: float
    top_risk_factors: list[dict[str, Any]]
    timestamp: str


class StreamGuardStore:
    """SQLite store initialized lazily on first access so module imports never leave stray .db files."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self._initialized = False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            if not self._initialized:
                self._apply_schema(conn)
                self._initialized = True
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _apply_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS scored_transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT NOT NULL,
                amount REAL NOT NULL,
                velocity_1h INTEGER NOT NULL,
                distance_km REAL NOT NULL,
                device_trust_score REAL NOT NULL,
                merchant_risk REAL NOT NULL,
                hour_of_day INTEGER NOT NULL,
                is_international INTEGER NOT NULL,
                account_age_days INTEGER NOT NULL,
                fraud_probability REAL NOT NULL,
                decision TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                top_risk_factors_json TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_scored_tx_decision
            ON scored_transactions(decision, id DESC);

            CREATE TABLE IF NOT EXISTS drift_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                overall_status TEXT NOT NULL,
                samples_observed INTEGER NOT NULL,
                max_psi REAL NOT NULL,
                min_ks_pvalue REAL NOT NULL,
                report_json TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pr_auc REAL NOT NULL,
                roc_auc REAL NOT NULL,
                block_threshold REAL NOT NULL,
                cost_saved_usd REAL NOT NULL,
                report_json TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );
            """
        )

    def save_transaction(self, tx: TransactionRecord, pred: PredictionResult) -> StoredTransaction:
        factors_json = json.dumps([f.model_dump(mode="json") for f in pred.top_risk_factors])
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scored_transactions (
                    transaction_id, amount, velocity_1h, distance_km,
                    device_trust_score, merchant_risk, hour_of_day,
                    is_international, account_age_days,
                    fraud_probability, decision, latency_ms,
                    top_risk_factors_json, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tx.transaction_id,
                    tx.amount,
                    tx.velocity_1h,
                    tx.distance_km,
                    tx.device_trust_score,
                    tx.merchant_risk,
                    tx.hour_of_day,
                    tx.is_international,
                    tx.account_age_days,
                    pred.fraud_probability,
                    pred.decision,
                    pred.latency_ms,
                    factors_json,
                    pred.timestamp,
                ),
            )
            row_id = int(cur.lastrowid)

        return StoredTransaction(
            id=row_id,
            transaction_id=tx.transaction_id,
            amount=tx.amount,
            velocity_1h=tx.velocity_1h,
            distance_km=tx.distance_km,
            device_trust_score=tx.device_trust_score,
            merchant_risk=tx.merchant_risk,
            hour_of_day=tx.hour_of_day,
            is_international=tx.is_international,
            account_age_days=tx.account_age_days,
            fraud_probability=pred.fraud_probability,
            decision=pred.decision,
            latency_ms=pred.latency_ms,
            top_risk_factors=[f.model_dump(mode="json") for f in pred.top_risk_factors],
            timestamp=pred.timestamp,
        )

    def save_drift_snapshot(self, report: DriftReport) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO drift_snapshots (
                    overall_status, samples_observed, max_psi, min_ks_pvalue, report_json, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    report.overall_status,
                    report.samples_observed,
                    report.max_psi,
                    report.min_ks_pvalue,
                    report.model_dump_json(),
                    report.timestamp,
                ),
            )
            return int(cur.lastrowid)

    def save_model_evaluation(self, report: ModelEvaluationReport, timestamp: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_evaluations (
                    pr_auc, roc_auc, block_threshold, cost_saved_usd, report_json, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    report.pr_auc,
                    report.roc_auc,
                    report.block_threshold,
                    report.cost_saved_usd,
                    report.model_dump_json(),
                    timestamp,
                ),
            )
            return int(cur.lastrowid)

    def _row_to_tx(self, row: sqlite3.Row) -> StoredTransaction:
        return StoredTransaction(
            id=int(row["id"]),
            transaction_id=row["transaction_id"],
            amount=float(row["amount"]),
            velocity_1h=int(row["velocity_1h"]),
            distance_km=float(row["distance_km"]),
            device_trust_score=float(row["device_trust_score"]),
            merchant_risk=float(row["merchant_risk"]),
            hour_of_day=int(row["hour_of_day"]),
            is_international=int(row["is_international"]),
            account_age_days=int(row["account_age_days"]),
            fraud_probability=float(row["fraud_probability"]),
            decision=row["decision"],
            latency_ms=float(row["latency_ms"]),
            top_risk_factors=json.loads(row["top_risk_factors_json"]),
            timestamp=row["timestamp"],
        )

    def get_alerts(self, limit: int = 50) -> list[StoredTransaction]:
        bounded = max(1, min(limit, 500))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM scored_transactions
                WHERE decision IN ('BLOCK', 'REVIEW')
                ORDER BY id DESC
                LIMIT ?
                """,
                (bounded,),
            ).fetchall()
        return [self._row_to_tx(row) for row in rows]

    def get_counts(self) -> dict[str, int]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COALESCE(SUM(CASE WHEN decision = 'BLOCK' THEN 1 ELSE 0 END), 0) AS blocked,
                    COALESCE(SUM(CASE WHEN decision = 'REVIEW' THEN 1 ELSE 0 END), 0) AS review,
                    COALESCE(SUM(CASE WHEN decision = 'APPROVE' THEN 1 ELSE 0 END), 0) AS approved
                FROM scored_transactions
                """
            ).fetchone()
        return {
            "total_scored": int(row["total"]),
            "blocked": int(row["blocked"]),
            "review": int(row["review"]),
            "approved": int(row["approved"]),
        }
