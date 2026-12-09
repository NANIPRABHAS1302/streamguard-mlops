"""Tests for lazy SQLite persistence of transactions, alerts, drift snapshots, and evaluations."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from streamguard.config import StreamGuardConfig
from streamguard.data_generator import TransactionRecord
from streamguard.drift import DataDriftMonitor
from streamguard.model import FraudDetectionModel
from streamguard.store import StreamGuardStore


def test_store_is_lazy_until_first_write(tmp_path: Path) -> None:
    db_file = tmp_path / "lazy_guard.db"
    _store = StreamGuardStore(db_file)
    assert not db_file.exists()


def test_store_persists_transactions_and_filters_alerts(
    tmp_path: Path,
    trained_model: FraudDetectionModel,
) -> None:
    store = StreamGuardStore(tmp_path / "tx_guard.db")
    legit = TransactionRecord(
        transaction_id="tx_ok_1",
        amount=25.0,
        velocity_1h=1,
        distance_km=2.0,
        device_trust_score=0.95,
        merchant_risk=0.1,
        hour_of_day=12,
        is_international=0,
        account_age_days=800,
    )
    fraud = TransactionRecord(
        transaction_id="tx_bad_1",
        amount=3100.0,
        velocity_1h=10,
        distance_km=4000.0,
        device_trust_score=0.05,
        merchant_risk=0.95,
        hour_of_day=2,
        is_international=1,
        account_age_days=3,
    )

    store.save_transaction(legit, trained_model.predict(legit))
    store.save_transaction(fraud, trained_model.predict(fraud))

    counts = store.get_counts()
    assert counts["total_scored"] == 2
    assert counts["blocked"] == 1
    assert counts["approved"] == 1

    alerts = store.get_alerts(limit=10)
    assert len(alerts) == 1
    assert alerts[0].transaction_id == "tx_bad_1"
    assert alerts[0].decision == "BLOCK"


def test_store_persists_drift_snapshot_and_evaluation(
    tmp_path: Path,
    trained_model: FraudDetectionModel,
    base_config: StreamGuardConfig,
) -> None:
    store = StreamGuardStore(tmp_path / "meta_guard.db")
    monitor = DataDriftMonitor(trained_model.reference_matrix, base_config)
    snap_id = store.save_drift_snapshot(monitor.evaluate())
    eval_id = store.save_model_evaluation(
        trained_model.evaluation_report,
        datetime.now(timezone.utc).isoformat(),
    )
    assert snap_id >= 1
    assert eval_id >= 1
