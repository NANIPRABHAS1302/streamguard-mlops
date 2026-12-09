"""Shared pytest fixtures for fast, deterministic StreamGuard MLOps tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from streamguard.api import StreamGuardEngine, create_app
from streamguard.config import StreamGuardConfig
from streamguard.drift import DataDriftMonitor
from streamguard.model import FraudDetectionModel


@pytest.fixture(scope="session")
def base_config(tmp_path_factory: pytest.TempPathFactory) -> StreamGuardConfig:
    base_dir = tmp_path_factory.mktemp("streamguard_session")
    return StreamGuardConfig(
        training_samples=6000,
        fraud_rate=0.018,
        random_seed=42,
        db_path=base_dir / "session.db",
    )


@pytest.fixture(scope="session")
def trained_model(base_config: StreamGuardConfig) -> FraudDetectionModel:
    model = FraudDetectionModel(base_config)
    model.train()
    return model


@pytest.fixture()
def isolated_engine(
    tmp_path: Path,
    trained_model: FraudDetectionModel,
) -> StreamGuardEngine:
    cfg = StreamGuardConfig(
        training_samples=6000,
        fraud_rate=0.018,
        random_seed=42,
        db_path=tmp_path / "streamguard_test.db",
    )
    engine = StreamGuardEngine(cfg)
    engine.model = trained_model
    engine._drift_monitor = DataDriftMonitor(trained_model.reference_matrix, cfg)
    engine._ready = True
    return engine


@pytest.fixture()
def api_client(isolated_engine: StreamGuardEngine) -> TestClient:
    app = create_app(engine=isolated_engine)
    return TestClient(app)
