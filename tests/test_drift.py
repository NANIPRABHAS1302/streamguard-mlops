"""Tests for Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) live drift monitoring."""

from __future__ import annotations

import numpy as np

from streamguard.config import StreamGuardConfig
from streamguard.data_generator import generate_dataset
from streamguard.drift import DataDriftMonitor, compute_psi
from streamguard.model import FraudDetectionModel


def test_compute_psi_low_on_same_distribution_and_high_on_shift() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=50.0, scale=10.0, size=2000)
    same = rng.normal(loc=50.0, scale=10.0, size=500)
    shifted = rng.normal(loc=80.0, scale=12.0, size=500)

    assert compute_psi(ref, same) < 0.08
    assert compute_psi(ref, shifted) >= 0.50


def test_compute_psi_handles_binary_feature_cleanly() -> None:
    ref = np.array([0] * 900 + [1] * 100, dtype=np.float64)
    same = np.array([0] * 180 + [1] * 20, dtype=np.float64)
    shifted = np.array([0] * 80 + [1] * 120, dtype=np.float64)

    assert compute_psi(ref, same) == 0.0
    assert compute_psi(ref, shifted) > 0.5


def test_drift_monitor_healthy_on_in_distribution_batch(
    trained_model: FraudDetectionModel,
    base_config: StreamGuardConfig,
) -> None:
    monitor = DataDriftMonitor(trained_model.reference_matrix, base_config)
    _, _, normal_batch = generate_dataset(n_samples=120, fraud_rate=0.018, seed=777, inject_drift=False)
    monitor.observe_batch(normal_batch)

    report = monitor.evaluate()
    assert report.samples_observed == 120
    assert report.overall_status in {"HEALTHY", "WARNING"}
    assert report.max_psi < base_config.psi_alert_threshold


def test_drift_monitor_fires_drift_alert_on_shifted_batch(
    trained_model: FraudDetectionModel,
    base_config: StreamGuardConfig,
) -> None:
    monitor = DataDriftMonitor(trained_model.reference_matrix, base_config)
    _, _, drifted_batch = generate_dataset(n_samples=120, fraud_rate=0.04, seed=888, inject_drift=True)
    monitor.observe_batch(drifted_batch)

    report = monitor.evaluate()
    assert report.overall_status == "DRIFT_ALERT"
    assert report.max_psi >= base_config.psi_alert_threshold
    assert report.min_ks_pvalue < base_config.ks_pvalue_threshold
    assert "amount" in report.drifted_features
    assert "velocity_1h" in report.drifted_features


def test_drift_monitor_reset_clears_window(
    trained_model: FraudDetectionModel,
    base_config: StreamGuardConfig,
) -> None:
    monitor = DataDriftMonitor(trained_model.reference_matrix, base_config)
    _, _, drifted_batch = generate_dataset(n_samples=80, seed=999, inject_drift=True)
    monitor.observe_batch(drifted_batch)
    assert monitor.evaluate().overall_status == "DRIFT_ALERT"

    monitor.reset()
    cleared = monitor.evaluate()
    assert cleared.samples_observed == 0
    assert cleared.overall_status == "HEALTHY"
