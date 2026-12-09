"""Tests for deterministic imbalanced transaction stream generation and drift injection."""

from __future__ import annotations

import numpy as np

from streamguard.data_generator import FEATURE_NAMES, TransactionStreamGenerator, generate_dataset


def test_generate_dataset_produces_severe_class_imbalance_and_8_features() -> None:
    x, y, records = generate_dataset(n_samples=4000, fraud_rate=0.018, seed=42)
    assert x.shape == (4000, len(FEATURE_NAMES))
    assert y.shape == (4000,)
    assert len(records) == 4000
    rate = float(np.mean(y))
    assert 0.008 <= rate <= 0.035


def test_generate_dataset_is_deterministic_for_same_seed() -> None:
    x1, y1, _ = generate_dataset(n_samples=1000, seed=42)
    x2, y2, _ = generate_dataset(n_samples=1000, seed=42)
    assert np.array_equal(x1, x2)
    assert np.array_equal(y1, y2)


def test_inject_drift_shifts_amount_and_velocity_distributions() -> None:
    x_norm, _, _ = generate_dataset(n_samples=800, seed=101, inject_drift=False)
    x_drift, _, _ = generate_dataset(n_samples=800, seed=101, inject_drift=True)

    # amount (col 0) and velocity_1h (col 1) should shift strongly upward
    assert float(np.mean(x_drift[:, 0])) > float(np.mean(x_norm[:, 0])) * 2.5
    assert float(np.mean(x_drift[:, 1])) > float(np.mean(x_norm[:, 1])) + 3.0


def test_stream_generator_emits_distinct_batches() -> None:
    gen = TransactionStreamGenerator(seed=500)
    b1 = gen.next_batch(count=15, inject_drift=False)
    b2 = gen.next_batch(count=15, inject_drift=True)
    assert len(b1) == 15
    assert len(b2) == 15
    assert b1[0].transaction_id != b2[0].transaction_id
