"""Tests for imbalance-aware LightGBM training, PR-AUC/ROC-AUC, and cost-sensitive thresholding."""

from __future__ import annotations

import pytest

from streamguard.config import StreamGuardConfig
from streamguard.data_generator import TransactionRecord
from streamguard.model import FraudDetectionModel


def test_predict_before_train_raises_runtime_error(base_config: StreamGuardConfig) -> None:
    untrained = FraudDetectionModel(base_config)
    sample = TransactionRecord(
        amount=55.0,
        velocity_1h=1,
        distance_km=5.0,
        device_trust_score=0.9,
        merchant_risk=0.1,
        hour_of_day=14,
        is_international=0,
        account_age_days=500,
    )
    with pytest.raises(RuntimeError, match="must be trained"):
        untrained.predict(sample)


def test_trained_model_achieves_strong_pr_auc_and_roc_auc(trained_model: FraudDetectionModel) -> None:
    report = trained_model.evaluation_report
    assert report.train_samples == 3600
    assert report.val_samples == 1200
    assert report.test_samples == 1200
    assert report.pr_auc >= 0.55
    assert report.roc_auc >= 0.90
    assert report.avg_inference_latency_ms < 5.0
    assert len(report.feature_importances) == 8


def test_cost_sensitive_threshold_outperforms_naive_050(trained_model: FraudDetectionModel) -> None:
    report = trained_model.evaluation_report
    assert report.default_threshold_metrics.threshold == 0.50
    assert report.optimal_threshold_metrics.expected_cost_usd <= report.default_threshold_metrics.expected_cost_usd
    assert report.cost_saved_usd >= 0.0
    assert report.review_threshold <= report.block_threshold


def test_predict_differentiates_low_risk_vs_high_risk_transactions(
    trained_model: FraudDetectionModel,
) -> None:
    legit_tx = TransactionRecord(
        transaction_id="tx_legit_01",
        amount=32.50,
        velocity_1h=1,
        distance_km=3.2,
        device_trust_score=0.95,
        merchant_risk=0.08,
        hour_of_day=13,
        is_international=0,
        account_age_days=900,
    )
    fraud_tx = TransactionRecord(
        transaction_id="tx_fraud_01",
        amount=2450.00,
        velocity_1h=9,
        distance_km=3200.0,
        device_trust_score=0.06,
        merchant_risk=0.94,
        hour_of_day=2,
        is_international=1,
        account_age_days=5,
    )

    legit_pred = trained_model.predict(legit_tx)
    fraud_pred = trained_model.predict(fraud_tx)

    assert legit_pred.decision == "APPROVE"
    assert fraud_pred.decision == "BLOCK"
    assert fraud_pred.fraud_probability > legit_pred.fraud_probability + 0.5
    assert len(fraud_pred.top_risk_factors) == 3
    assert fraud_pred.latency_ms < 10.0


def test_feature_importances_sum_to_approximately_one(trained_model: FraudDetectionModel) -> None:
    total = sum(trained_model.evaluation_report.feature_importances.values())
    assert 0.99 <= total <= 1.01
