"""Imbalance-aware LightGBM fraud classifier with validation cost-sensitive threshold optimization."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from streamguard.config import StreamGuardConfig
from streamguard.data_generator import FEATURE_NAMES, TransactionRecord, generate_dataset

DecisionLabel = Literal["APPROVE", "REVIEW", "BLOCK"]

# Direction of higher fraud risk per feature: +1 means larger values increase risk, -1 means smaller values increase risk.
_RISK_DIRECTIONS: dict[str, float] = {
    "amount": 1.0,
    "velocity_1h": 1.0,
    "distance_km": 1.0,
    "device_trust_score": -1.0,
    "merchant_risk": 1.0,
    "hour_of_day": 0.25,
    "is_international": 1.0,
    "account_age_days": -1.0,
}


class ThresholdMetrics(BaseModel):
    """Classification and expected business-loss metrics at a specific decision threshold."""

    threshold: float
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    tn: int
    fn: int
    expected_cost_usd: float


class ModelEvaluationReport(BaseModel):
    """Full held-out evaluation report comparing optimal cost-sensitive vs. naive 0.50 threshold."""

    train_samples: int
    val_samples: int
    test_samples: int
    observed_fraud_rate: float
    train_time_ms: float
    pr_auc: float
    roc_auc: float
    default_threshold_metrics: ThresholdMetrics
    optimal_threshold_metrics: ThresholdMetrics
    cost_saved_usd: float
    cost_reduction_pct: float
    review_threshold: float
    block_threshold: float
    avg_inference_latency_ms: float
    feature_importances: dict[str, float] = Field(default_factory=dict)


class RiskFactor(BaseModel):
    """Top feature driver explaining why a transaction received an elevated risk score."""

    feature: str
    value: float
    z_score: float
    contribution_score: float


class PredictionResult(BaseModel):
    """Real-time fraud scoring result for a single transaction."""

    transaction_id: str
    fraud_probability: float = Field(ge=0.0, le=1.0)
    decision: DecisionLabel
    block_threshold: float
    review_threshold: float
    latency_ms: float
    top_risk_factors: list[RiskFactor] = Field(default_factory=list)
    timestamp: str


def _evaluate_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    *,
    fn_cost: float,
    fp_cost: float,
) -> ThresholdMetrics:
    preds = (y_prob >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    expected_cost = float(fn * fn_cost + fp * fp_cost)
    return ThresholdMetrics(
        threshold=round(float(threshold), 4),
        precision=round(float(precision_score(y_true, preds, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, preds, zero_division=0)), 4),
        f1=round(float(f1_score(y_true, preds, zero_division=0)), 4),
        tp=int(tp),
        fp=int(fp),
        tn=int(tn),
        fn=int(fn),
        expected_cost_usd=round(expected_cost, 2),
    )


class FraudDetectionModel:
    """Imbalance-aware LightGBM model with cost-sensitive threshold optimization and sub-ms scoring."""

    def __init__(self, config: StreamGuardConfig) -> None:
        self.config = config
        self.model = lgb.LGBMClassifier(
            objective="binary",
            scale_pos_weight=6.0,
            n_estimators=90,
            learning_rate=0.06,
            num_leaves=18,
            max_depth=5,
            min_child_samples=15,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.5,
            reg_lambda=1.0,
            random_state=config.random_seed,
            verbose=-1,
            n_jobs=1,
        )
        self._is_fitted = False
        self._reference_matrix: np.ndarray | None = None
        self._feature_means: np.ndarray | None = None
        self._feature_stds: np.ndarray | None = None
        self._feature_weights: np.ndarray | None = None
        self._block_threshold: float = 0.50
        self._review_threshold: float = 0.25
        self._evaluation_report: ModelEvaluationReport | None = None

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def reference_matrix(self) -> np.ndarray:
        if self._reference_matrix is None:
            raise RuntimeError("Model must be trained before accessing reference_matrix.")
        return self._reference_matrix

    @property
    def evaluation_report(self) -> ModelEvaluationReport:
        if self._evaluation_report is None:
            raise RuntimeError("Model has not been trained yet.")
        return self._evaluation_report

    def train(
        self,
        x_data: np.ndarray | None = None,
        y_data: np.ndarray | None = None,
    ) -> ModelEvaluationReport:
        """Train imbalance-aware LightGBM on stratified 60/20/20 split and optimize business threshold."""
        if x_data is None or y_data is None:
            x_data, y_data, _ = generate_dataset(
                n_samples=self.config.training_samples,
                fraud_rate=self.config.fraud_rate,
                seed=self.config.random_seed,
                inject_drift=False,
            )

        t0 = time.perf_counter()
        x_train_val, x_test, y_train_val, y_test = train_test_split(
            x_data,
            y_data,
            test_size=0.20,
            stratify=y_data,
            random_state=self.config.random_seed,
        )
        x_train, x_val, y_train, y_val = train_test_split(
            x_train_val,
            y_train_val,
            test_size=0.25,  # 0.25 * 0.80 = 0.20 -> 60/20/20 split
            stratify=y_train_val,
            random_state=self.config.random_seed,
        )

        # Store training distribution stats for drift reference and per-tx risk explanation.
        self._reference_matrix = x_train.astype(np.float32)
        self._feature_means = np.mean(self._reference_matrix, axis=0)
        self._feature_stds = np.maximum(np.std(self._reference_matrix, axis=0), 1e-5)

        self.model.fit(self._reference_matrix, y_train)
        # Warm up native booster once for accurate steady-state latency measurement.
        _ = self.model.booster_.predict(x_val[:1].astype(np.float32), num_threads=1)
        train_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        raw_imp = np.asarray(self.model.feature_importances_, dtype=np.float64)
        imp_sum = float(raw_imp.sum()) or 1.0
        norm_imp = raw_imp / imp_sum
        self._feature_weights = norm_imp
        feature_importances = {
            name: round(float(weight), 4)
            for name, weight in sorted(zip(FEATURE_NAMES, norm_imp), key=lambda kv: kv[1], reverse=True)
        }

        # Sweep candidate thresholds on validation split to minimize expected USD business cost.
        val_probs = np.asarray(
            self.model.booster_.predict(x_val.astype(np.float32), num_threads=1),
            dtype=np.float64,
        )
        best_threshold = 0.50
        best_val_cost = float("inf")
        for cand in np.linspace(0.03, 0.92, 90):
            metrics = _evaluate_at_threshold(
                y_val,
                val_probs,
                float(cand),
                fn_cost=self.config.false_negative_cost_usd,
                fp_cost=self.config.false_positive_cost_usd,
            )
            if metrics.expected_cost_usd < best_val_cost:
                best_val_cost = metrics.expected_cost_usd
                best_threshold = float(cand)

        self._block_threshold = round(best_threshold, 4)
        self._review_threshold = round(max(0.015, self._block_threshold * 0.55), 4)

        # Evaluate on held-out test set & measure steady-state single-row inference latency.
        test_probs = np.asarray(
            self.model.booster_.predict(x_test.astype(np.float32), num_threads=1),
            dtype=np.float64,
        )
        pr_auc = round(float(average_precision_score(y_test, test_probs)), 4)
        roc_auc = round(float(roc_auc_score(y_test, test_probs)), 4)

        default_metrics = _evaluate_at_threshold(
            y_test,
            test_probs,
            0.50,
            fn_cost=self.config.false_negative_cost_usd,
            fp_cost=self.config.false_positive_cost_usd,
        )
        optimal_metrics = _evaluate_at_threshold(
            y_test,
            test_probs,
            self._block_threshold,
            fn_cost=self.config.false_negative_cost_usd,
            fp_cost=self.config.false_positive_cost_usd,
        )
        cost_saved = round(default_metrics.expected_cost_usd - optimal_metrics.expected_cost_usd, 2)
        cost_reduction_pct = (
            round((cost_saved / default_metrics.expected_cost_usd) * 100.0, 2)
            if default_metrics.expected_cost_usd > 0
            else 0.0
        )

        # Measure mean single-transaction inference latency over 50 test samples.
        sample_latencies: list[float] = []
        for idx in range(min(50, len(x_test))):
            row = x_test[idx : idx + 1].astype(np.float32)
            s0 = time.perf_counter()
            _ = self.model.booster_.predict(row, num_threads=1)
            sample_latencies.append((time.perf_counter() - s0) * 1000.0)
        avg_inf_ms = round(float(np.mean(sample_latencies)), 4)

        self._is_fitted = True
        self._evaluation_report = ModelEvaluationReport(
            train_samples=len(x_train),
            val_samples=len(x_val),
            test_samples=len(x_test),
            observed_fraud_rate=round(float(np.mean(y_data)), 4),
            train_time_ms=train_time_ms,
            pr_auc=pr_auc,
            roc_auc=roc_auc,
            default_threshold_metrics=default_metrics,
            optimal_threshold_metrics=optimal_metrics,
            cost_saved_usd=cost_saved,
            cost_reduction_pct=cost_reduction_pct,
            review_threshold=self._review_threshold,
            block_threshold=self._block_threshold,
            avg_inference_latency_ms=avg_inf_ms,
            feature_importances=feature_importances,
        )
        return self._evaluation_report

    def predict(self, tx: TransactionRecord) -> PredictionResult:
        """Score a single transaction in sub-millisecond time with APPROVE/REVIEW/BLOCK decision."""
        if not self._is_fitted:
            raise RuntimeError("FraudDetectionModel must be trained before calling predict().")

        t0 = time.perf_counter()
        vec = tx.to_feature_vector()
        x_row = vec.reshape(1, -1)
        prob = float(self.model.booster_.predict(x_row, num_threads=1)[0])
        prob = max(0.0, min(1.0, prob))

        if prob >= self._block_threshold:
            decision: DecisionLabel = "BLOCK"
        elif prob >= self._review_threshold:
            decision = "REVIEW"
        else:
            decision = "APPROVE"

        # Compute top 3 feature risk drivers via signed z-score weighted by model importance.
        assert self._feature_means is not None
        assert self._feature_stds is not None
        assert self._feature_weights is not None
        z_scores = (vec - self._feature_means) / self._feature_stds

        factors: list[RiskFactor] = []
        for idx, name in enumerate(FEATURE_NAMES):
            risk_dir = _RISK_DIRECTIONS[name]
            contrib = float(z_scores[idx] * risk_dir * (0.2 + self._feature_weights[idx]))
            factors.append(
                RiskFactor(
                    feature=name,
                    value=round(float(vec[idx]), 4),
                    z_score=round(float(z_scores[idx]), 3),
                    contribution_score=round(contrib, 4),
                )
            )
        factors.sort(key=lambda f: f.contribution_score, reverse=True)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        return PredictionResult(
            transaction_id=tx.transaction_id,
            fraud_probability=round(prob, 5),
            decision=decision,
            block_threshold=self._block_threshold,
            review_threshold=self._review_threshold,
            latency_ms=latency_ms,
            top_risk_factors=factors[:3],
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
