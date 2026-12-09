"""Live Data-Drift Monitor computing Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) tests."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import ks_2samp

from streamguard.config import StreamGuardConfig
from streamguard.data_generator import FEATURE_NAMES, TransactionRecord

DriftStatus = Literal["HEALTHY", "WARNING", "DRIFT_ALERT"]


class FeatureDriftReport(BaseModel):
    """Per-feature PSI and two-sample KS-test statistics against the training reference distribution."""

    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    reference_mean: float
    live_mean: float
    status: DriftStatus


class DriftReport(BaseModel):
    """Aggregate live data-drift evaluation across the rolling transaction window."""

    overall_status: DriftStatus
    window_size: int
    samples_observed: int
    psi_warning_threshold: float
    psi_alert_threshold: float
    ks_pvalue_threshold: float
    max_psi: float
    min_ks_pvalue: float
    drifted_features: list[str] = Field(default_factory=list)
    warning_features: list[str] = Field(default_factory=list)
    features: list[FeatureDriftReport] = Field(default_factory=list)
    timestamp: str


def compute_psi(expected: np.ndarray, actual: np.ndarray, *, bins: int = 8, eps: float = 1e-4) -> float:
    """Compute Population Stability Index (PSI) between reference (`expected`) and live (`actual`) arrays."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    if exp.size == 0 or act.size == 0:
        return 0.0

    unique_vals = np.unique(exp)
    if unique_vals.size <= 4:
        # Discrete / binary feature (e.g. is_international)
        exp_counts = np.array([np.sum(exp == val) for val in unique_vals], dtype=np.float64)
        act_counts = np.array([np.sum(act == val) for val in unique_vals], dtype=np.float64)
    else:
        quantiles = np.linspace(0.0, 1.0, bins + 1)
        edges = np.unique(np.quantile(exp, quantiles))
        if edges.size < 3:
            return 0.0
        edges[0] = -np.inf
        edges[-1] = np.inf
        exp_counts, _ = np.histogram(exp, bins=edges)
        act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / max(float(exp.size), 1.0), eps, 1.0)
    act_pct = np.clip(act_counts / max(float(act.size), 1.0), eps, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 5)


class DataDriftMonitor:
    """Tracks a rolling window of live transactions and evaluates PSI + KS-test drift."""

    def __init__(self, reference_matrix: np.ndarray, config: StreamGuardConfig) -> None:
        if reference_matrix.ndim != 2 or reference_matrix.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"Expected reference_matrix shape (N, {len(FEATURE_NAMES)}).")
        self.config = config
        self._reference = reference_matrix.astype(np.float64)
        self._window: deque[np.ndarray] = deque(maxlen=config.drift_window_size)

    @property
    def samples_observed(self) -> int:
        return len(self._window)

    def observe(self, tx: TransactionRecord) -> None:
        self._window.append(tx.to_feature_vector().astype(np.float64))

    def observe_batch(self, transactions: list[TransactionRecord]) -> None:
        for tx in transactions:
            self.observe(tx)

    def reset(self) -> None:
        self._window.clear()

    def evaluate(self) -> DriftReport:
        """Compute per-feature PSI & KS-test scores and classify HEALTHY / WARNING / DRIFT_ALERT."""
        now_iso = datetime.now(timezone.utc).isoformat()
        count = len(self._window)

        if count == 0:
            empty_features = [
                FeatureDriftReport(
                    feature=name,
                    psi=0.0,
                    ks_statistic=0.0,
                    ks_pvalue=1.0,
                    reference_mean=round(float(np.mean(self._reference[:, idx])), 4),
                    live_mean=0.0,
                    status="HEALTHY",
                )
                for idx, name in enumerate(FEATURE_NAMES)
            ]
            return DriftReport(
                overall_status="HEALTHY",
                window_size=self.config.drift_window_size,
                samples_observed=0,
                psi_warning_threshold=self.config.psi_warning_threshold,
                psi_alert_threshold=self.config.psi_alert_threshold,
                ks_pvalue_threshold=self.config.ks_pvalue_threshold,
                max_psi=0.0,
                min_ks_pvalue=1.0,
                drifted_features=[],
                warning_features=[],
                features=empty_features,
                timestamp=now_iso,
            )

        live_matrix = np.vstack(list(self._window))
        feature_reports: list[FeatureDriftReport] = []
        drifted: list[str] = []
        warnings: list[str] = []

        enough_samples = count >= self.config.min_drift_samples

        for idx, name in enumerate(FEATURE_NAMES):
            ref_col = self._reference[:, idx]
            live_col = live_matrix[:, idx]

            psi = compute_psi(ref_col, live_col)
            ks_res = ks_2samp(ref_col, live_col)
            ks_stat = round(float(ks_res.statistic), 5)
            ks_pval = round(float(ks_res.pvalue), 6)

            status: DriftStatus = "HEALTHY"
            if enough_samples:
                if psi >= self.config.psi_alert_threshold:
                    status = "DRIFT_ALERT"
                    drifted.append(name)
                elif psi >= self.config.psi_warning_threshold or ks_pval < self.config.ks_pvalue_threshold:
                    status = "WARNING"
                    warnings.append(name)

            feature_reports.append(
                FeatureDriftReport(
                    feature=name,
                    psi=psi,
                    ks_statistic=ks_stat,
                    ks_pvalue=ks_pval,
                    reference_mean=round(float(np.mean(ref_col)), 4),
                    live_mean=round(float(np.mean(live_col)), 4),
                    status=status,
                )
            )

        overall: DriftStatus = "HEALTHY"
        if drifted:
            overall = "DRIFT_ALERT"
        elif warnings:
            overall = "WARNING"

        return DriftReport(
            overall_status=overall,
            window_size=self.config.drift_window_size,
            samples_observed=count,
            psi_warning_threshold=self.config.psi_warning_threshold,
            psi_alert_threshold=self.config.psi_alert_threshold,
            ks_pvalue_threshold=self.config.ks_pvalue_threshold,
            max_psi=round(max(f.psi for f in feature_reports), 5),
            min_ks_pvalue=round(min(f.ks_pvalue for f in feature_reports), 6),
            drifted_features=drifted,
            warning_features=warnings,
            features=feature_reports,
            timestamp=now_iso,
        )
