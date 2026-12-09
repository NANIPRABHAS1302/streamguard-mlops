"""Deterministic synthetic imbalanced transaction stream generator with injectable covariate drift."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import numpy as np
from pydantic import BaseModel, Field

FEATURE_NAMES: tuple[str, ...] = (
    "amount",
    "velocity_1h",
    "distance_km",
    "device_trust_score",
    "merchant_risk",
    "hour_of_day",
    "is_international",
    "account_age_days",
)


class TransactionRecord(BaseModel):
    """Single card/payment transaction with canonical fraud-detection features."""

    transaction_id: str = Field(default_factory=lambda: f"tx_{uuid.uuid4().hex[:10]}")
    amount: float = Field(..., ge=0.01)
    velocity_1h: int = Field(..., ge=0)
    distance_km: float = Field(..., ge=0.0)
    device_trust_score: float = Field(..., ge=0.0, le=1.0)
    merchant_risk: float = Field(..., ge=0.0, le=1.0)
    hour_of_day: int = Field(..., ge=0, le=23)
    is_international: int = Field(..., ge=0, le=1)
    account_age_days: int = Field(..., ge=0)
    is_fraud: int | None = Field(default=None, ge=0, le=1)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_feature_vector(self) -> np.ndarray:
        return np.array(
            [
                float(self.amount),
                float(self.velocity_1h),
                float(self.distance_km),
                float(self.device_trust_score),
                float(self.merchant_risk),
                float(self.hour_of_day),
                float(self.is_international),
                float(self.account_age_days),
            ],
            dtype=np.float32,
        )


def generate_dataset(
    n_samples: int = 6000,
    *,
    fraud_rate: float = 0.018,
    seed: int = 42,
    inject_drift: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[TransactionRecord]]:
    """Generate a deterministic, severely imbalanced (~1.8% fraud) synthetic transaction dataset.

    When `inject_drift=True`, shifts covariate distributions (`amount`, `velocity_1h`,
    `distance_km`, `device_trust_score`) to simulate live production covariate/concept drift.
    """
    rng = np.random.default_rng(seed)

    # Base legitimate-like population features
    amount = np.clip(rng.lognormal(mean=3.85, sigma=0.75, size=n_samples), 1.0, 4500.0)
    velocity_1h = rng.poisson(lam=1.4, size=n_samples).astype(np.float64)
    distance_km = np.clip(rng.exponential(scale=28.0, size=n_samples), 0.0, 6000.0)
    device_trust_score = np.clip(rng.beta(a=6.5, b=2.0, size=n_samples), 0.01, 0.99)
    merchant_risk = np.clip(rng.beta(a=2.0, b=6.0, size=n_samples), 0.01, 0.99)
    hour_of_day = rng.integers(0, 24, size=n_samples).astype(np.float64)
    is_international = (rng.random(n_samples) < 0.09).astype(np.float64)
    account_age_days = np.clip(rng.gamma(shape=2.4, scale=210.0, size=n_samples), 1.0, 3650.0)

    if inject_drift:
        # Inject strong covariate shift simulating an attack wave / holiday pricing regime shift
        amount = np.clip(amount * 3.1 + rng.normal(240.0, 65.0, size=n_samples), 15.0, 12000.0)
        velocity_1h = velocity_1h + rng.poisson(lam=4.2, size=n_samples)
        distance_km = np.clip(distance_km * 2.6 + rng.exponential(scale=180.0, size=n_samples), 5.0, 10000.0)
        device_trust_score = np.clip(device_trust_score - 0.28, 0.01, 0.99)
        merchant_risk = np.clip(merchant_risk + 0.18, 0.01, 0.99)

    # Realistic latent log-odds combining nonlinear risk interactions + irreducible label noise
    night_flag = ((hour_of_day <= 4) | (hour_of_day >= 23)).astype(np.float64)
    new_account_flag = (account_age_days < 45.0).astype(np.float64)

    latent = (
        0.95 * np.log1p(amount / 120.0)
        + 0.42 * velocity_1h
        + 0.55 * np.log1p(distance_km / 80.0)
        - 3.4 * device_trust_score
        + 2.8 * merchant_risk
        + 0.65 * night_flag
        + 1.25 * is_international
        + 0.85 * new_account_flag
        + rng.normal(0.0, 0.85, size=n_samples)
    )

    # Calibrate logistic intercept via bisection so expected mean(probs) matches target `fraud_rate` (~1.8%)
    # while preserving realistic stochastic overlap near the decision boundary.
    scaled_latent = latent * 1.65
    lo, hi = -30.0, 30.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        mean_p = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(scaled_latent + mid, -30.0, 30.0)))))
        if mean_p < fraud_rate:
            lo = mid
        else:
            hi = mid
    intercept = 0.5 * (lo + hi)
    probs = 1.0 / (1.0 + np.exp(-np.clip(scaled_latent + intercept, -30.0, 30.0)))
    y = (rng.random(n_samples) < probs).astype(np.int32)

    # Guarantee at least a few positive labels for large training sets
    if n_samples >= 500 and int(y.sum()) < max(10, int(n_samples * fraud_rate * 0.6)):
        top_idx = np.argsort(latent)[::-1][: int(round(n_samples * fraud_rate))]
        y = np.zeros(n_samples, dtype=np.int32)
        y[top_idx] = 1

    # Add realistic secondary fraud burst signatures for positive examples (still overlapping with hard legit txns)
    fraud_mask = y == 1
    if np.any(fraud_mask):
        n_pos = int(fraud_mask.sum())
        amount[fraud_mask] = np.clip(amount[fraud_mask] * rng.uniform(1.3, 2.6, size=n_pos), 25.0, 12000.0)
        velocity_1h[fraud_mask] = velocity_1h[fraud_mask] + rng.poisson(lam=2.2, size=n_pos)
        device_trust_score[fraud_mask] = np.clip(
            device_trust_score[fraud_mask] - rng.uniform(0.10, 0.30, size=n_pos), 0.01, 0.99
        )

    x_matrix = np.column_stack(
        [
            amount,
            velocity_1h,
            distance_km,
            device_trust_score,
            merchant_risk,
            hour_of_day,
            is_international,
            account_age_days,
        ]
    ).astype(np.float32)

    now_iso = datetime.now(timezone.utc).isoformat()
    records = [
        TransactionRecord(
            transaction_id=f"tx_{seed}_{i:05d}",
            amount=round(float(x_matrix[i, 0]), 2),
            velocity_1h=int(round(float(x_matrix[i, 1]))),
            distance_km=round(float(x_matrix[i, 2]), 2),
            device_trust_score=round(float(x_matrix[i, 3]), 4),
            merchant_risk=round(float(x_matrix[i, 4]), 4),
            hour_of_day=int(round(float(x_matrix[i, 5]))) % 24,
            is_international=int(round(float(x_matrix[i, 6]))),
            account_age_days=max(0, int(round(float(x_matrix[i, 7])))),
            is_fraud=int(y[i]),
            timestamp=now_iso,
        )
        for i in range(n_samples)
    ]

    return x_matrix, y, records


class TransactionStreamGenerator:
    """Stateful generator producing deterministic normal or drifted live transaction batches."""

    def __init__(self, *, seed: int = 1000, fraud_rate: float = 0.018) -> None:
        self._counter = 0
        self._seed = seed
        self._fraud_rate = fraud_rate

    def next_batch(self, count: int = 25, *, inject_drift: bool = False) -> list[TransactionRecord]:
        self._counter += 1
        batch_seed = self._seed + self._counter * 97 + (50000 if inject_drift else 0)
        _, _, records = generate_dataset(
            n_samples=count,
            fraud_rate=self._fraud_rate * (2.2 if inject_drift else 1.0),
            seed=batch_seed,
            inject_drift=inject_drift,
        )
        return records
