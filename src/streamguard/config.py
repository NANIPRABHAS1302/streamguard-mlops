"""Business cost matrix, drift alert thresholds, rolling window, and SQLite configuration."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class StreamGuardConfig(BaseModel):
    """Runtime configuration for streamguard-mlops."""

    false_negative_cost_usd: float = Field(
        default=180.0,
        gt=0.0,
        description="Expected business loss in USD for each missed fraud transaction (FN).",
    )
    false_positive_cost_usd: float = Field(
        default=12.0,
        gt=0.0,
        description="Expected friction/review cost in USD for each wrongly blocked legitimate transaction (FP).",
    )
    psi_warning_threshold: float = Field(
        default=0.10,
        gt=0.0,
        description="PSI score above which a feature enters WARNING state.",
    )
    psi_alert_threshold: float = Field(
        default=0.20,
        gt=0.0,
        description="PSI score above which a feature triggers DRIFT_ALERT.",
    )
    ks_pvalue_threshold: float = Field(
        default=0.05,
        gt=0.0,
        lt=1.0,
        description="Two-sample KS test p-value threshold for statistically significant shift.",
    )
    drift_window_size: int = Field(
        default=250,
        ge=30,
        le=5000,
        description="Rolling window size of live transactions retained for drift evaluation.",
    )
    min_drift_samples: int = Field(
        default=30,
        ge=10,
        le=500,
        description="Minimum live transactions needed before firing drift alerts.",
    )
    training_samples: int = Field(
        default=6000,
        ge=500,
        le=50000,
        description="Number of synthetic imbalanced transactions used to train and evaluate the model.",
    )
    fraud_rate: float = Field(
        default=0.018,
        gt=0.002,
        lt=0.25,
        description="Target fraud prevalence (~1.8% severe class imbalance).",
    )
    random_seed: int = Field(default=42)
    db_path: Path = Field(
        default_factory=lambda: Path.cwd().resolve() / "streamguard.db",
        description="Path to the SQLite database storing scored transactions, alerts, and drift snapshots.",
    )

    @field_validator("db_path", mode="before")
    @classmethod
    def _resolve_db_path(cls, value: str | Path) -> Path:
        return Path(value).expanduser().resolve()

    @classmethod
    def from_env(cls) -> "StreamGuardConfig":
        """Build configuration from environment variables with safe production defaults."""
        return cls(
            false_negative_cost_usd=float(os.getenv("STREAMGUARD_FN_COST_USD", "180.0")),
            false_positive_cost_usd=float(os.getenv("STREAMGUARD_FP_COST_USD", "12.0")),
            psi_warning_threshold=float(os.getenv("STREAMGUARD_PSI_WARNING", "0.10")),
            psi_alert_threshold=float(os.getenv("STREAMGUARD_PSI_ALERT", "0.20")),
            ks_pvalue_threshold=float(os.getenv("STREAMGUARD_KS_PVALUE", "0.05")),
            drift_window_size=int(os.getenv("STREAMGUARD_DRIFT_WINDOW", "250")),
            training_samples=int(os.getenv("STREAMGUARD_TRAINING_SAMPLES", "6000")),
            random_seed=int(os.getenv("STREAMGUARD_SEED", "42")),
            db_path=os.getenv("STREAMGUARD_DB_PATH", str(Path.cwd().resolve() / "streamguard.db")),
        )
