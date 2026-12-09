"""FastAPI control plane and WebSocket real-time fraud & drift streaming API."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from streamguard import __version__
from streamguard.config import StreamGuardConfig
from streamguard.data_generator import TransactionRecord, TransactionStreamGenerator
from streamguard.drift import DataDriftMonitor, DriftReport
from streamguard.model import FraudDetectionModel, ModelEvaluationReport, PredictionResult
from streamguard.store import StreamGuardStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"


class ConnectionManager:
    """Tracks active WebSocket subscribers and broadcasts live fraud/drift events."""

    def __init__(self) -> None:
        self._active: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._active.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self._active:
            self._active.remove(websocket)

    async def broadcast(self, message: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self._active):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


class StreamGuardEngine:
    """Lazy-bootstrapped MLOps engine coordinating LightGBM, drift monitor, generator, and SQLite."""

    def __init__(self, config: StreamGuardConfig | None = None) -> None:
        self.config = config or StreamGuardConfig.from_env()
        self.model = FraudDetectionModel(self.config)
        self.generator = TransactionStreamGenerator(
            seed=self.config.random_seed + 1000,
            fraud_rate=self.config.fraud_rate,
        )
        self.store = StreamGuardStore(self.config.db_path)
        self.ws_manager = ConnectionManager()
        self._drift_monitor: DataDriftMonitor | None = None
        self._ready = False

    def ensure_ready(self) -> None:
        if not self._ready:
            report = self.model.train()
            self._drift_monitor = DataDriftMonitor(self.model.reference_matrix, self.config)
            self.store.save_model_evaluation(report, datetime.now(timezone.utc).isoformat())
            self._ready = True

    @property
    def drift_monitor(self) -> DataDriftMonitor:
        self.ensure_ready()
        assert self._drift_monitor is not None
        return self._drift_monitor

    def get_model_metrics(self) -> ModelEvaluationReport:
        self.ensure_ready()
        return self.model.evaluation_report

    def score_transaction(self, tx: TransactionRecord) -> tuple[PredictionResult, DriftReport]:
        self.ensure_ready()
        pred = self.model.predict(tx)
        self.drift_monitor.observe(tx)
        self.store.save_transaction(tx, pred)
        drift_report = self.drift_monitor.evaluate()
        return pred, drift_report

    def simulate_batch(
        self,
        *,
        count: int = 40,
        inject_drift: bool = False,
        reset_drift_window: bool = False,
    ) -> dict[str, Any]:
        self.ensure_ready()
        if reset_drift_window:
            self.drift_monitor.reset()

        batch = self.generator.next_batch(count=count, inject_drift=inject_drift)
        events: list[dict[str, Any]] = []
        decision_counts = {"APPROVE": 0, "REVIEW": 0, "BLOCK": 0}

        for tx in batch:
            pred = self.model.predict(tx)
            self.drift_monitor.observe(tx)
            self.store.save_transaction(tx, pred)
            decision_counts[pred.decision] += 1
            events.append(
                {
                    "transaction": tx.model_dump(mode="json"),
                    "prediction": pred.model_dump(mode="json"),
                }
            )

        drift_report = self.drift_monitor.evaluate()
        self.store.save_drift_snapshot(drift_report)

        return {
            "ingested": len(batch),
            "inject_drift": inject_drift,
            "decisions": decision_counts,
            "drift": drift_report.model_dump(mode="json"),
            "recent_events": events[-10:],
        }


class PredictRequest(BaseModel):
    """Single-transaction inference payload."""

    transaction_id: str | None = None
    amount: float = Field(..., ge=0.01)
    velocity_1h: int = Field(..., ge=0)
    distance_km: float = Field(..., ge=0.0)
    device_trust_score: float = Field(..., ge=0.0, le=1.0)
    merchant_risk: float = Field(..., ge=0.0, le=1.0)
    hour_of_day: int = Field(..., ge=0, le=23)
    is_international: int = Field(..., ge=0, le=1)
    account_age_days: int = Field(..., ge=0)


class SimulateStreamRequest(BaseModel):
    """Batch stream ingestion payload with optional covariate drift injection."""

    count: int = Field(default=50, ge=1, le=500)
    inject_drift: bool = Field(default=False)
    reset_drift_window: bool = Field(default=False)


def create_app(
    config: StreamGuardConfig | None = None,
    engine: StreamGuardEngine | None = None,
) -> FastAPI:
    """Create and configure the StreamGuard MLOps FastAPI application."""
    active_engine = engine or StreamGuardEngine(config or StreamGuardConfig.from_env())

    application = FastAPI(
        title="streamguard-mlops Control Plane",
        version=__version__,
        description="Real-Time Anomaly & Fraud Detection MLOps Pipeline with LightGBM, Cost-Sensitive Thresholding, and PSI/KS Drift Monitoring.",
    )
    application.state.engine = active_engine

    @application.get("/", response_class=HTMLResponse)
    def serve_dashboard() -> HTMLResponse:
        if not INDEX_HTML_PATH.exists():
            return HTMLResponse("<h1>Dashboard template missing</h1>", status_code=500)
        return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))

    @application.get("/api/health")
    def health_check() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "streamguard-mlops",
            "version": __version__,
            "model_ready": active_engine._ready,
            "cost_matrix": {
                "false_negative_cost_usd": active_engine.config.false_negative_cost_usd,
                "false_positive_cost_usd": active_engine.config.false_positive_cost_usd,
            },
            "drift_thresholds": {
                "psi_warning": active_engine.config.psi_warning_threshold,
                "psi_alert": active_engine.config.psi_alert_threshold,
                "ks_pvalue": active_engine.config.ks_pvalue_threshold,
            },
        }

    @application.get("/api/model/metrics", response_model=ModelEvaluationReport)
    def get_model_metrics() -> ModelEvaluationReport:
        return active_engine.get_model_metrics()

    @application.post("/api/predict")
    async def predict_transaction(payload: PredictRequest) -> dict[str, Any]:
        tx_kwargs = payload.model_dump(exclude_none=True)
        tx = TransactionRecord(**tx_kwargs)
        pred, drift = active_engine.score_transaction(tx)
        event = {
            "type": "transaction",
            "transaction": tx.model_dump(mode="json"),
            "prediction": pred.model_dump(mode="json"),
            "drift_status": drift.overall_status,
            "max_psi": drift.max_psi,
        }
        await active_engine.ws_manager.broadcast(event)
        return {
            "transaction": tx.model_dump(mode="json"),
            "prediction": pred.model_dump(mode="json"),
            "drift_status": drift.overall_status,
        }

    @application.post("/api/stream/simulate")
    async def simulate_stream(payload: SimulateStreamRequest | None = None) -> dict[str, Any]:
        req = payload or SimulateStreamRequest()
        result = active_engine.simulate_batch(
            count=req.count,
            inject_drift=req.inject_drift,
            reset_drift_window=req.reset_drift_window,
        )
        for item in result["recent_events"]:
            await active_engine.ws_manager.broadcast(
                {
                    "type": "transaction",
                    "transaction": item["transaction"],
                    "prediction": item["prediction"],
                    "drift_status": result["drift"]["overall_status"],
                    "max_psi": result["drift"]["max_psi"],
                }
            )
        await active_engine.ws_manager.broadcast(
            {
                "type": "drift_update",
                "drift": result["drift"],
                "counts": active_engine.store.get_counts(),
            }
        )
        return result

    @application.get("/api/drift", response_model=DriftReport)
    def get_drift() -> DriftReport:
        return active_engine.drift_monitor.evaluate()

    @application.get("/api/alerts")
    def get_alerts(limit: int = Query(default=40, ge=1, le=200)) -> dict[str, Any]:
        active_engine.ensure_ready()
        alerts = active_engine.store.get_alerts(limit=limit)
        counts = active_engine.store.get_counts()
        return {
            "counts": counts,
            "alerts": [item.model_dump(mode="json") for item in alerts],
        }

    @application.websocket("/ws/stream")
    async def websocket_stream(websocket: WebSocket) -> None:
        """Real-time WebSocket stream broadcasting scored transactions and PSI/KS drift status."""
        active_engine.ensure_ready()
        await active_engine.ws_manager.connect(websocket)
        try:
            await websocket.send_json(
                {
                    "type": "snapshot",
                    "metrics": active_engine.get_model_metrics().model_dump(mode="json"),
                    "drift": active_engine.drift_monitor.evaluate().model_dump(mode="json"),
                    "counts": active_engine.store.get_counts(),
                }
            )
            while True:
                msg = await websocket.receive_json()
                action = str(msg.get("action", "")).lower()
                if action == "simulate":
                    count = max(1, min(int(msg.get("count", 5)), 100))
                    inject_drift = bool(msg.get("inject_drift", False))
                    batch = active_engine.generator.next_batch(count=count, inject_drift=inject_drift)
                    for tx in batch:
                        pred, drift = active_engine.score_transaction(tx)
                        await websocket.send_json(
                            {
                                "type": "transaction",
                                "transaction": tx.model_dump(mode="json"),
                                "prediction": pred.model_dump(mode="json"),
                                "drift_status": drift.overall_status,
                                "max_psi": drift.max_psi,
                            }
                        )
                    drift_report = active_engine.drift_monitor.evaluate()
                    active_engine.store.save_drift_snapshot(drift_report)
                    await websocket.send_json(
                        {
                            "type": "drift_update",
                            "drift": drift_report.model_dump(mode="json"),
                            "counts": active_engine.store.get_counts(),
                        }
                    )
                elif action == "reset_drift":
                    active_engine.drift_monitor.reset()
                    await websocket.send_json(
                        {
                            "type": "drift_update",
                            "drift": active_engine.drift_monitor.evaluate().model_dump(mode="json"),
                            "counts": active_engine.store.get_counts(),
                        }
                    )
                elif action == "ping":
                    await websocket.send_json({"type": "pong"})
        except WebSocketDisconnect:
            active_engine.ws_manager.disconnect(websocket)

    return application


app = create_app()
