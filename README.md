# `streamguard-mlops` v1.0

A **Real-Time Anomaly & Fraud Detection MLOps Pipeline** built with **Python 3.12**, **FastAPI**, **WebSockets**, **LightGBM 4.7+**, **SciPy**, and **SQLite** — featuring severe class-imbalance handling (`~1.7%` fraud rate), **cost-sensitive threshold optimization**, sub-millisecond scoring (`0.18 ms`), and live **PSI + Kolmogorov-Smirnov (KS) data-drift monitoring** with a dark-mode streaming dashboard.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Producers["Transaction Sources"]
        Client["API Clients<br/>(POST /api/predict)"]
        Sim["Stream Simulator<br/>(Normal | Inject Drift)"]
    end

    subgraph Engine["streamguard-mlops v1.0"]
        API["FastAPI + WebSocket Server<br/>/api/predict · /api/stream/simulate<br/>/api/drift · /api/alerts · WS /ws/stream"]
        Model["Imbalance-Aware LightGBM<br/>scale_pos_weight=6.0 · Sub-ms Booster<br/>Cost-Sensitive Threshold t*"]
        Drift["Live Data-Drift Monitor<br/>Rolling Window (N=250)<br/>PSI & Two-Sample KS Test"]
        Store[("SQLite Store<br/>scored_transactions · drift_snapshots<br/>model_evaluations")]
    end

    subgraph Ops["Real-Time Observability"]
        UI["Obsidian & Crimson Dashboard<br/>Live WS Feed · PSI Meters · Drift Controls"]
    end

    Client --> API
    Sim --> API
    API --> Model --> Store
    API --> Drift --> Store
    API <-->|WS /ws/stream| UI
```

---

## Cost-Sensitive Threshold vs. Naive `0.50`

In fraud detection with severe class imbalance (`~1.7%` prevalence), false negatives and false positives carry asymmetric financial consequences:

- **False Negative (Missed Fraud)**: **\$180.00**
- **False Positive (Manual Review / Friction)**: **\$12.00** (`15:1` cost ratio)

Measured on the held-out stratified test split (`1,200` transactions, `seed=42`, `lightgbm 4.7.0`):

| Metric | Naive Threshold (`t = 0.50`) | Cost-Sensitive Optimal (`t* = 0.04`) | Delta / Business Impact |
| --- | :---: | :---: | --- |
| **PR-AUC / ROC-AUC** | `0.7323` / `0.9829` | `0.7323` / `0.9829` | Threshold-independent ranking |
| **Fraud Recall** | `65.0%` (`TP=13`, `FN=7`) | **`90.0%`** (`TP=18`, `FN=2`) | **+25.0 pp fraud caught** |
| **Precision / False Positives** | `81.3%` (`FP=3`) | `21.2%` (`FP=67`) | Intentional review trade-off |
| **Expected Business Loss** | `\$1,296.00` | **`\$1,164.00`** | **\$132.00 saved (`-10.2%`) per 1.2k txns** |
| **Projected Savings / 1M Txns** | Baseline | **~`\$110,000` saved** | Automated via validation sweep |
| **Avg Inference Latency** | `0.181 ms` | **`0.181 ms`** | Sub-millisecond LightGBM booster |

Three-tier real-time decisioning uses `block_threshold = t*` (`0.04`) and `review_threshold = 0.55 * t*` (`0.022`) to route every transaction to **`APPROVE`**, **`REVIEW`**, or **`BLOCK`** along with its top 3 contributing risk factors.

---

## Live Data-Drift Monitoring (PSI + KS Test)

`DataDriftMonitor` compares every feature in the rolling live window (`default=250` transactions) against the training reference distribution:

- **Population Stability Index (PSI)**: Quantile-binned (or discrete for binary features) distribution divergence (`WARNING >= 0.10`, `DRIFT_ALERT >= 0.20`).
- **Two-Sample Kolmogorov-Smirnov (KS) Test**: Non-parametric shift test (`p < 0.05` triggers `WARNING`).
- **Injectable Drift Mode**: Calling `POST /api/stream/simulate` with `{"count": 80, "inject_drift": true}` shifts `amount`, `velocity_1h`, `distance_km`, `device_trust_score`, and `merchant_risk`, immediately driving PSI above `0.20` and flipping the live dashboard status to **`DRIFT_ALERT`**.

---

## FastAPI & WebSocket Endpoints

| Protocol & Path | Description |
| --- | --- |
| `GET /` | Dark-mode red-and-black control plane with live WebSocket feed, PR-AUC/savings KPIs, PSI meters, and one-click drift injection. |
| `GET /api/health` | Service status, cost matrix, and drift alert thresholds. |
| `GET /api/model/metrics` | Held-out PR-AUC, ROC-AUC, optimal vs. naive `0.50` threshold metrics, expected cost saved, latency, and feature importances. |
| `POST /api/predict` | Scores a single transaction with `fraud_probability`, `APPROVE`/`REVIEW`/`BLOCK`, `latency_ms`, and `top_risk_factors`. |
| `POST /api/stream/simulate` | Ingests a batch of `N` transactions (normal or `inject_drift=true`), updates rolling drift stats, and broadcasts over WebSockets. |
| `GET /api/drift` | Returns per-feature PSI, KS statistic/p-value, reference vs. live means, and overall `HEALTHY`/`WARNING`/`DRIFT_ALERT` status. |
| `GET /api/alerts` | Lists recent `BLOCK` and `REVIEW` alerts with aggregate decision counts. |
| `WS /ws/stream` | Live WebSocket streaming initial snapshot, scored transactions, and real-time drift status updates (`simulate`, `reset_drift`, `ping`). |

---

## Quickstart

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install --no-deps -e .

uvicorn streamguard.api:app --host 127.0.0.1 --port 8000 --reload
```

Open **http://127.0.0.1:8000/** and click **Simulate Batch (50)** or **Inject Drift (80)** to observe live WebSocket scoring and real-time PSI/KS drift alerts.

---

## Test Results

```bash
pytest -v
```

- **`24 passed` — 0 failed, 0 warnings** (Python 3.12.10, `lightgbm 4.7.0`, `scikit-learn 1.9.1`, `pytest 9.2.0`)
- Covers:
  - `tests/test_data_generator.py` — 1.7% severe class imbalance, determinism, covariate drift shifting, stream batching.
  - `tests/test_model.py` — LightGBM training, PR-AUC/ROC-AUC sanity, cost-sensitive threshold beating naive `0.50`, sub-ms scoring, risk explanations.
  - `tests/test_drift.py` — Continuous & binary PSI math, healthy baseline behavior, `DRIFT_ALERT` on shifted batches, window reset.
  - `tests/test_store.py` — Lazy SQLite initialization, transaction & alert persistence, drift & evaluation snapshots.
  - `tests/test_api_and_ws.py` — All REST endpoints (`/`, `/api/health`, `/api/model/metrics`, `/api/predict`, `/api/stream/simulate`, `/api/drift`, `/api/alerts`) and WebSocket `/ws/stream`.
