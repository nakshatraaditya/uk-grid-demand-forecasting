# UK Grid Demand Forecasting — End-to-End MLOps

![CI](https://github.com/nakshatraaditya/uk-grid-demand-forecasting/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)

**🔴 Live API (Google Cloud Run):** https://grid-demand-api-359251346586.europe-west2.run.app/docs
&nbsp;·&nbsp; try `/health` for status, `/docs` for the interactive UI.
*(Scales to zero, so the first request after idle takes ~10–15s to wake; warm p50 latency is ~30 ms — an intentional cost trade for a day-ahead workload that runs a few times per hour.)*

A production-style machine learning system that forecasts UK national electricity
demand (half-hourly, day-ahead) and keeps itself healthy: it ingests live grid and
weather data, trains a gradient-boosted model behind a baseline-beating quality gate,
serves it through a containerized API, verifies every change in CI, and retrains
itself when the incoming data drifts.

**Headline result:** cuts day-ahead forecast error **38% vs the seasonal-naive
baseline** (7.8% → **4.9% MAPE**, ~1,200 MW MAE) on an 11-month chronological
holdout, trained on **4.5 years** of half-hourly data (79k+ records).

---

## Architecture

```mermaid
flowchart LR
    subgraph Data
        NESO[NESO grid API<br/>half-hourly demand]
        OM[Open-Meteo<br/>5-city weather]
    end
    subgraph Pipeline
        ING[Ingest<br/>retry + validate + upsert]
        FE[Features<br/>leakage-safe lags + calendar]
        BASE[Seasonal-naive<br/>baseline]
    end
    subgraph Training
        TRAIN[LightGBM + early stopping]
        MLF[(MLflow<br/>tracking + registry)]
        GATE{Beats<br/>baseline?}
    end
    subgraph Serving
        API[FastAPI<br/>/predict /health]
        DOCK[Docker image<br/>baked champion]
    end
    subgraph Ops
        MON[Evidently drift +<br/>performance monitor]
        CI[GitHub Actions CI<br/>lint · test · container smoke]
    end

    NESO --> ING
    OM --> ING
    ING --> FE --> TRAIN
    FE --> BASE --> GATE
    TRAIN --> MLF
    TRAIN --> GATE
    GATE -->|yes| MLF
    MLF -->|champion alias| DOCK
    DOCK --> API
    API --> MON
    MON -->|drift / degradation| TRAIN
    CI -.verifies.-> API
```

## Tech stack

| Layer | Tools |
|---|---|
| Data & features | Python, pandas, pyarrow, requests |
| Model | LightGBM (gradient boosting) |
| Experiment tracking & registry | MLflow (SQLite backend) |
| Serving | FastAPI, Pydantic, Uvicorn |
| Packaging | Docker (layer-cached, non-root, healthcheck) |
| CI/CD | GitHub Actions (lint → test → build → container smoke test) |
| Deployment | Google Cloud Run (serverless, scale-to-zero) |
| Monitoring | Evidently (data drift + performance degradation) |
| Quality | pytest (60 tests, fully offline), ruff |

## Key engineering decisions

- **Beat the baseline or don't ship.** The model is only registered as `champion`
  if it beats a seasonal-naive forecast on the same test window — automated quality
  control, not vibes.
- **Leakage-safe features.** Every lag is ≥ 48 half-hourly periods; rolling stats are
  shifted past the horizon before windowing; features are computed on a complete time
  grid so lags stay correct across data gaps. A dedicated test suite pins this down.
- **Everything UTC, DST-aware.** UK settlement periods count from *local* midnight, so
  clock-change days have 46 or 50 periods. Calendar features use local wall-clock time.
- **One feature pipeline for training and serving.** `POST /forecast` takes raw recent
  demand plus a weather forecast and builds features with the same `compute_features`
  used in training; a parity test asserts online and offline features are identical,
  including across the March clock change.
- **Train/serve decoupling.** The API loads `models:/griddemand-lgbm@champion` by alias;
  deploying a new model is a retrain, not a redeploy. Rollback is a one-line alias change.
- **Immutable deployment artifact.** The champion is baked into the Docker image, so
  "which model is in prod?" is answered by the image tag.
- **Idempotent, resilient ingestion.** Retries with backoff, physical-plausibility
  validation, metadata-driven resource discovery, timestamp upserts safe to re-run.

## Why LightGBM (and not Prophet, N-BEATS, or a TFT)

Half-hourly UK demand is dominated by strong daily and weekly seasonality,
weather and calendar effects — patterns a well-featured gradient-booster
captures cheaply and interpretably.

- **Prophet** handles seasonality out of the box but is univariate on regressors
  and slow to iterate on; adding weather + calendar interactions is awkward.
- **N-BEATS / TFT** are strong on longer horizons and irregular series, but at
  79k half-hourly rows and a single national target the extra capacity buys
  little accuracy for a lot of training cost, tuning surface, and inference
  latency — and cold-starting a PyTorch model on Cloud Run's 2 GB tier is
  painful.
- **LightGBM** trains in seconds on this dataset, early-stops cleanly, exposes
  feature importances the baseline gate can be argued against, and serves in
  milliseconds from a small container. It's the honest pick for the horizon,
  data size, and deployment envelope this project actually operates in.

The quality gate is deliberately model-agnostic: swapping LightGBM for a
neural forecaster is a `models/train.py` change, and the champion is whichever
candidate beats the seasonal-naive baseline on the same holdout.

## Results

| Model | MAPE | MAE (MW) | Test window |
|---|---|---|---|
| Seasonal-naive (daily) | 7.83% | 1,995 | 11 months, chronological holdout |
| **LightGBM champion** | **4.89%** | **1,205** | same |

### Limitations of the headline number

- **Weather is observed, not forecast.** Training and the holdout use Open-Meteo's
  *archive* (what the weather turned out to be). A real day-ahead forecast only has a
  weather *forecast*, so 4.9% MAPE is an upper bound on live accuracy; expect it to
  degrade by however much the day-ahead weather forecast is wrong. The fix is to train
  on Open-Meteo's historical-forecast archive, which records what was forecast at the time.
- **No holiday feature.** Bank holidays look like ordinary weekdays to the model, even
  though demand on them behaves more like a weekend. A UK bank-holiday flag is a cheap
  next step.
- The quality gate compares against the daily seasonal-naive forecast (`lag_48`) on the
  same window; it does not yet compare against the previous champion.

## Quickstart

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                             # 60 tests, offline

python scripts/backfill.py --years 2022 2023 2024 2025 2026
python scripts/build_features.py
python scripts/train.py                               # logs to MLflow, gates, promotes

python scripts/export_model.py
docker build -t grid-demand-api .
docker run -p 8000:8000 grid-demand-api
curl localhost:8000/health
```

Interactive API docs at `http://localhost:8000/docs`.

### API

| Endpoint | Input | Use |
|---|---|---|
| `POST /forecast` | `history`: observed `{ts_utc, nd_mw}` covering 336 to 48 half-hours before each target; `targets`: `{ts_utc, temperature_2m, wind_speed_10m, cloud_cover}` per period to forecast (max 48, i.e. one day past the last observation) | Recommended. Features are computed server-side. |
| `POST /predict` | Up to 96 rows of the 15 engineered features | Kept for existing clients; the caller must compute features itself. |
| `GET /health`, `GET /ping`, `POST /invocations` | | Health checks and the SageMaker container contract. |

```bash
# history = the last 8 days of observed demand, targets = tomorrow's weather forecast
curl -X POST localhost:8000/forecast -H 'Content-Type: application/json' -d @request.json
# {"forecast":[{"ts_utc":"2026-02-09T08:00:00Z","demand_mw":36995.3}, ...],
#  "model_name":"griddemand-lgbm","model_version":"1"}
``` Experiment history:
`mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Operations

```bash
python scripts/ingest.py --days 90     # daily incremental pull
python scripts/monitor.py              # drift + performance report; retrain verdict
python scripts/monitor.py --retrain    # act on the verdict
```

### Feature snapshots

```python
from griddemand.features.build import build
from griddemand.features import store

df = build()                     # (re)compute the feature table
v  = store.write(df)             # content-hashed Parquet snapshot + manifest row
latest = store.read("latest")    # reload the most recent snapshot
print(v.version, v.rows, v.git_sha)
```


## Project layout

```
src/griddemand/
├── config.py            # central config, env-overridable
├── http.py              # retry/backoff/timeout wrapper
├── ingest/              # NESO demand + Open-Meteo weather, upserts
├── features/            # leakage-safe feature engineering
├── models/              # training, MLflow registry, baseline
├── serving/             # FastAPI app + Pydantic schemas
└── monitoring/          # Evidently drift + retrain decision
scripts/                 # thin CLI entry points
tests/                   # 60 offline, fixture-based tests
.github/workflows/ci.yml # lint · test · docker build · container smoke test
Dockerfile
```

## Data sources (free, keyless)

- **NESO Historic + Daily Demand Data** — half-hourly national demand (ND/TSD)
- **Open-Meteo** — hourly weather for 5 UK metros, population-weighted to a national series

---


## License

MIT — see [LICENSE](./LICENSE).

## Further reading in this repo

- [`docs/monitoring.md`](./docs/monitoring.md) — what the drift/performance reports contain and the exact retrain rules
- [`docs/monitoring/example_2026-09-13/`](./docs/monitoring/example_2026-09-13/) — a real Evidently drift report + JSON verdict from a real run of the monitor
- [`src/griddemand/features/store.py`](./src/griddemand/features/store.py) — minimal offline feature store (content-hashed Parquet snapshots + a JSONL manifest) and why Feast is overkill here
- [`deploy/deploy_cloud_run.sh`](./deploy/deploy_cloud_run.sh) — one-shot build + push + deploy to Cloud Run
- [`deploy/terraform/`](./deploy/terraform/) — same deployment as a reproducible Terraform module
- [`deploy/deploy_sagemaker.sh`](./deploy/deploy_sagemaker.sh) — the AWS SageMaker serverless path


*Built as a hands-on study of production ML engineering: MLOps, containerization,
CI/CD, cloud deployment, and model monitoring.*