# Real-time ML feature store and fraud detection platform

## Project overview

This platform serves XGBoost and LightGBM fraud detection ensembles through FastAPI under a sub-50ms P95 latency budget. It pairs PyFlink streaming window aggregations with DuckDB batch transforms, using Feast with Redis for sub-1ms online lookups and MinIO S3 for historical joins. Prefect 3 orchestrates continuous training, with drift monitoring from Evidently AI and telemetry exported to Prometheus and Streamlit.

## Architecture and tech stack

```mermaid
flowchart TD
    subgraph Sources [Data Sources & Streaming Broker]
        producer["Transaction Producer<br/>(Redpanda / Kafka Broker)"]:::source
        raw_parquet["Historical Raw Logs<br/>(Batch Parquet Files)"]:::source
    end

    subgraph DualPath [Dual-Path Feature Engine]
        flink["PyFlink Stream Engine<br/>(1m / 5m / 1h / 24h Windows)"]:::flink
        duckdb["DuckDB Batch Engine<br/>(7d / 30d Historical Aggs)"]:::duckdb
    end

    subgraph FeatureStore [Feast Feature Store]
        redis["Online Store: Redis 7.2<br/>(< 1ms Low-Latency Feature Lookup)"]:::redis
        minio["Offline Store: MinIO S3<br/>(Hive-Partitioned Lakehouse Parquet)"]:::minio
        feast_registry["Feast Registry & Serving Engine<br/>(Derived Feature Transforms)"]:::feast
    end

    subgraph Quality [Data Quality & Drift Governance]
        dq_gate["Vectorized DQ Gate<br/>(Schema Validation Assertions)"]:::quality
        evidently["Evidently AI<br/>(Data Drift & Performance Reports)"]:::quality
        dlq["Dead Letter Queue (DLQ)<br/>(Quarantine Store Parquet)"]:::quality
    end

    subgraph ML [Machine Learning & Continuous Training]
        ensemble["Model Ensemble<br/>(XGBoost + LightGBM Blending)"]:::ml
        shap["SHAP Explainability<br/>(Feature Importance & Summary Plots)"]:::ml
        prefect["Prefect 3 Orchestrator<br/>(Hybrid CT & Materialization Flow)"]:::orchestrator
    end

    subgraph Serving [Serving & Analytics Layer]
        fastapi["FastAPI Model Serving REST API<br/>(/predict Endpoint < 50ms P95 SLA)"]:::serving
        streamlit["Streamlit Analytics Dashboard<br/>(Real-Time Monitoring UI)"]:::viz
        prometheus["Prometheus Telemetry<br/>(Redis & System Metrics)"]:::viz
    end

    %% Flow lines
    producer -->|Stream Ingest| flink
    raw_parquet -->|Batch Processing| duckdb

    flink -->|Push Stream Features| redis
    flink -.->|Quarantine Errors| dlq

    duckdb -->|DQ Assertions| dq_gate
    dq_gate -->|Write Lakehouse Partitions| minio

    minio -->|Feast Materialize Sync| redis
    redis -->|Online Feature Lookup| feast_registry
    feast_registry -->|Serve Feature Vector| ensemble

    ensemble -->|Model Artifacts| fastapi
    ensemble -->|Generate SHAP Plots| shap

    prefect -->|Orchestrate 4-Step Pipeline| duckdb
    prefect -->|Trigger Retrain on Drift| evidently
    prefect -->|Materialize Batch Features| redis

    fastapi -->|Inference Scores & Metrics| streamlit
    redis -.->|Export Telemetry| prometheus

    %% Style Classes
    classDef source fill:#E5E7EB,stroke:#9CA3AF,color:#1F2937,stroke-width:2px;
    classDef flink fill:#FFEDD5,stroke:#FB923C,color:#7C2D12,stroke-width:2px;
    classDef duckdb fill:#FFFBEB,stroke:#F59E0B,color:#92400E,stroke-width:2px;
    classDef redis fill:#FEE2E2,stroke:#EF4444,color:#7F1D1D,stroke-width:2px;
    classDef minio fill:#E0F2FE,stroke:#0284C7,color:#075985,stroke-width:2px;
    classDef feast fill:#F3E8FF,stroke:#A855F7,color:#581C87,stroke-width:2px;
    classDef quality fill:#FEF3C7,stroke:#F59E0B,color:#78350F,stroke-width:2px;
    classDef ml fill:#D1FAE5,stroke:#10B981,color:#065F46,stroke-width:2px;
    classDef orchestrator fill:#E0E7FF,stroke:#6366F1,color:#3730A3,stroke-width:2px;
    classDef serving fill:#CCFBF1,stroke:#14B8A6,color:#115E59,stroke-width:2px;
    classDef viz fill:#FAE8FF,stroke:#D946EF,color:#701A75,stroke-width:2px;
```

- Workflow orchestration: ![Prefect](https://img.shields.io/badge/Prefect-3.8.1-070219?style=flat&logo=prefect&logoColor=white)
- Stream processing: ![Apache Flink](https://img.shields.io/badge/Apache%20Flink-1.18.1-E6522C?style=flat&logo=apacheflink&logoColor=white) (`PyFlink`) + ![Redpanda](https://img.shields.io/badge/Redpanda-Kafka-EC1C24?style=flat&logo=redpanda&logoColor=white)
- Batch processing: ![DuckDB](https://img.shields.io/badge/DuckDB-0.10.1-FFF000?style=flat&logo=duckdb&logoColor=black)
- Feature store: ![Feast](https://img.shields.io/badge/Feast-0.38.0-3776AB?style=flat&logo=feast&logoColor=white)
- Storage: ![Redis](https://img.shields.io/badge/Redis-7.2-DC382D?style=flat&logo=redis&logoColor=white) (online store) + ![MinIO](https://img.shields.io/badge/MinIO-S3-C72C48?style=flat&logo=minio&logoColor=white) (offline lakehouse)
- Data quality and drift: ![Evidently AI](https://img.shields.io/badge/Evidently%20AI-0.4.0-6366F1?style=flat)
- ML and serving: ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4.1-F7931E?style=flat&logo=scikitlearn&logoColor=white) + ![FastAPI](https://img.shields.io/badge/FastAPI-0.110.0-009688?style=flat&logo=fastapi&logoColor=white)
- Observability: ![Streamlit](https://img.shields.io/badge/Streamlit-1.32-FF4B4B?style=flat&logo=streamlit&logoColor=white) + ![Prometheus](https://img.shields.io/badge/Prometheus-2.50.0-E6522C?style=flat&logo=prometheus&logoColor=white)
- Containerization: ![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)

## Feature store schema and feature matrix

Feature definitions are divided into streaming velocity, historical batch, and on-demand derivations:

| Feature group | Source engine and store | Feature name | Data type | Transformation logic | Target consumer |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `card_stream_features` | Direct Python / PyFlink to Redis | `trans_count_1m`<br>`trans_count_5m`<br>`trans_count_1h`<br>`total_amount_1h`<br>`avg_amount_1h`<br>`avg_amount_24h`<br>`stddev_amount_24h`<br>`max_amount_24h`<br>`c2_count_sum_1h` | `Int64`<br>`Int64`<br>`Int64`<br>`Float64`<br>`Float64`<br>`Float64`<br>`Float64`<br>`Float64`<br>`Float64` | Sliding window aggregations over live transactions to track velocity and recent spending amounts | Redis store and FastAPI serving |
| `card_batch_features` | DuckDB to MinIO Lakehouse (Feast) | `trans_count_7d`<br>`trans_count_30d`<br>`avg_amount_30d`<br>`max_amount_30d`<br>`distinct_addr_7d`<br>`days_since_last_trans` | `Int64`<br>`Int64`<br>`Float64`<br>`Float64`<br>`Int64`<br>`Float64` | Historical profiles calculated over transaction lakehouse partitions | Offline training joins and Redis online materialization |
| `derived_features` | Python (`derive_transaction_features`) | `amount_ratio_30d`<br>`is_amount_gt_30d_max` | `Float64`<br>`Float64` | Calculated at request and training time:<br>• `amount / (avg_amount_30d + 1.0)`<br>• `1.0 if amount > max_amount_30d else 0.0` | FastAPI serving and training pipeline |

> [!NOTE]
> The model ensemble evaluates 17 features: 8 stream velocity features from Redis (`trans_count_1m`, `trans_count_5m`, `trans_count_1h`, `total_amount_1h`, `avg_amount_1h`, `avg_amount_24h`, `stddev_amount_24h`, `max_amount_24h`), 6 batch features from Feast (`trans_count_7d`, `trans_count_30d`, `avg_amount_30d`, `max_amount_30d`, `distinct_addr_7d`, `days_since_last_trans`), the incoming `TransactionAmt`, and 2 on-demand derived features (`amount_ratio_30d`, `is_amount_gt_30d_max`).

## Data quality, governance, and drift

```mermaid
flowchart LR
    subgraph StreamGov [Stream Governance]
        stream_in["Raw Kafka Stream"] --> flink_val{"Stream Validator"}
        flink_val -->|Valid Payload| redis_sync["Redis Online HSET"]
        flink_val -->|Corrupted / Negative| dlq_stream["Stream DLQ Parquet"]
    end

    subgraph BatchGov [Batch Quality Gate]
        duckdb_out["DuckDB Aggregates"] --> dq_gate{"Vectorized DQ Gate"}
        dq_gate -->|Pass Constraints| minio_store["MinIO Lakehouse S3"]
        dq_gate -->|Quarantine Errors| dlq_batch["Batch DLQ Parquet"]
    end

    subgraph DriftRetrain [Drift-Driven CT]
        minio_store --> evidently_drift["Evidently AI Drift Test"]
        evidently_drift -->|Drift Detected| retrain["Prefect CT Flow Trigger"]
        evidently_drift -->|No Drift Flagged| keep["Preserve Model Artifact"]
    end
```

### Vectorized data quality gate (`src/quality/data_assert.py`)
- Validates non-null entity keys (`card_id`), positive transaction amounts, non-negative counts, and finite numeric values in a single vectorized pass.
- Writes invalid records to `data/lakehouse/dlq/batch_errors.parquet` while the main batch pipeline continues running.

### Dead letter queue quarantine (`data/lakehouse/dlq/`)
- Streaming records with invalid JSON, negative amounts, or missing card IDs write to `stream_errors.parquet` without interrupting stream processing.

### Drift-driven continuous training (`src/quality/feature_monitoring.py`)
- Runs distribution divergence tests comparing production feature values against baseline data.
- Outputs an audit report to `dashboards/feature_drift_report.html` and flags Prefect to trigger retraining when drift exceeds threshold.

### Fail-closed outage guard (`src/api/main.py`)
- If Redis is unreachable during live inference (`check_redis_health == False`), the API flags `ALERT: INFRA_OUTAGE_MANUAL_REVIEW` with `is_fraud=1` and `fraud_score=1.0`. Suspicious or unverified transactions are queued for manual review.

### Sliding window hydration (`src/streaming/flink_feature_job.py`)
- The stream processor records event timestamps into Redis sorted sets (`card:{card_id}:events_window`) with a 24-hour TTL.
- On container or process restart, the stream processor reads historical events back from Redis into in-memory deques to restore window state.

## Inference API contracts (`/predict`)

### Request contract
```json
{
  "card_id": "11556",
  "current_amount": 750.0
}
```

### Standard response contract (< 50ms P95 SLA)
```json
{
  "card_id": "11556",
  "is_fraud": 0,
  "fraud_score": 0.2000,
  "decision": "APPROVED",
  "decision_threshold": 0.5000,
  "xgb_score": 0.2000,
  "lgb_score": 0.2000,
  "latency_ms": 2.08,
  "features_used": {
    "trans_count_1m": 1.0,
    "trans_count_5m": 2.0,
    "trans_count_1h": 2.0,
    "total_amount_1h": 150.0,
    "avg_amount_1h": 75.0,
    "avg_amount_24h": 65.0,
    "stddev_amount_24h": 15.0,
    "max_amount_24h": 200.0,
    "trans_count_7d": 5.0,
    "trans_count_30d": 20.0,
    "avg_amount_30d": 150.0,
    "max_amount_30d": 500.0,
    "distinct_addr_7d": 2.0,
    "days_since_last_trans": 1.5,
    "TransactionAmt": 250.0,
    "amount_ratio_30d": 1.66,
    "is_amount_gt_30d_max": 0.0
  }
}
```

### Fail-closed response contract (Redis unreachable)
```json
{
  "card_id": "11556",
  "is_fraud": 1,
  "fraud_score": 1.0000,
  "decision": "ALERT: INFRA_OUTAGE_MANUAL_REVIEW",
  "decision_threshold": 0.5000,
  "xgb_score": 1.0000,
  "lgb_score": 1.0000,
  "latency_ms": 0.52,
  "features_used": {}
}
```

## Pipeline workflow

### Feature ingestion
- Stream processing: Consumes transactions from Redpanda or Kafka (`raw_transactions`). Calculates sliding window counts (1m, 5m, 1h) and amounts (24h average, standard deviation, and maximum) and writes them to Redis.
- Window recovery: Window events persist to Redis sorted sets (`card:{card_id}:events_window`) with a 24-hour TTL, allowing in-memory deques to rebuild state on process restarts.
- Dead letter queue: Malformed JSON, negative transaction amounts, or missing entity keys route to `data/lakehouse/dlq/stream_errors.parquet`.
- Batch lakehouse: DuckDB computes 7-day and 30-day windowed metrics (`trans_count_7d`, `trans_count_30d`, `avg_amount_30d`, `max_amount_30d`, `distinct_addr_7d`, `days_since_last_trans`) from historical logs and writes partitioned Parquet files to MinIO.

### Feature store and dataset preparation
- Point-in-time training preparation (`src/ml/prepare_dataset.py`): Uses DuckDB window functions (`RANGE BETWEEN ... PRECEDING AND CURRENT ROW`) partitioned by `card_id` and sorted by `TransactionDT`. Reconstructs historical rolling windows (1m to 30d) without lookahead leakage.
- Offline joins: Feast joins historical batch features with labels for model training and offline evaluation.
- Online materialization: Copies batch features from MinIO Parquet into Redis using `store.materialize()`.
- Derived features: Calculates `amount_ratio_30d` and `is_amount_gt_30d_max` in Python via `derive_transaction_features()` during both training and live serving.

### Continuous training and model ensemble
- Dataset refresh: Step 4 of the Prefect pipeline calls `prepare_training_dataset()` prior to model training.
- Ensemble model: Blends predictions from XGBoost and LightGBM classifiers to maximize Precision-Recall AUC and ROC-AUC.
- Explainability: Generates SHAP value rankings and summary plots (`dashboards/shap_summary_beeswarm.png`).
- Retraining triggers: Prefect executes retraining on a weekly schedule or when Evidently AI flags feature drift.

### Model serving and observability
- FastAPI serving (`src/api/main.py`): Fetches stream features from Redis, retrieves batch features via Feast, computes derived features, and scores transactions in under 50ms at P95.
- Outage protection: Triggers `ALERT: INFRA_OUTAGE_MANUAL_REVIEW` if Redis drops.
- Prefect orchestration (`src/orchestration/execute.py`): Coordinates the four pipeline stages: batch aggregation, Feast materialization, drift checks, and model retraining.
- Streamlit dashboard (`dashboards/app.py`): Displays transactions, fraud alerts, model metrics, SHAP charts, and drift status with automatic fallback to local pipeline evaluation if FastAPI is offline.
- Prometheus: Scrapes Redis memory, operation counts, and exporter metrics.

## Project structure

```
ml-feature-store-platform/
│
├── feature_repository/                # Feast Feature Store Definitions
│   ├── entities.py                    # Card entity schema definition (card_id primary key)
│   ├── feature_store.yaml             # Feast provider, registry & online/offline store config
│   └── features.py                    # Batch Feature View & FileSource definitions
│
├── src/                               # System Core Source Code
│   ├── api/                           # Low-Latency Model Serving REST API
│   │   └── main.py                    # FastAPI server (< 50ms P95 SLA) fetching online features & scoring fraud
│   │
│   ├── config/                        # System Configurations
│   │   ├── __init__.py
│   │   └── settings.py                # Pydantic Settings loading environment variables & system paths
│   │
│   ├── ml/                            # Machine Learning Engine & Model Training
│   │   ├── ensemble.py                # Blended Model Ensemble wrapper (XGBoost + LightGBM)
│   │   ├── evaluate.py                # Model evaluation (PR-AUC, ROC-AUC, Confusion Matrix)
│   │   ├── explain.py                 # SHAP explainability analysis & summary plot generation
│   │   ├── prepare_dataset.py         # Offline feature joiner & train/test split dataset builder
│   │   └── train.py                   # Model ensemble training pipeline execution script
│   │
│   ├── offline/                       # Batch Feature Engine
│   │   └── batch_feature_job.py       # DuckDB analytical job: computes 7d/30d historical aggregates
│   │
│   ├── orchestration/                 # Prefect Workflow Engine
│   │   └── execute.py                 # 4-Step Prefect 3 Flow (Lakehouse, Materialize, Drift, CT)
│   │
│   ├── producer/                      # Event Simulation Stream Producer
│   │   └── producer.py                # High-frequency Redpanda/Kafka producer (normal transactions & fraud bursts)
│   │
│   ├── quality/                       # Data Quality & Drift Detection Governance
│   │   ├── data_assert.py             # Vectorized DataFrame Schema assertions & quality constraints
│   │   └── feature_monitoring.py      # Evidently AI feature drift analysis & HTML report generator
│   │
│   ├── streaming/                     # Real-Time Processing Engine
│   │   └── flink_feature_job.py       # Dual-engine job (Direct/Flink): sliding window aggregations & DLQ output
│   │
│   └── utils/                         # Infrastructure Client Utilities
│       ├── logger.py                  # Standardized ISO-8601 logging utility
│       ├── minio_client.py            # MinIO S3 object storage client & bucket helper
│       └── redis_client.py            # Redis client wrapper with connection pooling & healthchecks
│
├── dashboards/                        # UI & Monitoring Configurations
│   ├── app.py                         # Interactive Streamlit BI & Fraud Analytics Dashboard
│   └── prometheus.yml                 # Prometheus scrapers configuration (Redis exporter)
│
├── data/                              # Local Storage & Lakehouse Partitions
│   ├── batch_features.parquet         # Historical batch feature store output
│   └── lakehouse/                     # Partitioned Parquet Lakehouse & DLQ quarantine files
│
├── models/                            # Serialized Machine Learning Artifacts
│   └── ensemble_fraud_model.joblib    # Trained model ensemble binary (XGBoost + LightGBM)
│
├── tests/                             # Comprehensive Modular Test Suite (pytest)
│   ├── test_api_serving.py            # FastAPI REST API serving & inference tests
│   ├── test_config_logger.py          # Settings, ISO Logger & Ensemble verification tests
│   ├── test_ml_training.py            # Cost Matrix & Decision Threshold tests
│   ├── test_quality_gate.py           # Data Quality Gate & Quarantine tests
│   ├── test_serving_latency_benchmark.py # Sub-50ms Warm-Path Serving SLA Latency Benchmark
│   ├── test_streaming_sink.py         # DualPathRedisFeatureSink & DLQ Isolation tests
│   └── test_utils_clients.py          # MinIO & Redis Client connection & health tests
│
├── conftest.py                        # Root Pytest Configuration & Mock Fixtures
├── docker-compose.yml                 # Full stack container configuration (Redpanda, Redis, MinIO, Prometheus)
├── requirements.txt                   # Dependencies manifest
└── .env.example                       # Environment variables template
```

## How to run

### 1. Clone and configure environment

```bash
git clone <your-repo-url>
cd ml-feature-store-platform
cp .env.example .env
```

### 2. Launch infrastructure services

Start the core services (Redpanda, Redis, MinIO, Redis Exporter, Prometheus):

```bash
# Core services
docker compose up -d

# Optional Flink cluster for distributed stream processing
docker compose --profile flink up -d
```

Service endpoints:
- Redpanda console: `http://localhost:8080`
- MinIO console: `http://localhost:9001` (User: `minioadmin`, Password: `minioadminpassword`)
- Prometheus: `http://localhost:9090`
- Redis exporter: `http://localhost:9121`
- Flink web dashboard: `http://localhost:8081` (with `--profile flink`)

### 3. Set up Python virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Run test suite

Run the test suite across the 7 modules:

```bash
PYTHONPATH=. pytest -v
```

### 5. Run pipeline orchestration

Run the 4-step Prefect orchestration pipeline to generate batch features, validate data quality, materialize features into Redis, run drift analysis, and train the model ensemble:

```bash
PYTHONPATH=. python src/orchestration/execute.py
```

To run as a scheduled daemon:
```bash
PYTHONPATH=. python src/orchestration/execute.py --serve --cron "0 0 * * 0"
```

### 6. Start stream producer and processing job

Run the event producer and processor in separate terminal sessions:

```bash
# Terminal 1: Event producer
PYTHONPATH=. python src/producer/producer.py

# Terminal 2: Stream processor (standalone direct engine)
PYTHONPATH=. python src/streaming/flink_feature_job.py --engine direct

# Or with distributed PyFlink (requires Flink Docker profile)
PYTHONPATH=. python src/streaming/flink_feature_job.py --engine flink
```

### 7. Launch model serving API

Start the FastAPI inference server:

```bash
PYTHONPATH=. python src/api/main.py
```

Interactive API documentation is available at `http://localhost:8000/docs`.

Sample `/predict` request:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"card_id": "11556", "current_amount": 750.0}'
```

### 8. Launch Streamlit dashboard

Start the dashboard for transaction monitoring, SHAP charts, and drift reports:

```bash
streamlit run dashboards/app.py
```

Open `http://localhost:8501` in your browser.
