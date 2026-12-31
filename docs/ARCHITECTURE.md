# AgroSense ML — Complete Technical Documentation & Architecture Guide

This document provides the full engineering specification for **AgroSense ML**: every module, protocol, data contract, ML pipeline step, database table, security control, environment variable, deployment flow, and design decision in the repository.

> Looking for the quick-start overview? See [README.md](../README.md).

---

## Table of Contents

1. [System Overview & Design Goals](#1-system-overview--design-goals)
2. [Repository Structure & Module Responsibilities](#2-repository-structure--module-responsibilities)
3. [System Architecture Diagram](#3-system-architecture-diagram)
4. [Protocols, Interfaces & Data Contracts](#4-protocols-interfaces--data-contracts)
5. [Complete Project Workflow & Lifecycles](#5-complete-project-workflow--lifecycles)
6. [Machine Learning Pipeline & Benchmarks](#6-machine-learning-pipeline--benchmarks)
7. [Database Schema & Persistence](#7-database-schema--persistence)
8. [Web UI Architecture & Routes](#8-web-ui-architecture--routes)
9. [Security & Input Validation Controls](#9-security--input-validation-controls)
10. [Configuration & Environment Variables](#10-configuration--environment-variables)
11. [Docker Deployment & CI/CD Pipeline](#11-docker-deployment--cicd-pipeline)
12. [Testing & Code Quality](#12-testing--code-quality)
13. [Known Limitations & Roadmap](#13-known-limitations--roadmap)

---

## 1. System Overview & Design Goals

AgroSense ML transforms an exploratory Google Colab prototype (`dirtydataset.csv` + notebook cells) into a structured, production-ready **Django + Django REST Framework + scikit-learn** decision-support platform.

### Core Problems Solved vs. the Colab Prototype
| Colab Prototype Issue | AgroSense ML Solution |
|---|---|
| Hardcoded `/content/dirtydataset.csv` path & IPython-only `display()` / `pip list` | Configurable `DATA_DIR` / `--dataset` CLI flag in `manage.py train_model` |
| Missing `LabelEncoder` in `pickle.dump` (raw integer predictions) | Bundles full `Pipeline` + `LabelEncoder` + metadata in `crop_model_bundle.joblib` via `joblib` |
| Mean imputation (`fillna`) and `StandardScaler` fit on entire dataset before splitting (data leakage) | Stratified 80/20 `train_test_split` *before* fitting `SimpleImputer(strategy="median")` and `StandardScaler` inside `sklearn.pipeline.Pipeline` |
| Single split evaluation (`random_state=2`) with no model comparison | 5-Fold `StratifiedKFold` CV benchmarking across Random Forest, Decision Tree, SVM (RBF), and SVM (Linear) |
| Model reloaded from disk per call; no web/API layer | `@lru_cache` singleton loader shared by both a Web UI and a versioned DRF REST API |
| No validation, persistence, tests, or packaging | Canonical `FEATURE_SPECS` bounds, `FiniteFloatField`, ORM audit logs, 16 pytest tests, Ruff lint, Docker + PostgreSQL, GitHub Actions CI |

---

## 2. Repository Structure & Module Responsibilities

```text
Crop prediction/
├── .github/workflows/
│   └── ci.yml                       # GitHub Actions: Ruff + Django checks + migrations check + pytest
├── config/                          # Django project configuration package
│   ├── settings.py                  # Env-driven config, DB routing, WhiteNoise, DRF, OpenAPI settings
│   ├── urls.py                      # Root URL router (admin, UI, /api/v1/, /api/schema/, /api/docs/)
│   ├── wsgi.py                      # WSGI entrypoint for Gunicorn (config.wsgi:application)
│   └── asgi.py                      # ASGI entrypoint
├── data/
│   └── dirtydataset.csv             # Source training dataset (2,200 rows, 22 crops, 17 missing cells)
├── docs/
│   └── ARCHITECTURE.md              # This technical reference document
├── predictor/                       # Core Django application
│   ├── admin.py                     # Django Admin registrations for PredictionRecord & BatchPredictionJob
│   ├── apps.py                      # PredictorConfig AppConfig
│   ├── constants.py                 # Single source of truth: FEATURE_SPECS, FEATURE_ORDER, SAMPLE_PROFILES, CROP_CATEGORIES
│   ├── forms.py                     # FiniteFloatField, CropPredictionForm, BatchCSVUploadForm
│   ├── models.py                    # PredictionRecord & BatchPredictionJob ORM models
│   ├── urls.py                      # Web UI URL routes
│   ├── views.py                     # UI controllers + multi-encoding CSV reader helper
│   ├── api/
│   │   ├── serializers.py           # DRF serializers with _validate_finite and canonical bounds
│   │   ├── urls.py                  # /api/v1/ URL routes
│   │   └── views.py                 # Health, Predict, Batch Predict, Metrics, History API views
│   ├── management/commands/
│   │   └── train_model.py           # `python manage.py train_model` CLI command
│   ├── migrations/
│   │   ├── 0001_initial.py          # Initial schema for PredictionRecord & BatchPredictionJob
│   │   └── 0002_alter_predictionrecord_source.py  # Restricts Source choices to ui and api
│   ├── ml/
│   │   ├── pipeline.py              # Dataset audit, leakage-free CV benchmark, artifact export
│   │   └── artifacts/
│   │       ├── crop_model_bundle.joblib  # Serialized winning Pipeline + LabelEncoder + metadata
│   │       ├── metrics.json         # Evaluation metrics, importances, dataset audit, per-class F1
│   │       └── crop_profiles.json   # Per-crop feature stats (min, p25, median, mean, p75, max)
│   ├── services/
│   │   ├── inference.py             # @lru_cache model loader, alias normalizer, predict_single, predict_batch
│   │   └── records.py               # ORM persistence & formula-injection-safe CSV exporters
│   ├── templates/predictor/
│   │   ├── base.html                # Shared layout, sticky nav, Tailwind CSS CDN, Chart.js CDN
│   │   ├── index.html               # Single-sample predictor, 1-click presets, Top-3 bars, Fit Audit
│   │   ├── dashboard.html           # Chart.js benchmarks, importances, imputation audit, per-class F1
│   │   ├── batch.html               # CSV upload, recent jobs, KPI cards, collapsible crop pills, preview
│   │   └── history.html             # Filterable audit log, CSV export, custom Tailwind delete modal
│   ├── templatetags/
│   │   └── crop_extras.py           # `fmt_num` filter for clean tabular numeric display
│   └── tests/
│       ├── test_ml_pipeline.py      # Pipeline training, imputation, aliases, escaping, custom index tests
│       ├── test_views_and_forms.py  # UI views, NaN rejection, cp1252 CSV, 2,200-row upload, history tests
│       └── test_api.py              # REST API, OpenAPI schema auth check, batch job logging tests
├── .env.example                     # Example environment variables template
├── .gitignore                       # Excludes .venv/, db.sqlite3, staticfiles/, .env, caches
├── Dockerfile                       # Multi-step python:3.12-slim build + runtime migrate & Gunicorn
├── docker-compose.yml               # Orchestrates PostgreSQL 16 + Django/Gunicorn web service
├── manage.py                        # Django CLI entrypoint
├── pyproject.toml                   # Pytest & Ruff configuration
├── requirements.txt                 # Python dependencies (including psycopg[binary] for PostgreSQL)
└── README.md                        # Project overview & quick start
```

---

## 3. System Architecture Diagram

```mermaid
flowchart TB
    subgraph Offline["Offline ML Training (CLI)"]
        CSV["data/dirtydataset.csv<br/>2,200 rows · 22 crops · 17 nulls"] --> CMD["manage.py train_model"]
        CMD --> PIPE["predictor/ml/pipeline.py<br/>Stratified 80/20 split + 5-Fold CV"]
        PIPE --> JOBLIB["crop_model_bundle.joblib<br/>(Pipeline + LabelEncoder)"]
        PIPE --> METRICS["metrics.json"]
        PIPE --> PROFILES["crop_profiles.json"]
    end

    subgraph Clients["Clients & Consumers"]
        Browser["Web Browser<br/>(HTML Forms + Chart.js)"]
        APIClient["REST Clients<br/>(curl / PowerShell / Postman / IoT)"]
        Swagger["Swagger UI<br/>(/api/docs/)"]
    end

    subgraph Server["Django Application Server (runserver / Gunicorn WSGI)"]
        MW["Middleware Stack<br/>Security · WhiteNoise · Session · CSRF"]
        UI["Web UI Views<br/>predictor/views.py"]
        API["DRF API v1 Views<br/>predictor/api/views.py"]
        SCHEMA["drf-spectacular<br/>(/api/schema/ · OAS 3.0)"]
        INF["Inference Service<br/>predictor/services/inference.py<br/>(@lru_cache Singleton)"]
        REC["Records Service<br/>predictor/services/records.py"]
    end

    subgraph Storage["Relational Database"]
        DB[("SQLite (local dev)<br/>PostgreSQL 16 (Docker / prod)<br/>PredictionRecord · BatchPredictionJob")]
    end

    Browser -->|"HTTP GET/POST + CSRF"| MW --> UI
    APIClient -->|"HTTP GET/POST JSON"| MW --> API
    Swagger -->|"fetch() JSON"| MW --> API
    Swagger -->|"GET YAML/JSON"| SCHEMA

    UI --> INF
    API --> INF
    JOBLIB -.->|"Loaded once"| INF
    METRICS -.->|"Cached read"| INF
    PROFILES -.->|"Cached read"| INF

    UI --> REC --> DB
    API --> REC --> DB
```

### Architectural Layering Principles
1. **Single Source of Truth (`constants.py`):** `FEATURE_SPECS` drives the ML column ordering, Django form bounds/widgets, DRF serializer bounds/OpenAPI descriptions, and UI unit labels.
2. **Thin Controllers, Reusable Services:** Both `predictor/views.py` and `predictor/api/views.py` validate transport-specific input (`CropPredictionForm` vs. `CropInputSerializer`), then delegate ML inference to `predictor/services/inference.py` and DB/CSV writes to `predictor/services/records.py`.
3. **Stateless In-Memory Caching:** Serialized artifacts are read from disk once per worker process via `@lru_cache` (`maxsize=4` for model bundle, `maxsize=8` for JSON artifacts). Re-running `train_model` invokes `clear_artifact_cache()`.

---

## 4. Protocols, Interfaces & Data Contracts

### 4.1 Transport & Application Protocols
| Layer | Protocol / Standard | Implementation |
|---|---|---|
| Network / Transport | HTTP/1.1 (HTTPS in cloud via reverse proxy) | `SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")` when proxy flag enabled |
| Python Server Interface | **WSGI** (`config.wsgi:application`) | Django `runserver` (dev) / **Gunicorn** 2 workers (Docker/prod) |
| Static Assets | HTTP with immutable hashed manifests | **WhiteNoise** (`CompressedManifestStaticFilesStorage`) |
| REST API Format | JSON (`application/json`), stateless (`AllowAny`, no auth classes) | **Django REST Framework** (DRF) with `PageNumberPagination` (`PAGE_SIZE = 20`) |
| API Specification | **OpenAPI Specification 3.0 (OAS 3.0)** | **drf-spectacular** serving schema at `/api/schema/` and Swagger UI at `/api/docs/` |
| Web UI Forms | `application/x-www-form-urlencoded` (single predict, delete) & `multipart/form-data` (CSV upload) | Protected by Django `CsrfViewMiddleware` + `CSRF_TRUSTED_ORIGINS` |
| Database Wire Protocol | SQLite file I/O (local) / PostgreSQL wire protocol (Docker & prod) | Django ORM + `dj-database-url` + `psycopg[binary]` v3 |
| Serialization Formats | `joblib` (ML bundle), UTF-8 JSON (metrics/profiles), CSV (RFC 4180 export) | `joblib`, Python `json`, Python `csv` |

> **Why is `DEFAULT_AUTHENTICATION_CLASSES` set to `[]`?**  
> This disables DRF's default `SessionAuthentication` and `BasicAuthentication` so the JSON REST API is cleanly stateless (no CSRF enforcement on `POST /api/v1/...` even when browser cookies exist) and removes misleading `Authorize` / padlock icons from Swagger UI (`/api/docs/`).

### 4.2 REST API Endpoints (`/api/v1/`)

| Method | Endpoint | Purpose | Success Status | Error Statuses |
|---|---|---|---|---|
| `GET` | `/api/v1/health/` | Readiness probe reporting `model_loaded`, `model_name`, `trained_at`, `num_classes`, `dataset_rows` | `200 OK` (`status: "ok"`) | `503 Service Unavailable` (`status: "degraded"`) |
| `POST` | `/api/v1/predict/` | Single soil/climate prediction with Top-3 crops & agronomic fit audit; logs `PredictionRecord(source="api")` | `201 Created` | `400 Bad Request`, `503 Service Unavailable` |
| `POST` | `/api/v1/predict/batch/` | Vectorized JSON batch inference (`1` to `500` samples); logs `BatchPredictionJob("api_batch.json")` | `200 OK` | `400 Bad Request`, `503 Service Unavailable` |
| `GET` | `/api/v1/metrics/` | Returns full `metrics.json` (benchmarks, dataset audit, importances, per-class F1) | `200 OK` | `404 Not Found` |
| `GET` | `/api/v1/history/` | Paginated `PredictionRecord` list (20/page); supports `?crop=<name>&source=ui\|api&page=<n>` | `200 OK` | — |
| `GET` | `/api/schema/` | OpenAPI 3.0 schema (YAML by default; `?format=json` for JSON) | `200 OK` | — |
| `GET` | `/api/docs/` | Interactive Swagger UI consuming `/api/schema/` | `200 OK` | — |

#### Example `POST /api/v1/predict/` Request
```json
{
  "N": 90,
  "P": 42,
  "K": 43,
  "temperature": 20.88,
  "humidity": 82.0,
  "ph": 6.5,
  "rainfall": 202.94
}
```

#### Example `POST /api/v1/predict/` Response (`201 Created`, live Rice sample)
```json
{
  "record_id": 1,
  "predicted_crop": "rice",
  "display_name": "Rice",
  "category": "Cereal",
  "confidence": 94.5,
  "model_name": "Random Forest",
  "top_predictions": [
    { "crop": "rice", "display_name": "Rice", "category": "Cereal", "probability": 94.5 },
    { "crop": "jute", "display_name": "Jute", "category": "Fiber Crop", "probability": 5.5 },
    { "crop": "pomegranate", "display_name": "Pomegranate", "category": "Fruit", "probability": 0.0 }
  ],
  "feature_analysis": [
    {
      "feature": "N",
      "label": "Nitrogen (N)",
      "unit": "mg/kg",
      "submitted": 90.0,
      "ideal_min": 69.25,
      "ideal_median": 80.0,
      "ideal_max": 91.0,
      "observed_min": 60.0,
      "observed_max": 99.0,
      "status": "optimal",
      "note": "Within ideal interquartile range"
    }
  ]
}
```
*(All 7 features are returned inside `feature_analysis`; `N` is shown above for brevity.)*

#### Other Endpoint Contracts
- **`GET /api/v1/health/`:** `{ "status": "ok", "model_loaded": true, "model_name": "Random Forest", "trained_at": "...", "num_classes": 22, "dataset_rows": 2200 }`
- **`POST /api/v1/predict/batch/`:** Request `{ "samples": [ { "N": ..., "P": ..., "K": ..., "temperature": ..., "humidity": ..., "ph": ..., "rainfall": ... } ] }` (`1–500` items). Response `{ "model_name", "total_rows", "succeeded_rows", "failed_rows", "summary_counts", "results": [...] }`.
- **`GET /api/v1/metrics/`:** Full contents of `predictor/ml/artifacts/metrics.json`.
- **`GET /api/v1/history/`:** Standard DRF paginated object `{ "count", "next", "previous", "results": [...] }` (`20` rows/page).

#### Client Testing Methods
- **PowerShell (`Invoke-RestMethod`):** Hashtable piped to `ConvertTo-Json` and posted with `-ContentType "application/json"`.
- **PowerShell (`curl.exe`):** Use `curl.exe` (not the `curl` alias) with JSON piped via `-d "@-"`.
- **Git Bash / Linux / macOS (`curl`):** Standard `curl -X POST ... -d '{...}'`.
- **Postman Desktop:** Import `http://127.0.0.1:8000/api/schema/` with `No Auth` to load all 5 endpoints automatically.
- **Offline CLI:** `python manage.py shell -c "from predictor.services.inference import predict_single; ..."` (runs without starting `runserver`).

### 4.3 CSV Ingestion & Export Protocol
- **Accepted Upload Constraints (`BatchCSVUploadForm`):** `.csv` extension, max `5 MB`, `1` to `10,000` rows.
- **Encoding Fallback (`_read_uploaded_csv`):** Decodes bytes sequentially with `utf-8-sig` (strips UTF-8 BOM), `cp1252`, and `latin-1`.
- **Delimiter Detection:** Parses comma-separated CSV first; if only 1 column is detected, retries with `pd.read_csv(..., sep=None, engine="python")` to support `;` and `\t` delimiters.
- **Header Alias Normalization (`normalize_batch_columns`):** Strips whitespace/BOM, lowercases, replaces spaces with `_`, and maps synonyms (avoiding duplicate collisions):
  - `n`, `nitrogen` → `N`
  - `p`, `phosphorus`, `phosphorous` → `P`
  - `k`, `potassium` → `K`
  - `temperature`, `temp` → `temperature`
  - `humidity`, `hum`, `relative_humidity` → `humidity`
  - `ph`, `soil_ph` → `ph`
  - `rainfall`, `rain` → `rainfall`
- **Row-Level Imputation vs. Error Flagging:** Empty/blank feature cells are allowed (and imputed by the pipeline's `SimpleImputer`), *unless* the entire row is blank, contains non-numeric text, contains `NaN`/`Inf`, or falls outside `FEATURE_SPECS` bounds.
- **Schema Error Diagnostics:** Missing required columns raise a `ValueError` listing up to 12 detected columns plus `(+N more)` if wider.
- **Export Safety (`_safe_csv_cell`):** Non-numeric string values starting with `=`, `+`, `-`, `@`, `\t`, or `\r` are prefixed with `'` to block spreadsheet formula injection (`CWE-1236`), while genuine negative numbers (e.g., `-2.5`) stay unquoted.
- **Exported CSV Column Schemas:**
  - **Batch download (`predicted_<filename>.csv`):** `row_number, N, P, K, temperature, humidity, ph, rainfall, status, predicted_crop, confidence_pct, error`
  - **History export (`prediction_history.csv`):** `id, created_at, source, model_name, N, P, K, temperature, humidity, ph, rainfall, predicted_crop, confidence_pct` *(directly round-trippable back into `POST /batch/`)*
  - **Sample template (`sample_soil_plots.csv`):** `N, P, K, temperature, humidity, ph, rainfall` (5 preset profiles; row 1 leaves `N` blank to demonstrate median imputation)

---

## 5. Complete Project Workflow & Lifecycles

### 5.0 Master End-to-End Workflow (Plain-English Overview)
```mermaid
flowchart TD
    P1["Phase 1: Data & Offline Training<br/>dirtydataset.csv → manage.py train_model"] --> P2["Phase 2: Artifact Export<br/>.joblib bundle + metrics.json + crop_profiles.json"]
    P2 --> P3["Phase 3: DB Migration & Server Boot<br/>migrate → runserver / Gunicorn + @lru_cache"]
    P3 --> P4A["Phase 4a: Single Prediction<br/>Web UI (/) or API (/api/v1/predict/)"]
    P3 --> P4B["Phase 4b: Batch Prediction<br/>CSV (/batch/) or JSON (/api/v1/predict/batch/)"]
    P3 --> P4C["Phase 4c: Model Insights<br/>Dashboard (/dashboard/) & /api/v1/metrics/"]
    P4A --> P5A["PredictionRecord Saved<br/>source = 'ui' or 'api'"]
    P4B --> P5B["BatchPredictionJob Saved<br/>1 summary row + downloadable CSV"]
    P5A --> P6["Phase 5: History Audit & Export<br/>Filter · Export Filtered CSV · Delete modal"]
    P5B --> P7["Phase 6: CI/CD & Production Deploy<br/>GitHub Actions (16 tests) → Docker + Postgres 16"]
    P6 --> P7
```

**Step-by-step walkthrough of how the entire system works from start to finish:**
1. **Phase 1 — Data Loading & Leakage-Free Training (Offline):**  
   `python manage.py train_model` reads `data/dirtydataset.csv`, normalizes labels, audits missing values (`17` blank cells across 7 features), encodes `label` with `LabelEncoder`, and splits `80/20` *stratified* **before** touching feature values. Each candidate model (`Random Forest`, `Decision Tree`, `SVM RBF`, `SVM Linear`) runs inside its own `sklearn.pipeline.Pipeline` with `SimpleImputer(strategy="median")` (plus `StandardScaler` for SVMs), is scored with 5-fold `StratifiedKFold` CV, and evaluated on the untouched 440-row test set.
2. **Phase 2 — Artifact Export:**  
   The winning pipeline (`Random Forest`, `99.43%` CV / `99.32%` test accuracy) is bundled with `LabelEncoder` and metadata into `crop_model_bundle.joblib`. Evaluation metrics go to `metrics.json`, and per-crop `min / p25 / median / mean / p75 / max` quantiles go to `crop_profiles.json`. The in-memory cache is cleared immediately.
3. **Phase 3 — Database Setup & Server Boot:**  
   `python manage.py migrate` ensures `predictor_predictionrecord`, `predictor_batchpredictionjob`, and Django's built-in tables (`django_session`, `auth_*`) exist in **SQLite** (local dev) or **PostgreSQL 16** (Docker/cloud). When the server (`runserver` or `gunicorn`) receives its first inference request, `inference.py` loads the `.joblib` and `.json` artifacts **once** into RAM via `@lru_cache`.
4. **Phase 4 — Live Inference & Analytics:**  
   - **Single Predict (`/` or `POST /api/v1/predict/`):** Validates all 7 inputs (`min/max` + finite check) → calls `predict_single()` → computes Top-3 crop probabilities + Agronomic Fit Audit (`optimal / acceptable / low / high` vs. `p25–p75`) → inserts 1 `PredictionRecord` → returns HTML (UI) or `201 Created` JSON (API).
   - **Batch Predict (`/batch/` or `POST /api/v1/predict/batch/`):** For CSV uploads, clears any stale session download, decodes `utf-8-sig`/`cp1252`/`latin-1`, auto-detects `,`/`;`/`\t`, maps header aliases (`nitrogen` → `N`, etc.), allows blank cells (imputed by the pipeline) while flagging bad rows, runs vectorized `predict_proba()`, logs **1** `BatchPredictionJob`, stores formula-safe CSV in `django_session` for download, and shows KPIs + collapsible crop pills + a 50-row preview.
   - **Insights (`/dashboard/` or `GET /api/v1/metrics/`):** Reads cached `metrics.json` and live DB counts to render `Chart.js` benchmark, feature importance, imputation audit, and 22-crop F1 charts with dynamic Y-axis scaling.
5. **Phase 5 — Audit Log, Filtered Export & Round-Trip (`/history/`):**  
   Filters `PredictionRecord` rows by `crop` and `source` (`ui` / `api`), paginates (`15/page` UI, `20/page` API), exports the currently applied filter as `prediction_history.csv` (which contains all 7 feature columns and can be re-uploaded straight into `/batch/`), and deletes single rows through a custom Tailwind confirmation modal (`@require_POST`).
6. **Phase 6 — Automated Quality Checks & Containerized Deployment:**  
   Every push/PR triggers GitHub Actions (`ruff check .`, `manage.py check`, `makemigrations --check --dry-run`, `pytest` — `16` isolated tests using temp artifact directories). For deployment, `docker compose up --build` builds `python:3.12-slim` with WhiteNoise static files + trained ML artifacts, brings up PostgreSQL 16 with a persistent volume, runs `migrate` at startup, and serves traffic via Gunicorn.

### 5.1 Single Prediction Flow (Web UI vs. REST API)
```mermaid
sequenceDiagram
    actor User
    participant Browser as Web UI (POST /)
    participant Client as API Client (POST /api/v1/predict/)
    participant Val as Form / Serializer Validator
    participant Inf as inference.py (predict_single)
    participant Cache as @lru_cache Bundle & Profiles
    participant DB as SQLite / PostgreSQL

    alt Web UI
        User->>Browser: Submit 7 sensor inputs + CSRF token
        Browser->>Val: CropPredictionForm (FiniteFloatField + bounds)
    else REST API
        User->>Client: Send JSON payload (no CSRF/auth)
        Client->>Val: CropInputSerializer (_validate_finite + bounds)
    end

    Val->>Inf: Ordered dict of 7 finite floats
    Inf->>Cache: _load_bundle_cached() + get_crop_profiles()
    Cache-->>Inf: Fitted Pipeline, LabelEncoder, quantiles
    Inf->>Inf: predict_proba() -> Top-3 + analyze_feature_fit()
    Inf-->>Val: Prediction dict
    Val->>DB: log_prediction(..., source="ui" or "api")
    alt Web UI
        Browser-->>User: 200 OK (rendered index.html)
    else REST API
        Client-->>User: 201 Created (JSON + record_id)
    end
```

### 5.2 Batch CSV Upload & Download Flow
```mermaid
sequenceDiagram
    actor User
    participant View as views.batch_predict_view
    participant Sess as Django Session
    participant Inf as inference.py (predict_batch)
    participant DB as Database (BatchPredictionJob)

    User->>View: POST /batch/ (multipart CSV file)
    View->>Sess: Pop stale last_batch_csv & last_batch_filename
    View->>View: Validate extension, size (<=5 MB), encoding, delimiter, rows (<=10,000)
    View->>Inf: predict_batch(df)
    Inf->>Inf: normalize_batch_columns() + reset_index(drop=True)
    Inf->>Inf: validate_batch_dataframe() (bounds, isfinite, allows blank cells)
    Inf->>Inf: Vectorized pipeline.predict_proba(valid_df)
    Inf-->>View: Summary counts + per-row ok/error results
    View->>DB: log_batch_job(filename, batch_result)
    View->>Sess: Store escaped CSV string + sanitized predicted_<name>
    View-->>User: 200 OK (KPI strip + top-8 crop pills + 50-row preview)
    User->>View: GET /batch/download/
    View-->>User: text/csv attachment (get_valid_filename sanitized)
```

---

## 6. Machine Learning Pipeline & Benchmarks

### 6.1 Canonical Feature Specifications (`predictor/constants.py`)
| Feature Key | Label | Unit | Allowed Range | Form Step | Sample (Rice) |
|---|---|---|---:|---:|---:|
| `N` | Nitrogen (N) | `mg/kg` | `0.0 – 300.0` | `0.1` | `90.0` |
| `P` | Phosphorus (P) | `mg/kg` | `0.0 – 300.0` | `0.1` | `42.0` |
| `K` | Potassium (K) | `mg/kg` | `0.0 – 400.0` | `0.1` | `43.0` |
| `temperature` | Temperature | `°C` | `-10.0 – 60.0` | `0.1` | `20.88` |
| `humidity` | Relative Humidity | `%` | `0.0 – 100.0` | `0.1` | `82.0` |
| `ph` | Soil pH | `pH` | `0.0 – 14.0` | `0.01` | `6.50` |
| `rainfall` | Rainfall | `mm` | `0.0 – 1000.0` | `0.1` | `202.94` |

### 6.2 Dataset Audit & 22 Crop Categories (`data/dirtydataset.csv`)
- **Total rows:** `2,200` (1,760 train / 440 held-out test, stratified 80/20 split with `random_state=42`)
- **Classes:** `22` balanced crops (`100` rows each) mapped in `CROP_CATEGORIES`:
  - **Cereal (2):** `rice`, `maize`
  - **Pulse (7):** `chickpea`, `kidneybeans`, `pigeonpeas`, `mothbeans`, `mungbean`, `blackgram`, `lentil`
  - **Fruit (9):** `pomegranate`, `banana`, `mango`, `grapes`, `watermelon`, `muskmelon`, `apple`, `orange`, `papaya`
  - **Plantation (2):** `coconut`, `coffee`
  - **Fiber Crop (2):** `cotton`, `jute`
- **Quick Sample Presets (`SAMPLE_PROFILES`):**
  - **Rice:** `N=90, P=42, K=43, temp=20.88, hum=82.0, ph=6.50, rain=202.94`
  - **Chickpea:** `N=40, P=72, K=77, temp=17.02, hum=16.99, ph=7.49, rain=88.55`
  - **Grapes:** `N=24, P=130, K=195, temp=30.0, hum=81.54, ph=6.11, rain=67.13`
  - **Cotton:** `N=133, P=47, K=24, temp=24.40, hum=79.20, ph=7.23, rain=90.80`
  - **Coffee:** `N=91, P=21, K=26, temp=26.33, hum=57.36, ph=7.26, rain=191.65`
- **Missing numeric values (17 total, imputed strictly inside each pipeline via `SimpleImputer(strategy="median")`):**
  - `N`: `3` | `P`: `2` | `K`: `2` | `temperature`: `2` | `humidity`: `2` | `ph`: `2` | `rainfall`: `4`

### 6.2.1 Training CLI & Saved Bundle Format
- **Command:** `python manage.py train_model`
  - `--dataset <path>` (defaults to `settings.DEFAULT_DATASET_PATH` → `data/dirtydataset.csv`)
  - `--artifact-dir <path>` (defaults to `settings.ML_ARTIFACT_DIR` → `predictor/ml/artifacts`)
  - `--cv-folds <int>` (defaults to `5`)
- **Contents of `crop_model_bundle.joblib`:** dictionary with keys `model_name`, `pipeline`, `label_encoder`, `feature_names`, `classes`, `trained_at` (ISO-8601 UTC), and `dataset_rows`.

### 6.3 Candidate Pipelines & Selection Rule (`predictor/ml/pipeline.py`)
1. **Random Forest:** `SimpleImputer(median)` → `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)`
2. **Decision Tree:** `SimpleImputer(median)` → `DecisionTreeClassifier(random_state=42)`
3. **SVM (RBF):** `SimpleImputer(median)` → `StandardScaler()` → `CalibratedClassifierCV(SVC(kernel="rbf", C=10.0), cv=3, ensemble=False)`
4. **SVM (Linear):** `SimpleImputer(median)` → `StandardScaler()` → `CalibratedClassifierCV(SVC(kernel="linear"), cv=3, ensemble=False)`

> **Note:** `CalibratedClassifierCV(..., ensemble=False)` replaced the deprecated `SVC(probability=True)` parameter in scikit-learn 1.10 so training emits zero deprecation warnings while outputting calibrated probabilities for Top-3 rankings.  
> **Selection criterion:** Highest `cv_mean_accuracy` across 5-fold `StratifiedKFold`, breaking ties by `test_accuracy`.

### 6.4 Verified Benchmark Results (`predictor/ml/artifacts/metrics.json`)
| Model | 5-Fold CV Accuracy | Held-Out Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Selected |
|---|---:|---:|---:|---:|---:|:---:|
| **Random Forest** | **99.43% ± 0.40%** | **99.32%** | **99.34%** | **99.32%** | **99.32%** | **Yes** |
| Decision Tree | 98.52% ± 0.45% | 97.73% | 97.81% | 97.73% | 97.73% | — |
| SVM (RBF) | 98.12% ± 0.53% | 99.09% | 99.13% | 99.09% | 99.08% | — |
| SVM (Linear) | 97.95% ± 0.81% | 98.86% | 98.90% | 98.86% | 98.86% | — |

### 6.5 Feature Importances (Winning Random Forest)
| Feature | Normalized Importance |
|---|---:|
| `rainfall` | `22.20%` |
| `humidity` | `21.67%` |
| `K` | `17.80%` |
| `P` | `14.92%` |
| `N` | `10.43%` |
| `temperature` | `7.61%` |
| `ph` | `5.38%` |

*(If the winning model does not expose `feature_importances_`, `pipeline.py` falls back automatically to `permutation_importance` on the test set.)*

### 6.6 Complete Per-Class Held-Out F1 Scores (All 22 Crops)
| Crop | F1 (%) | Crop | F1 (%) | Crop | F1 (%) |
|---|---:|---|---:|---|---:|
| `apple` | `100.0` | `jute` | `100.0` | `orange` | `100.0` |
| `banana` | `100.0` | `kidneybeans` | `100.0` | `papaya` | `100.0` |
| `blackgram` | `97.44` | `lentil` | `97.44` | `pigeonpeas` | `97.56` |
| `chickpea` | `100.0` | `maize` | `95.0` | `pomegranate` | `100.0` |
| `coconut` | `100.0` | `mango` | `100.0` | `rice` | `100.0` |
| `coffee` | `100.0` | `mothbeans` | `97.56` | `watermelon` | `100.0` |
| `cotton` | `100.0` | `mungbean` | `100.0` | | |
| `grapes` | `100.0` | `muskmelon` | `100.0` | | |

### 6.7 Agronomic Fit Audit Logic (`analyze_feature_fit`)
For the top recommended crop, each submitted value is compared against that crop's historical distribution from `crop_profiles.json`:
- **`optimal`:** `p25 <= value <= p75` *(within ideal interquartile range)*
- **`acceptable`:** `min <= value <= max` *(outside IQR, within observed tolerance)*
- **`low`:** `value < min`
- **`high`:** `value > max`

---

## 7. Database Schema & Persistence

### 7.1 Which Database Engine Is Used (Dual-Engine Setup)
AgroSense ML uses **Django ORM** so the exact same Python models work across two engines with zero code changes (`config/settings.py`):

| Environment | Database Engine | Configuration | Driver / Storage |
|---|---|---|---|
| **Local Development** (`manage.py runserver`) | **SQLite 3** | Default when `DATABASE_URL` is unset (`SQLITE_PATH` overrides location) | Built-in `sqlite3` → `db.sqlite3` (gitignored) |
| **Docker Compose** (`docker compose up`) | **PostgreSQL 16** (`postgres:16-alpine`) | `DATABASE_URL=postgresql://agrosense:<pw>@db:5432/agrosense` | `dj-database-url` (`conn_max_age=600`) + `psycopg[binary]` v3, persisted in Docker volume `postgres_data` |
| **Cloud Production** (Render / Railway / Fly.io) | **PostgreSQL** | Managed `DATABASE_URL` env var | Same `dj-database-url` + `psycopg[binary]` v3 setup |
| **Automated Tests** (`pytest`) | **SQLite (in-memory)** | Managed automatically by `pytest-django` | Destroyed cleanly after each test run |

> **What is NOT stored in the database?**  
> The training dataset (`data/dirtydataset.csv`) and ML artifacts (`crop_model_bundle.joblib`, `metrics.json`, `crop_profiles.json`) live on the **filesystem** and are cached in memory via `@lru_cache`—not stored in SQL rows.

### 7.2 Entity-Relationship Diagram

```mermaid
erDiagram
    PredictionRecord {
        bigint id PK
        float nitrogen
        float phosphorus
        float potassium
        float temperature
        float humidity
        float ph
        float rainfall
        varchar64 predicted_crop "indexed"
        float confidence
        json top_predictions
        varchar64 model_name
        varchar16 source "ui | api (indexed)"
        datetime created_at "auto_now_add (indexed)"
    }

    BatchPredictionJob {
        bigint id PK
        varchar255 filename
        uint total_rows
        uint succeeded_rows
        uint failed_rows
        json summary_counts
        datetime created_at "auto_now_add"
    }
```

### 7.3 All Tables Used (App + Django Built-In)
1. **`predictor_predictionrecord` (`PredictionRecord`):** Stores every single prediction made via Web UI (`/`) or REST API (`/api/v1/predict/`), including all 7 input features, top predicted crop, confidence %, Top-3 `top_predictions` JSON list, `model_name`, `source` (`ui` or `api`), and `created_at`.
   - **Indexes:** `predicted_crop`, `source`, and `created_at` (speeds up `/history/` filtering and newest-first ordering).
2. **`predictor_batchpredictionjob` (`BatchPredictionJob`):** Stores 1 **summary** row per batch prediction run (`filename`, `total_rows`, `succeeded_rows`, `failed_rows`, `summary_counts` JSON dict of crop counts, and `created_at`).
   - **Design rationale:** Uploading a 2,200-row CSV creates **1** `BatchPredictionJob` row instead of flooding `/history/` with 2,200 `PredictionRecord` rows. Accordingly, migration `0002_alter_predictionrecord_source.py` removed the unused `batch` choice from `PredictionRecord.Source`.
3. **`django_session` (Built-In Django Table):** Stores per-browser session data server-side—specifically `last_batch_csv` and `last_batch_filename` between `POST /batch/` and `GET /batch/download/`, plus temporary flash messages.
4. **`auth_*` / `django_admin_log` / `django_content_type` (Built-In Django Tables):** Powers Django Admin (`/admin/`).
5. **`django_migrations` (Built-In Django Table):** Tracks applied schema migrations:
   - `predictor/migrations/0001_initial.py` — creates `PredictionRecord` and `BatchPredictionJob`.
   - `predictor/migrations/0002_alter_predictionrecord_source.py` — removes unused `batch` option from `PredictionRecord.source`.

### 7.4 How Every Feature Uses the Database (CRUD Map)

| Route / Endpoint | Table(s) Touched | Operation | Code Location |
|---|---|---|---|
| `POST /` (Web UI predict) | `predictor_predictionrecord` | **INSERT** (`source="ui"`) | `services/records.py::log_prediction()` |
| `POST /api/v1/predict/` (API predict) | `predictor_predictionrecord` | **INSERT** (`source="api"`) | `services/records.py::log_prediction()` |
| `GET /` (Recent 5 snapshot) | `predictor_predictionrecord` | **SELECT** `ORDER BY created_at DESC LIMIT 5` | `views.py::index()` |
| `GET /dashboard/` (KPI counters) | `predictor_predictionrecord`, `predictor_batchpredictionjob` | **SELECT COUNT(*)** | `views.py::dashboard()` |
| `POST /batch/` (CSV upload) | `predictor_batchpredictionjob`, `django_session` | **INSERT** job summary; **UPDATE/DELETE** session CSV keys | `views.py::batch_predict_view()` |
| `GET /batch/download/` | `django_session` | **SELECT** `last_batch_csv` & `last_batch_filename` | `views.py::download_batch_results()` |
| `POST /api/v1/predict/batch/` | `predictor_batchpredictionjob` | **INSERT** (`filename="api_batch.json"`) | `api/views.py::BatchPredictAPIView` |
| `GET /history/` & `?export=csv` | `predictor_predictionrecord` | **SELECT** filtered by `crop` (`iexact`) & `source`, paginated (`15/page`) or streamed as CSV | `services/records.py::filter_prediction_history()` |
| `POST /history/<id>/delete/` | `predictor_predictionrecord` | **DELETE** single row by primary key | `views.py::delete_prediction_record()` |
| `GET /api/v1/history/` | `predictor_predictionrecord` | **SELECT** filtered & paginated JSON (`20/page`) | `api/views.py::PredictionHistoryListAPIView` |
| `/admin/` | Both app tables + `auth_*` | Full Django Admin CRUD | `predictor/admin.py` |

### 7.5 How to Inspect Your Database
- **Quick Python check (works for both SQLite and PostgreSQL):**
  ```bash
  python manage.py shell -c "from predictor.models import PredictionRecord, BatchPredictionJob; print('Predictions:', PredictionRecord.objects.count(), 'Batch Jobs:', BatchPredictionJob.objects.count())"
  ```
- **Django Admin UI:** Run `python manage.py createsuperuser`, start the server, and visit `http://127.0.0.1:8000/admin/`.
- **PostgreSQL inside Docker:**
  ```bash
  docker compose exec db psql -U agrosense -d agrosense -c "\dt"
  ```

---

## 8. Web UI Architecture & Routes

| Path | View | Template | Key UI Features |
|---|---|---|---|
| `/` | `views.index` | `index.html` | 7 validated numeric inputs, 5 one-click presets (`Rice`, `Chickpea`, `Grapes`, `Cotton`, `Coffee`), Top-3 progress bars, Agronomic Fit Audit table, recent 5 predictions |
| `/dashboard/` | `views.dashboard` | `dashboard.html` | 4 KPI cards, Chart.js benchmark chart, feature importance chart, per-crop F1 chart (all with dynamic `computeAxisMin()` Y-axis), candidate metrics table, dirty-dataset imputation audit |
| `/batch/` | `views.batch_predict_view` | `batch.html` | Top upload + recent jobs row, full-width results KPI strip, collapsible Top-8 / All-22 crop summary pills, 50-row formatted preview (`tabular-nums`) |
| `/batch/sample/` | `views.download_batch_sample` | *(CSV response)* | Downloads a 5-row valid sample CSV with an intentionally blank `N` cell to demonstrate pipeline median imputation |
| `/batch/download/` | `views.download_batch_results` | *(CSV response)* | Downloads the most recent predicted CSV with sanitized filename |
| `/history/` | `views.history_view` | `history.html` | Crop & Source (`Web UI` / `REST API`) filters, pagination (15/page), filtered CSV export, custom Tailwind delete confirmation modal (`Esc` + backdrop close) |
| `/history/<id>/delete/` | `views.delete_prediction_record` | *(POST → redirect)* | `@require_POST` delete action with flash confirmation message |
| `/admin/` | Django Admin | *(built-in)* | Admin console registered for `PredictionRecord` and `BatchPredictionJob` |

### Custom Template Filter (`predictor/templatetags/crop_extras.py`)
`fmt_num` renders clean human-readable numbers across UI tables while keeping raw full precision in downloaded CSV files:
- `None` or `NaN` → `"imputed"`
- Non-numeric invalid cell strings (e.g., `"abc"`) → passed through unchanged
- Integer-valued floats (`decimals=0` or `1`) → `"90"` (no trailing `.0`)
- Continuous metrics → fixed decimals (e.g., `temperature` / `humidity` / `rainfall`: `1` decimal, `ph`: `2` decimals)

---

## 9. Security & Input Validation Controls

| Threat / Risk | Mitigation Implemented | Location |
|---|---|---|
| Production running with weak/default secret | Raises `ImproperlyConfigured` when `DJANGO_DEBUG=False` and `DJANGO_SECRET_KEY` is missing or equals a known placeholder | `config/settings.py` |
| Cross-Site Request Forgery (CSRF) | `CsrfViewMiddleware`, `{% csrf_token %}` on all UI POST forms, env-configurable `CSRF_TRUSTED_ORIGINS` | `config/settings.py`, templates |
| HTTPS reverse-proxy redirect / CSRF mismatch | `SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")` toggled via `DJANGO_USE_PROXY_SSL_HEADER` | `config/settings.py` |
| `NaN` / `Infinity` bypassing float range checks | `FiniteFloatField` (UI), `_validate_finite` (DRF), `math.isfinite` (batch CSV) | `forms.py`, `api/serializers.py`, `services/inference.py` |
| Spreadsheet CSV Formula Injection (`CWE-1236`) | `_safe_csv_cell` prefixes non-numeric strings starting with `=`, `+`, `-`, `@`, `\t`, `\r` with `'` | `services/records.py` |
| Unsafe `Content-Disposition` filename | `os.path.basename` + Django `get_valid_filename()` on downloaded CSV filenames | `views.py` |
| Oversized CSV / JSON DoS | `5 MB` / `10,000` rows max on CSV upload; `500` samples max on JSON batch API | `forms.py`, `api/serializers.py` |
| Stale download link after failed upload | Pops `last_batch_csv` and `last_batch_filename` from session at start of every `POST /batch/` | `views.py` |
| Delete misclick | Custom confirmation modal in UI + `@require_POST` on server delete endpoint | `history.html`, `views.py` |

---

## 10. Configuration & Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `DJANGO_SECRET_KEY` | Dev-only fallback | Django cryptographic signing key (mandatory strong value when `DJANGO_DEBUG=False`) |
| `DJANGO_DEBUG` | `True` | Enables debug mode (`1`, `true`, `yes`, `on` parsed case-insensitively) |
| `DJANGO_ALLOWED_HOSTS` | `localhost,127.0.0.1,testserver` | Comma-separated allowed `Host` headers |
| `DJANGO_CSRF_TRUSTED_ORIGINS` | `""` | Comma-separated HTTPS/HTTP origins trusted for CSRF (e.g., `https://yourapp.onrender.com`) |
| `DJANGO_USE_PROXY_SSL_HEADER` | `not DEBUG` | Enables `SECURE_PROXY_SSL_HEADER` behind TLS-terminating proxies |
| `DATABASE_URL` | unset (uses SQLite) | Database DSN parsed by `dj-database-url` (e.g., `postgresql://user:pass@host:5432/db`) |
| `SQLITE_PATH` | `BASE_DIR / "db.sqlite3"` | Overrides SQLite file path when `DATABASE_URL` is unset |
| `DATA_DIR` | `BASE_DIR / "data"` | Directory containing `dirtydataset.csv` |
| `ML_ARTIFACT_DIR` | `predictor/ml/artifacts` | Directory for `.joblib`, `metrics.json`, and `crop_profiles.json` |
| `POSTGRES_PASSWORD` | `agrosense_local_pw` | Password used by `docker-compose.yml` for the PostgreSQL 16 service |

---

## 11. Docker Deployment & CI/CD Pipeline

### 11.1 `Dockerfile` Lifecycle
- **Base image:** `python:3.12-slim` with `PYTHONDONTWRITEBYTECODE=1` and `PYTHONUNBUFFERED=1`.
- **Build time:** Installs `requirements.txt` → copies source → runs `DJANGO_DEBUG=True python manage.py collectstatic --noinput` → runs `DJANGO_DEBUG=True python manage.py train_model` (bakes static assets and ML artifacts into the image).
- **Runtime (`CMD`):** Runs `python manage.py migrate --noinput` against the *live* persistent database, then starts `gunicorn config.wsgi:application --bind 0.0.0.0:8000 --workers 2`.

### 11.2 `docker-compose.yml` Services
- **`db` (`postgres:16-alpine`):** Persistent named volume `postgres_data:/var/lib/postgresql/data` with `pg_isready` healthcheck (`interval: 5s`, `retries: 10`).
- **`web` (local build):** Waits for `db` `service_healthy`, runs with `DJANGO_DEBUG=False`, connects to Postgres via `DATABASE_URL`, exposes port `8000`.

### 11.3 GitHub Actions CI (`.github/workflows/ci.yml`)
Triggered on pushes and pull requests to `main` / `master` (`ubuntu-latest`, Python `3.12` with pip cache):
1. `pip install -r requirements.txt`
2. `ruff check .` *(rules: `E`, `F`, `I`, `W`, `UP`, `B`, line length `100`)*
3. `python manage.py check`
4. `python manage.py makemigrations --check --dry-run`
5. `pytest`

---

## 12. Testing & Code Quality

### Automated Test Suite (`16` Tests Total)
| Test File | Tests | Coverage Focus |
|---|---:|---|
| `predictor/tests/test_ml_pipeline.py` | `3` | Full training on `dirtydataset.csv`, missing-cell imputation, alias normalization, custom DataFrame indices, CSV formula-injection escaping, wide header truncation (`+N more`), missing-artifact error handling |
| `predictor/tests/test_views_and_forms.py` | `10` | `GET`/`POST /`, out-of-range pH & `NaN` rejection, `/dashboard/`, sample CSV download, batch upload/download, full 2,200-row `dirtydataset.csv` upload, `cp1252` decoding & stale download cleanup, semicolon/tab/mixed-row/empty CSV uploads, `/history/` filtering (`ui`/`api` only, no `batch`), multi-filter CSV export & round-trip to `/batch/`, and delete |
| `predictor/tests/test_api.py` | `3` | `/api/v1/health/`, `/api/v1/metrics/`, `/api/v1/predict/` audit logging & bounds/`NaN` `400`, `/api/v1/predict/batch/` logging `BatchPredictionJob`, `/api/v1/history/`, `/api/schema/` verifying no `cookieAuth`/`basicAuth`, and `/api/docs/` |

*All test classes isolate ML artifacts inside temporary directories (`tempfile.TemporaryDirectory` / `tmp_path` + `override_settings(ML_ARTIFACT_DIR=...)`) so CI and local tests never mutate production artifacts.*

### Dependencies & Tooling (`requirements.txt` & `pyproject.toml`)
| Package | Constraint | Role |
|---|---|---|
| `Django` | `>=5.2,<6.1` | Core web framework, ORM, CSRF, Admin, templates, sessions |
| `djangorestframework` | `>=3.15.2` | Versioned JSON REST API & pagination |
| `drf-spectacular` | `>=0.28.0` | OpenAPI 3.0 schema generation & Swagger UI |
| `scikit-learn` | `>=1.6.0` | `Pipeline`, `SimpleImputer`, `StandardScaler`, classifiers, `CalibratedClassifierCV`, CV |
| `pandas` / `numpy` | `>=2.2.3` / `>=2.1.0` | Tabular loading, batch parsing, quantile profiling |
| `joblib` | `>=1.4.2` | Model bundle serialization |
| `python-dotenv` | `>=1.0.1` | Loads `.env` variables in local dev |
| `whitenoise` | `>=6.8.2` | Compressed manifest static asset serving |
| `gunicorn` | `>=23.0.0` | Production WSGI HTTP server |
| `dj-database-url` | `>=2.3.0` | Parses `DATABASE_URL` into Django `DATABASES` |
| `psycopg[binary]` | `>=3.2.0` | PostgreSQL v3 database adapter |
| `pytest` / `pytest-django` | `>=8.3.0` / `>=4.9.0` | Automated unit & integration test runner |
| `ruff` | `>=0.9.0` | Linter (`line-length = 100`, `select = ["E","F","I","W","UP","B"]`, excludes `.venv` & `predictor/migrations`) |

### Verification Commands
```bash
ruff check .
python manage.py check
python manage.py makemigrations --check --dry-run
pytest -v
```

---

## 13. Known Limitations & Roadmap

- **External Frontend CDNs:** Tailwind CSS (`cdn.tailwindcss.com`) and Chart.js currently load from public CDNs. Compiling Tailwind CSS and bundling Chart.js locally is recommended for offline or strict-CSP environments.
- **Session Storage for Batch CSV Export:** `last_batch_csv` is currently stored inside `django_session` (database-backed), which works for moderate CSVs; for very high traffic, storing outputs in object storage (S3/R2) or a dedicated expiring table is cleaner.
- **Worker Training Memory:** `RandomForestClassifier` uses `n_jobs=-1`; on constrained 512 MB cloud tiers, setting `n_jobs=1` reduces peak memory.
- **Planned Enhancements:**
  1. Interactive **22-Crop Explorer** powered by the already-generated `crop_profiles.json`.
  2. **Actionable soil adjustment deltas** (e.g., exact `mg/kg` / `pH` difference from optimal IQR).
  3. **Confusion matrix visualization** exported to `metrics.json` and rendered on `/dashboard/`.
  4. **Live weather auto-fill** via Open-Meteo (city/coordinates → `temperature` & `humidity`).
  5. **DRF `AnonRateThrottle`** rate limiting for public cloud deployments.
