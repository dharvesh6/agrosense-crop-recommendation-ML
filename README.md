# AgroSense ML — Precision Crop Recommendation Platform

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-6.0-092E20?logo=django&logoColor=white)](https://www.djangoproject.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![OpenAPI](https://img.shields.io/badge/OpenAPI-3.0-6BA539?logo=openapiinitiative&logoColor=white)](http://127.0.0.1:8000/api/docs/)

An end-to-end **Crop Recommendation Web Platform & REST API** built with **Django, Django REST Framework, scikit-learn, Tailwind CSS, Chart.js, PostgreSQL/SQLite, and Docker**.  
Refactored from an exploratory Google Colab notebook into a leakage-free, production-structured machine learning application featuring Top-3 probabilistic predictions, agronomic range explainability, batch CSV inference, filtered audit log CSV export, Swagger/OpenAPI 3.0 docs, Docker Compose deployment, and GitHub Actions CI.

> **Full Technical Manual:** See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for complete sequence diagrams, ER diagrams, all 22 crop metrics, security controls, CSV column schemas, dependencies, and env vars.

---

## Architecture Overview

```mermaid
flowchart LR
    A[data/dirtydataset.csv<br/>2,200 rows · 22 crops · 17 nulls] --> B[manage.py train_model<br/>Leakage-Free sklearn Pipeline]
    B --> C[predictor/ml/artifacts/<br/>bundle.joblib + metrics.json + crop_profiles.json]
    C --> D[inference.py<br/>LRU-Cached Singleton Loader]
    D --> E[Django Web UI<br/>Predict · Insights · Batch CSV · History]
    D --> F[DRF REST API /api/v1/<br/>OAS 3.0 Swagger at /api/docs/]
    E --> G[(SQLite local / PostgreSQL 16 Docker<br/>PredictionRecord · BatchPredictionJob · django_session)]
    F --> G
```

### Key Engineering Improvements Over the Original Colab Prototype
- **Eliminated Train/Test Data Leakage:** Moved missing-value imputation (`SimpleImputer(strategy="median")`) and feature scaling (`StandardScaler`) inside `sklearn.pipeline.Pipeline`, fitted strictly *after* a stratified 80/20 train/test split.
- **Fixed Serialization Gap:** Bundled the fitted `Pipeline`, `LabelEncoder`, feature names, classes, and metadata in `crop_model_bundle.joblib` via `joblib` (eliminating raw integer outputs).
- **Rigorous Model Benchmarking:** Replaced single-split evaluation with **5-Fold Stratified Cross-Validation** comparing Random Forest, Decision Tree, SVM (RBF), and SVM (Linear) using `CalibratedClassifierCV` (zero deprecation warnings).
- **Cached Inference Service:** Models and JSON artifacts load once per worker via `@lru_cache` instead of reading from disk on every HTTP request.
- **Dual Delivery (UI + Stateless REST API):** Web UI (HTML/CSRF + Tailwind + Chart.js) and JSON API (`/api/v1/` with OpenAPI 3.0 Swagger UI) share the exact same `predict_single` / `predict_batch` Python services.

---

### Complete End-to-End Workflow (From Raw CSV to Live Prediction)

```mermaid
flowchart TD
    S1["1. Setup & Data<br/>Install requirements · place data/dirtydataset.csv"] --> S2["2. Offline ML Training<br/>python manage.py train_model"]
    S2 --> S3["3. Save Artifacts<br/>crop_model_bundle.joblib + metrics.json + crop_profiles.json"]
    S3 --> S4["4. Migrate DB & Start Server<br/>SQLite (local) or PostgreSQL 16 (Docker)"]
    S4 --> S5A["5a. Single Predict (UI / or API /api/v1/predict/)<br/>Validate 7 finite floats → Top-3 crops + Fit Audit"]
    S4 --> S5B["5b. Batch Predict (UI /batch/ or API /predict/batch/)<br/>Normalize headers → Impute nulls → Preview & Download CSV"]
    S4 --> S5C["5c. Insights Dashboard (/dashboard/)<br/>Read metrics.json → Chart.js benchmarks & F1"]
    S5A --> S6["6. Audit Log & Export (/history/)<br/>Filter Crop/Source → Export CSV (round-trips to /batch/) → Delete modal"]
    S5B --> S6B["Batch Summary Saved<br/>1 BatchPredictionJob row (no history flood)"]
    S6 --> S7["7. Automated QA & Deploy<br/>Ruff + Django checks + 16 pytest tests → Docker Compose"]
    S6B --> S7
```

1. **Prepare Data & Environment:** Install dependencies from `requirements.txt` and keep `data/dirtydataset.csv` (`2,200` rows, `22` crops, `17` missing numeric cells).
2. **Train & Benchmark Offline (`python manage.py train_model`):** Splits 80/20 *stratified first* (zero data leakage), runs 5-fold Stratified CV across **Random Forest**, **Decision Tree**, **SVM (RBF)**, and **SVM (Linear)**, picks the best model (`Random Forest`, `99.32%` test accuracy), and exports 3 artifacts to `predictor/ml/artifacts/`.
3. **Database Migration & Startup:** `manage.py migrate` creates `PredictionRecord`, `BatchPredictionJob`, and `django_session` in **SQLite** (local) or **PostgreSQL 16** (Docker). `runserver` or `gunicorn` starts listening on port `8000`; the ML model loads **once** per worker via `@lru_cache`.
4. **User / Client Sends a Request:**
   - **Single Predict (`/` or `POST /api/v1/predict/`):** Validates all 7 values (`min/max` + finite check) → predicts Top-3 crops with probabilities → compares inputs against ideal `p25–p75` ranges → saves 1 `PredictionRecord` (`source="ui"` or `"api"`) → returns HTML or JSON (`201 Created`).
   - **Batch Predict (`/batch/` or `POST /api/v1/predict/batch/`):** Decodes UTF-8/`cp1252`/`latin-1` and `,`/`;`/`\t` delimiters → maps header aliases (`nitrogen` → `N`, etc.) → imputes missing cells and flags bad rows → runs vectorized `predict_proba` → saves 1 summary `BatchPredictionJob` → provides formula-safe CSV download.
5. **Analyze & Audit:**
   - **`/dashboard/`** reads `metrics.json` and DB row counts to draw interactive `Chart.js` charts (benchmarks, feature importances, missing-value audit, per-crop F1).
   - **`/history/`** filters saved single predictions by Crop and Source, exports **filtered CSV** (which can be uploaded straight back into `/batch/`), and deletes rows via a custom Tailwind confirmation modal.
6. **Verify & Deploy:** GitHub Actions runs `ruff check .`, `manage.py check`, `makemigrations --check --dry-run`, and `16` `pytest` tests on every push. `docker compose up --build` packages static files + trained artifacts and runs PostgreSQL 16 + Gunicorn.

---

## Project Structure

```text
Crop prediction/
├── .github/workflows/ci.yml      # Ruff + Django check + migrations check + pytest
├── config/                       # settings.py, urls.py, wsgi.py, asgi.py
├── data/dirtydataset.csv         # 2,200-row dataset (22 crops, 17 missing cells)
├── docs/ARCHITECTURE.md          # Complete technical architecture & protocol manual
├── predictor/
│   ├── api/                      # DRF serializers, views, and /api/v1/ urls
│   ├── management/commands/      # `manage.py train_model` CLI
│   ├── migrations/               # 0001_initial.py, 0002_alter_predictionrecord_source.py
│   ├── ml/                       # Leakage-free pipeline.py + artifacts/
│   ├── services/                 # inference.py (cached ML) & records.py (ORM + safe CSV)
│   ├── templates/predictor/      # base, index, dashboard, batch, history (Tailwind + Chart.js)
│   ├── templatetags/             # crop_extras.py (`fmt_num` filter)
│   ├── tests/                    # 16 tests (ML pipeline, Web UI/CSV, REST API)
│   ├── constants.py              # Single source of truth for bounds, units & presets
│   ├── forms.py                  # FiniteFloatField, CropPredictionForm, BatchCSVUploadForm
│   ├── models.py                 # PredictionRecord & BatchPredictionJob
│   └── views.py                  # Web UI controllers + multi-encoding CSV reader
├── .env.example
├── Dockerfile                    # Build: collectstatic + train_model; Runtime: migrate + gunicorn
├── docker-compose.yml            # PostgreSQL 16 (persistent volume) + web service
├── pyproject.toml                # Ruff & pytest configuration
└── requirements.txt              # Python deps (incl. psycopg[binary])
```

---

## Protocols & Tech Stack

- **Web / API Transport:** HTTP/1.1 (HTTPS behind reverse proxy via `SECURE_PROXY_SSL_HEADER`)
- **Application Server:** Django `runserver` (local dev) / **Gunicorn** WSGI (`config.wsgi:application`, 2 workers in Docker/prod)
- **Static Files:** **WhiteNoise** (`CompressedManifestStaticFilesStorage`)
- **API Standard:** Stateless JSON **REST API** (`DEFAULT_AUTHENTICATION_CLASSES = []`, `AllowAny`) documented with **OpenAPI Specification 3.0 (OAS 3.0)** via `drf-spectacular` (`/api/schema/` + Swagger UI `/api/docs/`)
- **Web Forms Security:** Django `CsrfViewMiddleware`, `CSRF_TRUSTED_ORIGINS`, `FiniteFloatField` (`NaN`/`Inf` rejection), and custom Tailwind confirmation modal on record deletion
- **CSV Protocol:** Supports `utf-8-sig` / `cp1252` / `latin-1` encodings, `,` / `;` / `\t` delimiters, header synonym aliases (`nitrogen`/`temp`/`rain`, etc.), row-level median imputation, `5 MB` / `10,000`-row cap, `get_valid_filename()` downloads, and formula-injection escaping (`CWE-1236`)

---

## Database Architecture

AgroSense ML uses **Django ORM**, switching engines automatically via environment variables (`config/settings.py`):

| Environment | Database | How It's Configured |
|---|---|---|
| **Local Development** | **SQLite 3** (`db.sqlite3`) | Default when `DATABASE_URL` is unset (override with `SQLITE_PATH`) |
| **Docker / Production** | **PostgreSQL 16** (`postgres:16-alpine`) | `DATABASE_URL` parsed via `dj-database-url` (`conn_max_age=600`) + `psycopg[binary]` v3, persistent volume `postgres_data` |
| **Tests (`pytest`)** | **SQLite (in-memory)** | Created and destroyed automatically by `pytest-django` |

### Tables & Usage
- **`predictor_predictionrecord` (`PredictionRecord`):** Every single Web UI (`source="ui"`) and REST API (`source="api"`) prediction (7 sensor floats, `predicted_crop`, `confidence`, Top-3 `top_predictions` JSON, `model_name`, `created_at`), indexed on `predicted_crop`, `source`, and `created_at`.
- **`predictor_batchpredictionjob` (`BatchPredictionJob`):** **1 summary row** per batch CSV upload or JSON batch API call (`filename`, totals, crop count JSON) so 2,200-row uploads never flood `/history/`.
- **`django_session`:** Stores server-side session data—specifically `last_batch_csv` and `last_batch_filename` between `POST /batch/` and `GET /batch/download/` (cleared before every new upload).
- **`auth_*` / `django_migrations`:** Built-in Django tables for `/admin/` and schema migrations (`0001_initial`, `0002_alter_predictionrecord_source`).
- *(Training CSV and `.joblib` / `.json` ML artifacts stay on disk and load into memory via `@lru_cache`, not in SQL tables.)*

See **[docs/ARCHITECTURE.md — Section 7](docs/ARCHITECTURE.md#7-database-schema--persistence)** for the ER diagram, full CRUD route map, and DB inspection commands.

---

## Model Benchmark Results (`data/dirtydataset.csv`)

Audited dataset: **2,200 rows**, **22 balanced crop classes** (100 samples each), **7 features** (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`), **17 missing numeric cells** imputed strictly inside each pipeline.

| Model | 5-Fold CV Accuracy | Held-Out Test Accuracy | Macro Precision | Macro F1 | Selected |
|---|---:|---:|---:|---:|:---:|
| **Random Forest** | **99.43% ± 0.40%** | **99.32%** | **99.34%** | **99.32%** | **Yes** |
| SVM (RBF) | 98.12% ± 0.53% | 99.09% | 99.13% | 99.08% | — |
| SVM (Linear) | 97.95% ± 0.81% | 98.86% | 98.90% | 98.86% | — |
| Decision Tree | 98.52% ± 0.45% | 97.73% | 97.81% | 97.73% | — |

**Feature Importances (Random Forest):** `rainfall` (`22.2%`), `humidity` (`21.67%`), `K` (`17.8%`), `P` (`14.92%`), `N` (`10.43%`), `temperature` (`7.61%`), `ph` (`5.38%`).

---

## Features & Endpoints

### Web UI Routes
- **`/`** — Interactive crop recommender with 1-click presets (`Rice`, `Chickpea`, `Grapes`, `Cotton`, `Coffee`), Top-3 probability bars, and **Agronomic Fit Audit** (`p25–p75` comparison).
- **`/dashboard/`** — Live `Chart.js` benchmarks, feature importances, per-crop F1 chart (dynamic Y-axis), and dirty-dataset missing-value audit.
- **`/batch/`** — Upload CSV (`cp1252`/UTF-8, `,`/`;`/`\t`, alias headers, up to 10,000 rows / 5 MB), download sample template (`/batch/sample/`), preview 50 rows with collapsible crop pills, and export full predicted CSV (`/batch/download/`).
- **`/history/`** — Filter by `Crop` and `Source` (`Web UI` / `REST API`), export filtered CSV (`?export=csv`, round-trippable back into `/batch/`), paginate (`15/page`), and delete via a custom Tailwind confirmation modal.
- **`/admin/`** — Django Admin console for `PredictionRecord` and `BatchPredictionJob`.

### REST API Endpoints (`/api/v1/`)
- `GET /api/v1/health/` — Service and model readiness probe (`200` / `503`)
- `POST /api/v1/predict/` — Single prediction + Top-3 probabilities + feature analysis (`201 Created`)
- `POST /api/v1/predict/batch/` — Vectorized JSON batch prediction (up to `500` samples, `200 OK`)
- `GET /api/v1/metrics/` — Benchmark metrics & dataset audit JSON (`200` / `404`)
- `GET /api/v1/history/` — Paginated prediction audit log (`20/page`, `?crop=&source=`)
- `GET /api/schema/` — OpenAPI 3.0 schema (importable into **Postman** / **Insomnia**)
- `GET /api/docs/` — Interactive Swagger UI (no login / no `Authorize` lock needed)

---

## Quick Start (Local Setup)

```powershell
# 1. Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (optional for local SQLite dev)
Copy-Item .env.example .env

# 4. Run database migrations & train ML pipeline
python manage.py migrate
python manage.py train_model
# Optional flags: --dataset path\to.csv --artifact-dir path\to\dir --cv-folds 5

# 5. Start development server
python manage.py runserver
```

Visit `http://127.0.0.1:8000/` (UI), `/dashboard/` (Insights), `/api/docs/` (Swagger UI).

---

## Testing the API (PowerShell, `curl`, Postman & Offline CLI)

### Windows PowerShell (`Invoke-RestMethod` — Recommended)
```powershell
$body = @{
    N = 90; P = 42; K = 43
    temperature = 20.88; humidity = 82.0; ph = 6.5; rainfall = 202.94
} | ConvertTo-Json

$result = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/predict/" -ContentType "application/json" -Body $body
$result.top_predictions | Format-Table display_name, category, probability -AutoSize
```

### Windows PowerShell (`curl.exe`)
*(PowerShell aliases `curl` to `Invoke-WebRequest`; use `curl.exe` with `-d "@-"`.)*
```powershell
'{"N":90,"P":42,"K":43,"temperature":20.88,"humidity":82.0,"ph":6.5,"rainfall":202.94}' | curl.exe -s -X POST http://127.0.0.1:8000/api/v1/predict/ -H "Content-Type: application/json" -d "@-"
```

### Git Bash / Linux / macOS (`curl`)
```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/predict/ \
  -H "Content-Type: application/json" \
  -d '{"N":90,"P":42,"K":43,"temperature":20.88,"humidity":82.0,"ph":6.5,"rainfall":202.94}'
```

### Postman
Open the **Postman Desktop App** → **Import** → paste `http://127.0.0.1:8000/api/schema/` to auto-import all 5 endpoints (set **Auth Type** to `No Auth`).

### Offline Prediction (No Web Server Needed)
```powershell
.venv\Scripts\python.exe manage.py shell -c "from predictor.services.inference import predict_single; print(predict_single({'N':90,'P':42,'K':43,'temperature':20.88,'humidity':82.0,'ph':6.5,'rainfall':202.94}))"
```

---

## Running Tests & Linting

```bash
ruff check .
python manage.py check
python manage.py makemigrations --check --dry-run
pytest -v
```
Current suite: **16 passed** (`test_api.py`: 3, `test_views_and_forms.py`: 10, `test_ml_pipeline.py`: 3).

---

## Docker Deployment

```bash
docker compose up --build
```

During **build**, the image collects static assets with WhiteNoise and trains the ML artifacts (`collectstatic` + `train_model`). At **startup**, `docker compose` launches **PostgreSQL 16** with a persistent named volume (`postgres_data`), waits for healthcheck, runs `python manage.py migrate --noinput`, and serves the app via **Gunicorn** on port `8000`.
