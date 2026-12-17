<<<<<<< HEAD
# deepbi-enterprise
=======
# DeepBI Enterprise — Functional Starter Implementation

This is an **initial working implementation**, not the complete 22-section enterprise specification. The implemented features use actual uploaded data, not hardcoded business results.

## Included
- React/TypeScript dashboard with file upload, dataset library, profiling, cleaning, KPIs, model training, PDF download.
- FastAPI with OpenAPI documentation at `/docs`.
- CSV, TSV, XLS, XLSX, JSON, JSONL, Parquet ingestion (first Excel sheet only).
- SQLite metadata and local file persistence.
- Missing values, exact duplicates, capitalization/whitespace inconsistencies, IQR outliers.
- Non-destructive median/mode imputation, normalization, exact deduplication.
- Real KPI calculation for explicitly named numeric financial columns.
- Real RandomForest classification/regression, preprocessing pipeline, holdout metrics, saved model, prediction endpoint.
- ReportLab PDF generation with verified KPI values, data-quality issues, statistics, and Matplotlib chart.
- Backend smoke test for ingestion → analysis → cleaning → PDF.

## Not yet implemented
- Authentication, organizations, multi-tenant isolation, PostgreSQL, Redis/Celery, external data connectors.
- OCR, scanned PDF ingestion, DOCX, ZIP ingestion, arbitrary Excel sheet selection, large-file streaming.
- Advanced AutoML, Optuna, XGBoost/LightGBM/CatBoost, clustering, forecasting, deep learning, MLflow.
- LangGraph multi-agent workflow, LLM chatbot, RAG, approvals, autonomous insight generation.
- Full interactive Recharts dashboards, report templates with all optional sections, PDF archival access controls.
- Production security hardening, migrations, observability, comprehensive tests.

**Security:** This starter has no login or tenant authorization. Run only on a trusted local machine with non-sensitive data. Do not expose it publicly or upload confidential business records.

## Run locally
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
In another terminal:
```bash
cd frontend
npm install
npm run dev
```
Visit http://localhost:5173. API docs: http://localhost:8000/docs.

**Docker note:** The supplied Compose configuration is a development scaffold. Before using Docker, create `deepbi.sqlite3` as a file (`touch deepbi.sqlite3` on Unix) and note that the Nginx frontend requires a correct `VITE_API_URL` baked at build time for non-local browser hosts. Local Python + Vite setup is recommended.

## Test
```bash
cd backend
PYTHONPATH=. pytest -q
```

## Data rules
KPI names must match recognized financial columns (revenue/sales/amount, expenses/expense/cost, profit). Gross/net profit semantics are not inferred. Outliers are flagged, not silently removed. Auto task detection is heuristic. Model artifacts are local and must only be loaded from trusted storage.
>>>>>>> a1da752 (Updated backend and frontend)
