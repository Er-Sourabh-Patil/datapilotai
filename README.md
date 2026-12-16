# DataPilot AI

Agentic big-data engineering and analytics platform on Databricks Free Edition.
Streamlit + PySpark + Delta Lake + Unity Catalog, built medallion-style
(Bronze → Silver → Gold), with AI agents that **suggest** and a human who
**approves**.

## What it does

Upload CSV / TSV / TXT / Excel / JSON / JSONL files, or fetch data from
public APIs (finance, medical, open data), then move it through a governed
pipeline:

* **Ingest** — validate and land raw files in a UC Volume (Bronze). Originals
  are never overwritten. API sources come with a curated catalog (OpenAQ,
  Frankfurter ECB FX, ExchangeRate-API, Alpha Vantage, CoinGecko, openFDA,
  ClinicalTrials.gov, RxNav, WHO GHO, JSONPlaceholder) plus an SSRF guard,
  a webpage (HTML) guard, and optional API-key authentication sent as a
  header or query parameter. Keys are never stored or logged.
* **Transform** — PySpark Bronze → Silver Delta tables (format-specific
  parsing, nested JSON flattening, API envelope unwrapping, column
  normalization, lineage columns) via a serverless job.
* **Profile** — column stats snapshots (nulls, distinct, min/max/mean,
  top values) stored for cleaning suggestions.
* **Clean & Approve** — typed JSON cleaning plans (drop nulls/duplicates,
  casts, renames, trims, fills, custom PySpark), diff preview, and explicit
  approval before anything is written.
* **Gold publish** — approved plans write Gold Delta tables; every
  publication is audited.
* **Dashboards** — build charts (bar, line, area, pie, scatter, table) over
  approved Gold tables only: aggregations, filters, Plotly rendering;
  dashboards save as JSON configs you can reopen.
* **Insights** — two agents: the Dashboard Agent turns natural-language
  requests into validated chart specs (rejected if not executable against
  the real schema), and the Business Insights Agent generates evidence-
  based insights where every number is checked against facts computed from
  the actual Gold data.
* **AI Agents** — schema and transformation agents suggest cleaning ops
  from profiling snapshots; you add them to the plan, they never run on
  their own.

## Rules the platform enforces

* PySpark does all data processing; AI only suggests.
* No Gold write without explicit user approval.
* Originals in Bronze are immutable.
* Dashboards and insights read approved Gold tables only.
* All SQL uses validated identifiers and bound parameters — never
  string-built from user input.
* AI-generated numbers are verified against real computed facts before
  display; unverified insights are rejected.
* API keys are held in memory for the request only, never persisted.

## Architecture

One Databricks App (Streamlit) with one module per page:

| File | Role |
| --- | --- |
| app.py | UI, navigation, pages |
| ingest.py | Validation, Bronze landing, API fetch + guards, source catalog |
| silver.py | Silver transform orchestration (serverless job) |
| profile.py | Silver profiling |
| cleaning.py | Plan model, validation, preview, publish, audit |
| dashboards.py | Gold table access, chart SQL builder, stats, dashboard configs |
| agents.py | LLM calls: schema, transformation, dashboard, insights agents |
| notebooks/silver_transform.ipynb | PySpark Bronze → Silver job |
| notebooks/clean_transform.ipynb | PySpark cleaner job (preview/execute + diff) |

Unity Catalog objects in workspace.datapilotai:

| Object | Purpose |
| --- | --- |
| bronze_raw volume | Raw originals (Bronze) |
| ingestion_metadata | Landing audit (file, path, size, format, status) |
| silver_* tables | Cleaned/normalized data (Silver) |
| transform_metadata | Transform audit |
| profiling_metadata | Profile snapshots |
| cleaning_plans / cleaning_runs | Plan drafts and run records (incl. diffs) |
| gold_* tables | Approved, published data (Gold) |
| gold_publications | Publication audit |
| dashboards_metadata | Saved dashboard configs |

## Running

The app is Git-backed: push to main, then deploy from the Databricks Apps
UI (or CLI). The SQL warehouse used for metadata and chart queries is the
Serverless Starter Warehouse. Model serving uses the workspace
FOUNDATION_MODEL_API endpoints (default: databricks-gpt-oss-120b).

Free Edition notes: serverless-only compute, limited apps and job
concurrency, apps pause after ~24h of inactivity (just redeploy or open the
app to wake it).

## Development phases

1. Streamlit shell + navigation
2. File upload → Bronze volume + audit
3. PySpark Bronze → Silver
4. Silver profiling
5. Typed cleaning plans + preview
6. Approval + Gold publish + audit
7. Schema + transformation agents
8. Multi-format files + API ingestion (with key support)
9. Manual dashboards (Plotly over Gold)
10. AI dashboards + Business Insights Agent
11. Hardening: error guards, docs, full-pipeline test pass
