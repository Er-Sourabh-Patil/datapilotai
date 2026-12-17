"""DataPilot AI v2 — Phase 1: data foundation.

Registries and audit tables that turn the app from a flat workflow into a
project workspace:

  projects          one row per project (the workspace root)
  source_registry   file and API sources configured per project (no secrets)
  dataset_registry  dataset groups (Phase 2+ fills these with related files)
  dataset_files     files registered into datasets
  ingestion_runs    run-level ingestion history (mode, status, size, duration)
  agent_activity    audit trail: agent, action, input ref, output, status

All SQL uses parameter binding; identifiers are module constants. Every
logger is best-effort: an audit failure must never break the actual work.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from databricks.sdk.service.sql import StatementParameterListItem

CATALOG = "workspace"
SCHEMA = "datapilotai"
PROJECTS_TABLE = CATALOG + "." + SCHEMA + ".projects"
SOURCES_TABLE = CATALOG + "." + SCHEMA + ".source_registry"
DATASETS_TABLE = CATALOG + "." + SCHEMA + ".dataset_registry"
DATASET_FILES_TABLE = CATALOG + "." + SCHEMA + ".dataset_files"
INGESTION_RUNS_TABLE = CATALOG + "." + SCHEMA + ".ingestion_runs"
AGENT_ACTIVITY_TABLE = CATALOG + "." + SCHEMA + ".agent_activity"

PROJECT_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")
SOURCE_TYPES = ("file", "api")
INGESTION_MODES = ("batch", "incremental", "api")
RUN_STATUSES = ("running", "success", "failed")
MAX_JSON_CHARS = 100000


def _warehouse_id(w: Any) -> str:
    for wh in w.warehouses.list():
        if wh.warehouse_type == "PRO" or wh.name == "Serverless Starter Warehouse":
            return wh.id
    return w.warehouses.list()[0].id


def _param(name: str, value: Any, sql_type: str = "STRING") -> StatementParameterListItem:
    return StatementParameterListItem(name=name, value=value, type=sql_type)


def _run_sql(
    w: Any,
    statement: str,
    parameters: list[StatementParameterListItem] | None = None,
    timeout_s: int = 120,
) -> Any:
    warehouse_id = _warehouse_id(w)
    resp = w.statement_execution.execute_statement(
        statement=statement,
        warehouse_id=warehouse_id,
        parameters=parameters,
        wait_timeout="50s",
    )
    deadline = time.time() + timeout_s
    state = resp.status.state.value
    while state in ("PENDING", "RUNNING") and time.time() < deadline:
        time.sleep(3)
        resp = w.statement_execution.get_statement(resp.statement_id)
        state = resp.status.state.value
    if state != "SUCCEEDED":
        raise RuntimeError(
            "SQL statement ended in " + state + ": " + str(getattr(resp.status, "error", None))
        )
    return resp


def _rows(resp: Any) -> list[dict[str, Any]]:
    columns = [c.name for c in resp.manifest.schema.columns]
    return [dict(zip(columns, values)) for values in (resp.result.data_array or [])]


def _safe_project(project: Any) -> str:
    name = str(project or "").strip().lower()
    if not PROJECT_NAME_PATTERN.fullmatch(name):
        raise ValueError(
            "Project names may contain only lowercase letters, digits and "
            "underscores (max 64 chars). Got: " + repr(project)
        )
    return name


def _me(w: Any) -> str:
    try:
        return w.current_user.me().user_name
    except Exception:  # noqa: BLE001 - audit field is best-effort
        return "unknown"


def _json(value: Any) -> str:
    text = json.dumps(value if value is not None else {}, default=str, sort_keys=True)
    return text[:MAX_JSON_CHARS]


# --- projects ------------------------------------------------------------

def create_project(w: Any, name: str, description: str = "") -> dict[str, Any]:
    """Register a project; returns the new row. Fails if the name is invalid."""
    safe = _safe_project(name)
    project_id = "prj-" + uuid.uuid4().hex[:12]
    _run_sql(
        w,
        "INSERT INTO " + PROJECTS_TABLE + " VALUES (:id, current_timestamp(), "
        ":name, :description, :created_by)",
        [
            _param("id", project_id),
            _param("name", safe),
            _param("description", str(description or "").strip()[:500]),
            _param("created_by", _me(w)),
        ],
    )
    return {"project_id": project_id, "name": safe, "description": description}


def list_projects(w: Any) -> list[dict[str, Any]]:
    """Registered projects, newest first."""
    resp = _run_sql(
        w,
        "SELECT project_id, created_at, name, description, created_by FROM "
        + PROJECTS_TABLE + " ORDER BY created_at DESC LIMIT 500",
    )
    return _rows(resp)


def project_exists(w: Any, name: str) -> bool:
    safe = _safe_project(name)
    resp = _run_sql(
        w,
        "SELECT count(*) AS n FROM " + PROJECTS_TABLE + " WHERE name = :name",
        [_param("name", safe)],
    )
    return int(float(_rows(resp)[0]["n"] or 0)) > 0


def get_project_summary(w: Any, name: str) -> dict[str, Any]:
    """Per-project asset counts across the whole platform (v1 + v2 tables)."""
    safe = _safe_project(name)
    meta = _rows(_run_sql(
        w,
        "SELECT "
        "(SELECT count(*) FROM " + CATALOG + "." + SCHEMA + ".ingestion_metadata WHERE project_name = :p) AS files_landed, "
        "(SELECT count(*) FROM " + CATALOG + "." + SCHEMA + ".dashboards_metadata WHERE project_name = :p) AS dashboards, "
        "(SELECT count(*) FROM " + CATALOG + "." + SCHEMA + ".gold_publications WHERE project_name = :p) AS publications, "
        "(SELECT count(*) FROM " + CATALOG + "." + SCHEMA + ".ingestion_runs WHERE project_name = :p) AS ingestion_runs",
        [_param("p", safe)],
    ))[0]
    silver_pfx = "silver_" + safe + "_%"
    gold_pfx = "gold_" + safe + "_%"
    tables = _rows(_run_sql(
        w,
        "SELECT table_name FROM " + CATALOG + ".information_schema.tables "
        "WHERE table_schema = :schema AND (table_name LIKE :sp OR table_name LIKE :gp) "
        "AND table_name != 'gold_publications'",
        [_param("schema", SCHEMA), _param("sp", silver_pfx), _param("gp", gold_pfx)],
    ))
    silver = sum(1 for r in tables if r["table_name"].startswith("silver_"))
    gold = sum(1 for r in tables if r["table_name"].startswith("gold_"))
    counts = {k: int(float(v or 0)) for k, v in meta.items()}
    counts["silver_tables"] = silver
    counts["gold_tables"] = gold
    return counts


def legacy_project_names(w: Any) -> list[str]:
    _DEAD_DOC = '''mangled placeholder line below is inert text
    ""<arg_value>Projects that have v1 data but are not yet registered in the projects table."""
    '''
    rows = _rows(_run_sql(
        w,
        "SELECT DISTINCT project_name AS p FROM " + CATALOG + "." + SCHEMA
        + ".ingestion_metadata ORDER BY p LIMIT 200",
    ))
    known = {p["name"] for p in list_projects(w)}
    out = []
    for r in rows:
        name = r["p"]
        if name in known:
            continue
        try:
            out.append(_safe_project(name))
        except ValueError:
            continue  # legacy names that cannot be registered safely
    return out


# --- sources and datasets ------------------------------------------------

def register_source(
    w: Any, project: str, source_type: str, name: str, config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Register a file or API source. config must NOT contain any secret."""
    safe = _safe_project(project)
    if source_type not in SOURCE_TYPES:
        raise ValueError("source_type must be one of: " + ", ".join(SOURCE_TYPES))
    source_id = "src-" + uuid.uuid4().hex[:12]
    cfg = dict(config or {})
    for banned in ("api_key", "key", "password", "token", "secret"):
        cfg.pop(banned, None)
    _run_sql(
        w,
        "INSERT INTO " + SOURCES_TABLE + " VALUES (:id, current_timestamp(), "
        ":project, :source_type, :name, :config_json, :created_by)",
        [
            _param("id", source_id),
            _param("project", safe),
            _param("source_type", source_type),
            _param("name", str(name or "").strip()[:200]),
            _param("config_json", _json(cfg)),
            _param("created_by", _me(w)),
        ],
    )
    return {"source_id": source_id, "project": safe, "name": name}


def list_sources(w: Any, project: str) -> list[dict[str, Any]]:
    safe = _safe_project(project)
    resp = _run_sql(
        w,
        "SELECT source_id, created_at, project_name, source_type, name, config_json "
        "FROM " + SOURCES_TABLE + " WHERE project_name = :p ORDER BY created_at DESC LIMIT 200",
        [_param("p", safe)],
    )
    rows = _rows(resp)
    for r in rows:
        try:
            r["config"] = json.loads(r.get("config_json") or "{}")
        except json.JSONDecodeError:
            r["config"] = {}
    return rows


def register_dataset(
    w: Any, project: str, dataset_name: str, description: str = "",
) -> dict[str, Any]:
    """Register a dataset group (a set of related files; Phase 2 builds on this)."""
    safe = _safe_project(project)
    ds = str(dataset_name or "").strip().lower()
    if not PROJECT_NAME_PATTERN.fullmatch(ds):
        raise ValueError("Dataset names use the same rules as project names.")
    dataset_id = "ds-" + uuid.uuid4().hex[:12]
    _run_sql(
        w,
        "INSERT INTO " + DATASETS_TABLE + " VALUES (:id, current_timestamp(), "
        ":project, :name, 'active', :description, :created_by)",
        [
            _param("id", dataset_id),
            _param("project", safe),
            _param("name", ds),
            _param("description", str(description or "").strip()[:500]),
            _param("created_by", _me(w)),
        ],
    )
    return {"dataset_id": dataset_id, "project": safe, "dataset": ds}


def list_datasets(w: Any, project: str) -> list[dict[str, Any]]:
    safe = _safe_project(project)
    resp = _run_sql(
        w,
        "SELECT dataset_id, created_at, project_name, dataset_name, status, description "
        "FROM " + DATASETS_TABLE + " WHERE project_name = :p AND status = 'active' "
        "ORDER BY created_at DESC LIMIT 200",
        [_param("p", safe)],
    )
    return _rows(resp)


def register_file(
    w: Any, project: str, dataset: str, file_name: str, volume_path: str,
    file_format: str, size_bytes: int, status: str = "landed", notes: str = "",
) -> dict[str, Any]:
    """Register one landed file into a dataset group."""
    safe = _safe_project(project)
    ds = _safe_project(dataset)
    file_id = "file-" + uuid.uuid4().hex[:12]
    _run_sql(
        w,
        "INSERT INTO " + DATASET_FILES_TABLE + " VALUES (:id, current_timestamp(), "
        ":project, :dataset, :file_name, :volume_path, :file_format, :size_bytes, "
        ":status, :notes)",
        [
            _param("id", file_id),
            _param("project", safe),
            _param("dataset", ds),
            _param("file_name", str(file_name)[:200]),
            _param("volume_path", str(volume_path)[:500]),
            _param("file_format", str(file_format or "csv")[:16]),
            _param("size_bytes", int(size_bytes or 0)),
            _param("status", str(status or "landed")[:24]),
            _param("notes", str(notes or "")[:500]),
        ],
    )
    return {"file_id": file_id, "project": safe, "dataset": ds, "file_name": file_name}


def list_dataset_files(w: Any, project: str, dataset: str) -> list[dict[str, Any]]:
    safe = _safe_project(project)
    ds = _safe_project(dataset)
    resp = _run_sql(
        w,
        "SELECT file_id, created_at, file_name, volume_path, file_format, size_bytes, status "
        "FROM " + DATASET_FILES_TABLE
        + " WHERE project_name = :p AND dataset_name = :d ORDER BY created_at DESC LIMIT 500",
        [_param("p", safe), _param("d", ds)],
    )
    return _rows(resp)


# --- audit loggers (best-effort, never raise into the caller's flow) ------

def log_ingestion_run(
    w: Any, project: str, source_type: str, source_name: str, mode: str,
    status: str, records: int | None = None, size_bytes: int | None = None,
    duration_s: float | None = None, notes: dict[str, Any] | None = None,
) -> str | None:
    """Record one ingestion run. Returns the run id, or None if auditing failed."""
    try:
        safe = _safe_project(project)
        if mode not in INGESTION_MODES:
            mode = "batch"
        if status not in RUN_STATUSES:
            status = "failed"
        run_id = "run-" + uuid.uuid4().hex[:12]
        _run_sql(
            w,
            "INSERT INTO " + INGESTION_RUNS_TABLE + " VALUES (:id, current_timestamp(), "
            ":project, :source_type, :source_name, :mode, :status, :records, "
            ":size_bytes, :duration_s, :notes_json)",
            [
                _param("id", run_id),
                _param("project", safe),
                _param("source_type", str(source_type or "file")[:16]),
                _param("source_name", str(source_name or "")[:200]),
                _param("mode", mode),
                _param("status", status),
                _param("records", int(records or 0)),
                _param("size_bytes", int(size_bytes or 0)),
                _param("duration_s", float(duration_s or 0.0)),
                _param("notes_json", _json(notes)),
            ],
        )
        return run_id
    except Exception:  # noqa: BLE001 - audit must not break ingestion
        return None


def log_agent_activity(
    w: Any, agent: str, action: str, input_ref: str = "",
    output: dict[str, Any] | None = None, status: str = "success",
    evidence: dict[str, Any] | None = None,
) -> str | None:
    """Record one agent invocation. Returns the activity id, or None on failure."""
    try:
        activity_id = "act-" + uuid.uuid4().hex[:12]
        _run_sql(
            w,
            "INSERT INTO " + AGENT_ACTIVITY_TABLE + " VALUES (:id, current_timestamp(), "
            ":agent, :action, :input_ref, :output_json, :status, :evidence_json)",
            [
                _param("id", activity_id),
                _param("agent", str(agent or "")[:64]),
                _param("action", str(action or "")[:64]),
                _param("input_ref", str(input_ref or "")[:500]),
                _param("output_json", _json(output)),
                _param("status", str(status or "success")[:24]),
                _param("evidence_json", _json(evidence)),
            ],
        )
        return activity_id
    except Exception:  # noqa: BLE001 - audit must not break the agent
        return None


def fetch_agent_activity(w: Any, limit: int = 50) -> list[dict[str, Any]]:
    """Recent agent activity, newest first (for the AI Agent Center in Phase 7)."""
    resp = _run_sql(
        w,
        "SELECT activity_id, ts, agent, action, input_ref, output_json, status "
        "FROM " + AGENT_ACTIVITY_TABLE + " ORDER BY ts DESC LIMIT " + str(max(1, min(limit, 200))),
    )
    return _rows(resp)


def fetch_ingestion_runs(w: Any, project: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """Ingestion run history, newest first (for the Pipeline Center in Phase 11)."""
    params: list[StatementParameterListItem] = []
    where = ""
    if project:
        where = " WHERE project_name = :p"
        params.append(_param("p", _safe_project(project)))
    resp = _run_sql(
        w,
        "SELECT run_id, started_at, project_name, source_type, source_name, mode, "
        "status, records, size_bytes, duration_s FROM " + INGESTION_RUNS_TABLE + where
        + " ORDER BY started_at DESC LIMIT " + str(max(1, min(limit, 200))),
        params or None,
    )
    return _rows(resp)


# --- v2 Phase 2: dataset-group helpers ------------------------------------

def update_file_status(
    w: Any, project: str, dataset: str, file_name: str, status: str, notes: str = "",
) -> bool:
    # Update the most recent dataset_files row for this file. True if updated.
    try:
        safe = _safe_project(project)
        ds = _safe_project(dataset)
        rows = _rows(_run_sql(
            w,
            "SELECT file_id FROM " + DATASET_FILES_TABLE
            + " WHERE project_name = :p AND dataset_name = :d AND file_name = :f"
            + " ORDER BY created_at DESC LIMIT 1",
            [_param("p", safe), _param("d", ds), _param("f", str(file_name)[:200])],
        ))
        if not rows:
            return False
        _run_sql(
            w,
            "UPDATE " + DATASET_FILES_TABLE + " SET status = :status, notes = :notes"
            " WHERE file_id = :id",
            [
                _param("status", str(status)[:24]),
                _param("notes", str(notes or "")[:500]),
                _param("id", rows[0]["file_id"]),
            ],
        )
        return True
    except Exception:  # noqa: BLE001 - status update is advisory
        return False


def table_row_count(w: Any, table: str) -> int | None:
    # Row count for an existing table (best-effort; None if unreadable).
    try:
        resp = _run_sql(w, "SELECT count(*) AS n FROM " + str(table))
        return int(float(_rows(resp)[0]["n"]))
    except Exception:  # noqa: BLE001 - unreadable/missing table
        return None


def dataset_summary(w: Any, project: str, dataset: str) -> dict[str, Any]:
    # Dataset-group overview: file count, total bytes, per-status counts.
    files = list_dataset_files(w, project, dataset)
    statuses: dict[str, int] = {}
    total_bytes = 0
    for f in files:
        key = str(f.get("status") or "landed")
        statuses[key] = statuses.get(key, 0) + 1
        try:
            total_bytes += int(float(f.get("size_bytes") or 0))
        except (TypeError, ValueError):
            pass
    return {"files": len(files), "total_bytes": total_bytes, "statuses": statuses}

