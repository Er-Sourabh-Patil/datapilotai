"""DataPilot AI — Bronze-layer ingestion (Phase 2).

Streamlit-free, testable logic: validate a CSV, land the original bytes in
the Bronze Unity Catalog Volume (never modified, never overwritten), and log
an audit row in the ingestion_metadata Delta table. All Databricks access
goes through a databricks-sdk WorkspaceClient passed in by the caller.
"""

from __future__ import annotations

import csv
import io
import re
import time
from typing import Any

from databricks.sdk.service.sql import StatementParameterListItem

CATALOG = "workspace"
SCHEMA = "datapilotai"
VOLUME = "bronze_raw"
VOLUME_ROOT = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
METADATA_TABLE = f"{CATALOG}.{SCHEMA}.ingestion_metadata"

MAX_FILE_BYTES = 100 * 1024 * 1024  # 100 MB MVP cap
PREVIEW_ROWS = 5

_SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(name: str) -> str:
    """Sanitize a project or file name into one safe path component.

    Blocks path traversal and characters that are unsafe in Volume paths;
    the result can never contain quotes or slashes, which also keeps the
    SQL audit statements below injection-safe.
    """
    cleaned = _SAFE_COMPONENT.sub("_", name.strip()).strip("._")
    if not cleaned:
        raise ValueError(
            "Name must contain at least one letter, digit, '.', '_' or '-'."
        )
    return cleaned[:120]


def validate_csv(data: bytes, file_name: str) -> dict[str, Any]:
    """Validate raw CSV bytes. Returns a report dict; never raises."""
    report: dict[str, Any] = {
        "file_name": file_name,
        "size_bytes": len(data),
        "ok": False,
        "error": None,
        "delimiter": None,
        "headers": [],
        "n_columns": 0,
        "n_rows": 0,
        "ragged_rows": [],
        "preview": [],
    }
    if not data:
        report["error"] = "File is empty."
        return report
    if len(data) > MAX_FILE_BYTES:
        report["error"] = (
            f"File is {len(data) / 1e6:.1f} MB; the Phase 2 cap is 100 MB."
        )
        return report
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        report["error"] = "File is not valid UTF-8 text."
        return report

    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    report["delimiter"] = delimiter

    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    rows = [r for r in rows if r and any(cell.strip() for cell in r)]
    if len(rows) < 2:
        report["error"] = "CSV needs a header row plus at least one data row."
        return report

    n_cols = len(rows[0])
    ragged = [i + 1 for i, r in enumerate(rows) if len(r) != n_cols]
    report.update(
        {
            "headers": rows[0],
            "n_columns": n_cols,
            "n_rows": len(rows) - 1,
            "ragged_rows": ragged[:20],
            "preview": rows[: PREVIEW_ROWS + 1],
            "ok": True,
        }
    )
    return report


def get_warehouse_id(w: Any) -> str:
    """Return the first available SQL warehouse id."""
    for warehouse in w.warehouses.list():
        return warehouse.id
    raise RuntimeError("No SQL warehouse is available for metadata logging.")


def _param(
    name: str, value: Any, sql_type: str = "STRING"
) -> StatementParameterListItem:
    """Bind one statement parameter — never build SQL from user input."""
    return StatementParameterListItem(name=name, value=value, type=sql_type)


def _run_sql(
    w: Any,
    warehouse_id: str,
    statement: str,
    parameters: list[StatementParameterListItem] | None = None,
    timeout_s: int = 120,
) -> Any:
    """Execute SQL and wait for it, polling past the 50s API wait cap."""
    resp = w.statement_execution.execute_statement(
        statement=statement,
        warehouse_id=warehouse_id,
        parameters=parameters,
        wait_timeout="50s",
    )
    deadline = time.time() + timeout_s
    while resp.status.state.value in ("PENDING", "RUNNING") and time.time() < deadline:
        time.sleep(3)
        resp = w.statement_execution.get_statement(resp.statement_id)
    if resp.status.state.value != "SUCCEEDED":
        raise RuntimeError(
            f"SQL statement ended in {resp.status.state.value}: "
            f"{getattr(resp.status, 'error', None)}"
        )
    return resp


def _rows(resp: Any) -> list[dict[str, Any]]:
    """Flatten a statement result into a list of dicts keyed by column name."""
    columns = [c.name for c in resp.manifest.schema.columns]
    return [
        dict(zip(columns, values)) for values in (resp.result.data_array or [])
    ]


def ingest_csv(
    w: Any,
    project: str,
    file_name: str,
    data: bytes,
    uploaded_by: str | None = None,
) -> dict[str, Any]:
    """Validate + land one CSV in Bronze and write its audit row.

    The original bytes are written under a UTC-timestamped path so an
    existing file is never overwritten. Raises on failure.
    """
    report = validate_csv(data, file_name)
    if not report["ok"]:
        raise ValueError(report["error"])

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    rel = f"{safe_name(project)}/{stamp}_{safe_name(file_name)}"
    volume_path = f"{VOLUME_ROOT}/{rel}"
    w.files.upload(file_path=volume_path, contents=io.BytesIO(data), overwrite=True)

    if uploaded_by is None:
        try:
            uploaded_by = w.current_user.me().user_name
        except Exception:
            uploaded_by = "unknown"

    statement = (
        "INSERT INTO " + METADATA_TABLE + " VALUES (current_timestamp(), "
        ":project, :file_name, :volume_path, :size_bytes, :uploaded_by, "
        "'success', 'phase 2 bronze landing')"
    )
    parameters = [
        _param("project", safe_name(project)),
        _param("file_name", safe_name(file_name)),
        _param("volume_path", volume_path),
        _param("size_bytes", len(data), "INT"),
        _param("uploaded_by", uploaded_by),
    ]
    _run_sql(w, get_warehouse_id(w), statement, parameters)

    return {**report, "volume_path": volume_path, "uploaded_by": uploaded_by}


def fetch_history(w: Any, project: str, limit: int = 20) -> list[dict[str, Any]]:
    """Return the most recent ingestion audit rows for a project."""
    statement = (
        "SELECT ingested_at, file_name, volume_path, size_bytes, "
        "uploaded_by, status FROM " + METADATA_TABLE + " "
        "WHERE project_name = :project "
        "ORDER BY ingested_at DESC LIMIT " + str(int(limit))
    )
    parameters = [_param("project", safe_name(project))]
    return _rows(_run_sql(w, get_warehouse_id(w), statement, parameters))
