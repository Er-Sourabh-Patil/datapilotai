"""DataPilot AI — Silver-layer service (Phase 3).

The app cannot run Spark in-process: it triggers the PySpark
silver-transform job on serverless compute, waits for it, and reads the
transform audit table for results. Table names are derived only from
regex-validated components, and every value in SQL is parameter-bound.
"""

from __future__ import annotations

import re
import time
from typing import Any

from databricks.sdk.service.sql import StatementParameterListItem

from ingest import (
    CATALOG,
    SCHEMA,
    _param,
    _rows,
    _run_sql,
    get_warehouse_id,
    safe_name,
)

TRANSFORM_METADATA_TABLE = CATALOG + "." + SCHEMA + ".transform_metadata"
SILVER_JOB_ID = 1081465578189338
SILVER_TABLE_PATTERN = re.compile(r"workspace\.datapilotai\.silver_[a-z0-9][a-z0-9_]*")
POLL_SECONDS = 5
POLL_TIMEOUT_S = 600


def _table_safe(name: str) -> str:
    """Normalize to a table-identifier-safe component (snake_case)."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not cleaned:
        raise ValueError("Name must contain at least one letter or digit.")
    return cleaned[:100]


def derive_silver_table(project: str, file_name: str) -> str:
    """Stable Silver table name for a project + uploaded file.

    Re-transforming the same uploaded file rebuilds the same table;
    different files land in different tables. Known extensions are stripped
    so orders.xlsx and orders.csv map to the same stem.
    """
    stem = _table_safe(
        re.sub(
            r"\.(csv|tsv|txt|xlsx|xls|json|jsonl|ndjson)$",
            "",
            file_name.strip(),
            flags=re.IGNORECASE,
        )
    )
    table = (
        CATALOG
        + "."
        + SCHEMA
        + ".silver_"
        + _table_safe(safe_name(project))
        + "_"
        + stem
    )
    if not SILVER_TABLE_PATTERN.fullmatch(table):
        raise ValueError("Derived Silver table name is not valid: " + table)
    return table


def run_silver_transform(
    w: Any,
    project: str,
    volume_path: str,
    file_name: str,
    file_format: str = "csv",
) -> dict[str, Any]:
    """Trigger the PySpark Bronze→Silver job and wait for it to finish."""
    silver_table = derive_silver_table(project, file_name)
    params = {
        "project": safe_name(project),
        "silver_table": silver_table,
        "volume_path": volume_path,
        "file_format": (file_format or "csv").strip().lower(),
    }
    run = w.jobs.run_now(job_id=SILVER_JOB_ID, notebook_params=params)
    run_id = run.run_id
    deadline = time.time() + POLL_TIMEOUT_S
    while time.time() < deadline:
        state = w.jobs.get_run(run_id).state
        life = state.life_cycle_state.value
        if life not in ("PENDING", "RUNNING", "QUEUED", "BLOCKED"):
            result = (
                state.result_state.value if state.result_state else "UNKNOWN"
            )
            return {
                "run_id": run_id,
                "state": result,
                "silver_table": silver_table,
                "message": state.state_message or "",
            }
        time.sleep(POLL_SECONDS)
    return {
        "run_id": run_id,
        "state": "TIMEOUT",
        "silver_table": silver_table,
        "message": "Job is still running — check the Silver tables list shortly.",
    }


def list_silver_tables(w: Any, project: str) -> list[dict[str, Any]]:
    """Recent Silver transform results for a project (from the audit table)."""
    statement = (
        "SELECT silver_table, bronze_path, n_rows, n_columns, status, "
        "transformed_at FROM "
        + TRANSFORM_METADATA_TABLE
        + " WHERE project_name = :project ORDER BY transformed_at DESC"
    )
    parameters: list[StatementParameterListItem] = [
        _param("project", safe_name(project))
    ]
    return _rows(_run_sql(w, get_warehouse_id(w), statement, parameters))
