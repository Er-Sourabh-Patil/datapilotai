"""DataPilot AI — Silver profiling service (Phase 4).

Computes per-column statistics for a Silver table via the SQL warehouse:
row count, non-null counts, distinct counts, min/max (and mean for numeric
columns), and top values for text columns. Snapshots are saved into the
profiling_metadata table so Phase 5 cleaning suggestions can build on them.

Every user value is parameter-bound; table and column identifiers are
strictly validated before being concatenated into SQL.
"""

from __future__ import annotations

import json
import re
from typing import Any

from databricks.sdk.service.sql import StatementParameterListItem

from ingest import (
    CATALOG,
    SCHEMA,
    _param,
    _rows,
    _run_sql,
    get_warehouse_id,
)
from silver import SILVER_TABLE_PATTERN

PROFILING_METADATA_TABLE = CATALOG + "." + SCHEMA + ".profiling_metadata"

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
NUMERIC_TYPES = {
    "int",
    "bigint",
    "smallint",
    "tinyint",
    "float",
    "double",
    "real",
}
NUMERIC_PREFIXES = ("decimal", "numeric")
TEXT_TYPES = {"string", "varchar", "char"}


def _validate_table(table: str) -> str:
    """Only workspace.datapilotai.silver_* tables may be profiled."""
    if not SILVER_TABLE_PATTERN.fullmatch(table):
        raise ValueError("Not a valid Silver table name: " + str(table))
    return table


def _quote_ident(name: str) -> str:
    """Backtick-quote a strictly validated column identifier."""
    if not _IDENTIFIER.fullmatch(name):
        raise ValueError("Unsafe column name: " + str(name))
    return "`" + name + "`"


def _is_numeric(dtype: str) -> bool:
    d = dtype.strip().lower()
    return d in NUMERIC_TYPES or d.startswith(NUMERIC_PREFIXES)


def _is_text(dtype: str) -> bool:
    return dtype.strip().lower() in TEXT_TYPES


def describe_table(w: Any, table: str) -> list[dict[str, str]]:
    """Return [{name, type}] for a Silver table's columns."""
    table = _validate_table(table)
    rows = _rows(_run_sql(w, get_warehouse_id(w), "DESCRIBE TABLE " + table))
    columns = []
    for r in rows:
        name = str(r.get("col_name") or "").strip()
        dtype = str(r.get("data_type") or "").strip()
        if not name or name.startswith("#") or name == "":
            continue  # skip partition info / blank separator rows
        if name in ("", "col_name"):
            continue
        columns.append({"name": name, "type": dtype})
    # DESCRIBE includes a header echo in some modes; keep first occurrence set
    if columns and columns[0]["name"] == "col_name":
        columns = columns[1:]
    return columns


def profile_table(w: Any, table: str) -> dict[str, Any]:
    """Compute a full profile for one Silver table."""
    table = _validate_table(table)
    cols = describe_table(w, table)
    if not cols:
        raise ValueError("Table has no columns: " + table)

    # One aggregate statement: index-based aliases keep the SQL injectable-safe.
    parts = ["count(*) AS n_rows"]
    numeric_idx: list[int] = []
    text_idx: list[int] = []
    for i, col in enumerate(cols):
        q = _quote_ident(col["name"])
        base = "c" + str(i)
        parts.append("count(" + q + ") AS " + base + "_cnt")
        parts.append("approx_count_distinct(" + q + ") AS " + base + "_dist")
        parts.append("min(" + q + ") AS " + base + "_min")
        parts.append("max(" + q + ") AS " + base + "_max")
        if _is_numeric(col["type"]):
            numeric_idx.append(i)
            parts.append("avg(" + q + ") AS " + base + "_avg")
        if _is_text(col["type"]):
            text_idx.append(i)
    statement = "SELECT " + ", ".join(parts) + " FROM " + table
    agg = _rows(_run_sql(w, get_warehouse_id(w), statement))
    agg = agg[0] if agg else {}

    n_rows = int(agg.get("n_rows") or 0)
    columns: list[dict[str, Any]] = []
    for i, col in enumerate(cols):
        base = "c" + str(i)
        non_null = int(agg.get(base + "_cnt") or 0)
        entry: dict[str, Any] = {
            "name": col["name"],
            "type": col["type"],
            "non_null": non_null,
            "nulls": n_rows - non_null,
            "null_pct": round(100.0 * (n_rows - non_null) / n_rows, 2) if n_rows else 0.0,
            "distinct": int(agg.get(base + "_dist") or 0),
            "min": agg.get(base + "_min"),
            "max": agg.get(base + "_max"),
        }
        if i in numeric_idx:
            entry["mean"] = agg.get(base + "_avg")
        if i in text_idx:
            entry["top_values"] = _top_values(w, table, col["name"])
        columns.append(entry)

    return {
        "table": table,
        "n_rows": n_rows,
        "n_columns": len(cols),
        "columns": columns,
    }


def _top_values(w: Any, table: str, column: str, limit: int = 5) -> list[dict[str, Any]]:
    """Most frequent non-null values of a text column."""
    q = _quote_ident(column)
    statement = (
        "SELECT " + q + " AS value, count(*) AS n FROM " + table
        + " WHERE " + q + " IS NOT NULL GROUP BY " + q
        + " ORDER BY n DESC, value ASC LIMIT " + str(int(limit))
    )
    return _rows(_run_sql(w, get_warehouse_id(w), statement))


def save_profile(w: Any, table: str, profile: dict[str, Any]) -> None:
    """Persist a profile snapshot for Phase 5 cleaning suggestions."""
    table = _validate_table(table)
    try:
        profiled_by = w.current_user.me().user_name
    except Exception:  # noqa: BLE001 - audit field is best-effort
        profiled_by = "unknown"
    statement = (
        "INSERT INTO " + PROFILING_METADATA_TABLE
        + " VALUES (current_timestamp(), :silver_table, :n_rows, :n_columns,"
        " :profile_json, :profiled_by)"
    )
    parameters: list[StatementParameterListItem] = [
        _param("silver_table", table),
        _param("n_rows", int(profile["n_rows"]), "INT"),
        _param("n_columns", int(profile["n_columns"]), "INT"),
        _param("profile_json", json.dumps(profile)),
        _param("profiled_by", profiled_by),
    ]
    _run_sql(w, get_warehouse_id(w), statement, parameters)


def fetch_latest_profile(w: Any, table: str) -> dict[str, Any] | None:
    """Most recent saved profile (parsed JSON) for a Silver table, or None."""
    table = _validate_table(table)
    statement = (
        "SELECT profile_json FROM " + PROFILING_METADATA_TABLE
        + " WHERE silver_table = :silver_table"
        + " ORDER BY profiled_at DESC LIMIT " + str(int(1))
    )
    parameters: list[StatementParameterListItem] = [
        _param("silver_table", table)
    ]
    rows = _rows(_run_sql(w, get_warehouse_id(w), statement, parameters))
    if not rows:
        return None
    return json.loads(rows[0]["profile_json"])


def fetch_profiles(w: Any, table: str, limit: int = 10) -> list[dict[str, Any]]:
    """Recent saved profile snapshots for a Silver table (without the JSON)."""
    table = _validate_table(table)
    statement = (
        "SELECT profiled_at, silver_table, n_rows, n_columns, profiled_by FROM "
        + PROFILING_METADATA_TABLE
        + " WHERE silver_table = :silver_table"
        + " ORDER BY profiled_at DESC LIMIT " + str(int(limit))
    )
    parameters: list[StatementParameterListItem] = [
        _param("silver_table", table)
    ]
    rows = _rows(_run_sql(w, get_warehouse_id(w), statement, parameters))
    for r in rows:  # statement results arrive as strings
        r["n_rows"] = int(r["n_rows"])
        r["n_columns"] = int(r["n_columns"])
    return rows
