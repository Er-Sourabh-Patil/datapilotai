"""DataPilot AI — Phase 9: manual dashboards over approved Gold tables.

Spec (build prompt §6, manual): select Gold dataset, select columns,
select chart type, configure aggregations and filters, render with
Plotly. Chart SQL runs on the SQL warehouse with parameter binding —
never string-built from user input. Dashboards are saved as JSON
configs in workspace.datapilotai.dashboards_metadata and always read
from Gold tables only (approved data).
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
DASHBOARDS_TABLE = CATALOG + "." + SCHEMA + ".dashboards_metadata"
GOLD_TABLE_PATTERN = re.compile(r"workspace\.datapilotai\.gold_[a-z0-9][a-z0-9_]*")
COLUMN_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

CHART_TYPES = ("bar", "line", "area", "pie", "scatter", "table")
AGGREGATIONS = {"sum": "SUM", "avg": "AVG", "min": "MIN", "max": "MAX",
                "count": "COUNT", "count distinct": "COUNT(DISTINCT"}
FILTER_OPS = ("=", "!=", ">", ">=", "<", "<=", "contains")
MAX_CHARTS = 8
MAX_FILTERS = 5
DEFAULT_ROW_LIMIT = 1000
# Audit tables whose names happen to match the gold_ pattern are not datasets.
NON_DATA_GOLD_TABLES = {CATALOG + "." + SCHEMA + ".gold_publications"}


def _warehouse_id(w: Any) -> str:
    for wh in w.warehouses.list():
        if wh.warehouse_type == "PRO" or wh.name == "Serverless Starter Warehouse":
            return wh.id
    return w.warehouses.list()[0].id


def _param(name: str, value: Any, sql_type: str = "STRING") -> StatementParameterListItem:
    return StatementParameterListItem(name=name, value=value, type=sql_type)


def _run_sql(
    w: Any,
    warehouse_id: str,
    statement: str,
    parameters: list[StatementParameterListItem] | None = None,
    timeout_s: int = 120,
) -> Any:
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
            f"SQL statement ended in {state}: {getattr(resp.status, 'error', None)}"
        )
    return resp


def _rows(resp: Any) -> list[dict[str, Any]]:
    columns = [c.name for c in resp.manifest.schema.columns]
    return [dict(zip(columns, values)) for values in (resp.result.data_array or [])]


def _assert_gold_table(table: str) -> str:
    name = (table or "").strip().lower()
    if not GOLD_TABLE_PATTERN.fullmatch(name):
        raise ValueError(
            "Dashboards can only read approved Gold tables "
            "(workspace.datapilotai.gold_*). Got: " + repr(table)
        )
    return name


def _assert_column(col: Any) -> str:
    name = str(col or "").strip()
    if not COLUMN_PATTERN.fullmatch(name):
        raise ValueError("Invalid column name: " + repr(col))
    return name


def list_gold_tables(w: Any) -> list[str]:
    """Gold tables visible in the datapilotai schema (Gold only, by design)."""
    resp = _run_sql(
        w,
        _warehouse_id(w),
        "SELECT table_name FROM " + CATALOG + ".information_schema.tables "
        "WHERE table_schema = :schema AND table_name LIKE 'gold%' "
        "ORDER BY table_name",
        [_param("schema", SCHEMA)],
    )
    return [
        CATALOG + "." + SCHEMA + "." + r["table_name"] for r in _rows(resp)
        if GOLD_TABLE_PATTERN.fullmatch(CATALOG + "." + SCHEMA + "." + r["table_name"])
        and CATALOG + "." + SCHEMA + "." + r["table_name"] not in NON_DATA_GOLD_TABLES
    ]


def list_columns(w: Any, gold_table: str) -> list[dict[str, Any]]:
    """Column names + types for a Gold table (validated Gold name only)."""
    table = _assert_gold_table(gold_table)
    resp = _run_sql(
        w,
        _warehouse_id(w),
        "SELECT column_name, data_type FROM " + CATALOG + ".information_schema.columns "
        "WHERE table_schema = :schema AND table_name = :table "
        "ORDER BY ordinal_position",
        [_param("schema", SCHEMA), _param("table", table.rsplit(".", 1)[1])],
    )
    return _rows(resp)


def validate_chart(chart: dict[str, Any], columns: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Validate one chart config; returns the normalized config. Raises on bad input."""
    if not isinstance(chart, dict):
        raise ValueError("Each chart must be an object.")
    ctype = str(chart.get("chart") or "bar").lower()
    if ctype not in CHART_TYPES:
        raise ValueError("Chart type must be one of: " + ", ".join(CHART_TYPES))
    x = _assert_column(chart.get("x"))
    out: dict[str, Any] = {"chart": ctype, "x": x, "title": str(chart.get("title") or "").strip()[:120]}
    raw_agg = chart.get("agg")
    if raw_agg is not None and str(raw_agg).strip() == "":
        agg = ""
    else:
        agg = str(raw_agg or ("count" if ctype != "scatter" else "")).lower().strip()
    y = chart.get("y")
    if agg and agg not in AGGREGATIONS:
        raise ValueError("Aggregation must be one of: " + ", ".join(AGGREGATIONS))
    if agg and agg != "count" and not y:
        raise ValueError("Aggregation '" + agg + "' needs a value column (y).")
    if agg == "count":
        out["y"] = _assert_column(y) if y else None
    elif agg:
        out["y"] = _assert_column(y)
    else:
        if ctype != "scatter" and ctype != "table":
            raise ValueError("Choose an aggregation or use the scatter/table chart.")
        out["y"] = _assert_column(y) if y else None
    out["agg"] = agg
    try:
        limit = int(chart.get("limit") or DEFAULT_ROW_LIMIT)
    except (TypeError, ValueError):
        limit = DEFAULT_ROW_LIMIT
    out["limit"] = max(10, min(limit, 10000))
    filters = chart.get("filters") or []
    if not isinstance(filters, list) or len(filters) > MAX_FILTERS:
        raise ValueError("Up to " + str(MAX_FILTERS) + " filters per chart.")
    norm_filters = []
    for flt in filters:
        if not isinstance(flt, dict):
            raise ValueError("Each filter must be an object.")
        col = _assert_column(flt.get("column"))
        op = str(flt.get("op") or "=").strip()
        if op not in FILTER_OPS:
            raise ValueError("Filter operator must be one of: " + ", ".join(FILTER_OPS))
        value = flt.get("value")
        if value is None or str(value).strip() == "":
            raise ValueError("Filter on " + col + " needs a value.")
        norm_filters.append({"column": col, "op": op, "value": str(value)})
    out["filters"] = norm_filters
    if columns is not None:
        known = {c["column_name"] for c in columns}
        for used in [out["x"]] + ([out["y"]] if out["y"] else []) + [f["column"] for f in out["filters"]]:
            if used not in known:
                raise ValueError("Column '" + used + "' is not in the Gold table.")
    return out


def build_chart_sql(
    chart: dict[str, Any],
    gold_table: str,
) -> tuple[str, list[StatementParameterListItem]]:
    """Chart SQL with identifiers validated by regex and values bound as parameters."""
    table = _assert_gold_table(gold_table)
    cfg = validate_chart(chart)
    params: list[StatementParameterListItem] = []
    where_parts: list[str] = []
    for i, flt in enumerate(cfg["filters"]):
        pname = "f" + str(i)
        col = flt["column"]
        if flt["op"] == "contains":
            where_parts.append("CAST(" + col + " AS STRING) LIKE :" + pname)
            params.append(_param(pname, "%" + flt["value"] + "%"))
        else:
            where_parts.append(col + " " + flt["op"] + " :" + pname)
            params.append(_param(pname, flt["value"]))
    where = " WHERE " + " AND ".join(where_parts) if where_parts else ""
    x = cfg["x"]
    if cfg["agg"] in ("", None):
        # scatter / table: raw rows
        cols = x + (", " + cfg["y"] if cfg["y"] else "")
        sql = "SELECT " + cols + " FROM " + table + where + " LIMIT " + str(cfg["limit"])
        return sql, params
    if cfg["agg"] == "count":
        measure = "COUNT(*) AS record_count"
    elif cfg["agg"] == "count distinct":
        measure = "COUNT(DISTINCT " + cfg["y"] + ") AS distinct_" + cfg["y"]
    else:
        measure = AGGREGATIONS[cfg["agg"]] + "(" + cfg["y"] + ") AS " + cfg["agg"] + "_" + cfg["y"]
    sql = (
        "SELECT " + x + ", " + measure + " FROM " + table + where
        + " GROUP BY " + x + " ORDER BY 2 DESC LIMIT " + str(cfg["limit"])
    )
    return sql, params


def run_chart_query(w: Any, chart: dict[str, Any], gold_table: str) -> dict[str, Any]:
    """Execute one chart's aggregation and return {sql, columns, rows}."""
    sql, params = build_chart_sql(chart, gold_table)
    resp = _run_sql(w, _warehouse_id(w), sql, params)
    columns = [c.name for c in resp.manifest.schema.columns]
    rows = [dict(zip(columns, values)) for values in (resp.result.data_array or [])]
    return {"sql": sql, "columns": columns, "rows": rows}


NUMERIC_TYPES = {"INT", "BIGINT", "DOUBLE", "FLOAT", "DECIMAL", "LONG", "SHORT", "TINYINT"}
TEXT_TYPES = {"STRING", "VARCHAR", "CHAR"}
MAX_STAT_COLUMNS = 12


def compute_stats(w: Any, gold_table: str) -> dict[str, Any]:
    """Facts snapshot from a Gold table: row count plus per-column stats.

    One aggregate statement over regex-validated column names; top values
    for a few text columns via grouped count queries. This is the grounding
    data for the Business Insights Agent - nothing here is model-generated.
    """
    table = _assert_gold_table(gold_table)
    cols = list_columns(w, table)
    numeric = [c["column_name"] for c in cols if c["data_type"].upper() in NUMERIC_TYPES][:MAX_STAT_COLUMNS]
    text = [c["column_name"] for c in cols if c["data_type"].upper() in TEXT_TYPES][:MAX_STAT_COLUMNS]
    measures = ["COUNT(*) AS row_count"]
    for c in numeric:
        for fn in ("COUNT", "COUNT DISTINCT", "MIN", "MAX", "AVG", "SUM"):
            if fn == "COUNT DISTINCT":
                expr = "COUNT(DISTINCT " + c + ")"
            else:
                expr = fn + "(" + c + ")"
            measures.append(expr + " AS " + fn.replace(" ", "") + "_" + c)
    for c in text:
        measures.append("COUNT(DISTINCT " + c + ") AS distinct_" + c)
    resp = _run_sql(w, _warehouse_id(w), "SELECT " + ", ".join(measures) + " FROM " + table)
    row = _rows(resp)[0]
    stats: dict[str, Any] = {
        "table": table,
        "row_count": int(float(row.get("row_count") or 0)),
        "columns": {},
    }
    for c in cols:
        info: dict[str, Any] = {"type": c["data_type"]}
        if c["column_name"] in numeric or c["column_name"] in text:
            info["distinct"] = int(float(row.get("distinct_" + c["column_name"])
                                          or row.get("COUNTDISTINCT_" + c["column_name"]) or 0))
        if c["column_name"] in numeric:
            for fn in ("COUNT", "MIN", "MAX", "AVG", "SUM"):
                val = row.get(fn + "_" + c["column_name"])
                if val is not None:
                    info[fn.lower()] = val
        stats["columns"][c["column_name"]] = info
    for c in text[:3]:
        try:
            tv = _run_sql(
                w, _warehouse_id(w),
                "SELECT " + c + " AS value, COUNT(*) AS cnt FROM " + table
                + " GROUP BY " + c + " ORDER BY cnt DESC NULLS LAST LIMIT 5",
            )
            stats["columns"][c]["top_values"] = [
                {"value": str(r["value"]), "count": int(float(r["cnt"]))} for r in _rows(tv)
            ]
        except Exception:  # noqa: BLE001 - top values are best-effort
            continue
    return stats


def new_dashboard_config(gold_table: str, charts: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate a whole dashboard (list of charts) against one Gold table."""
    table = _assert_gold_table(gold_table)
    if not isinstance(charts, list) or not charts:
        raise ValueError("A dashboard needs at least one chart.")
    if len(charts) > MAX_CHARTS:
        raise ValueError("Up to " + str(MAX_CHARTS) + " charts per dashboard.")
    columns = None  # column existence is checked at query/render time
    return {
        "version": "1.0",
        "gold_table": table,
        "charts": [validate_chart(c, columns) for c in charts],
    }


def save_dashboard(
    w: Any,
    project: str,
    gold_table: str,
    title: str,
    charts: list[dict[str, Any]],
    created_by: str | None = None,
) -> dict[str, Any]:
    config = new_dashboard_config(gold_table, charts)
    dashboard_id = uuid.uuid4().hex[:16]
    if created_by is None:
        try:
            created_by = w.current_user.me().user_name
        except Exception:
            created_by = "unknown"
    config_json = json.dumps(config, sort_keys=True)
    if len(config_json) > 100000:
        raise ValueError("Dashboard config too large (max 100 KB).")
    _run_sql(
        w,
        _warehouse_id(w),
        "INSERT INTO " + DASHBOARDS_TABLE + " VALUES (:id, current_timestamp(), "
        ":project, :gold_table, :title, :config_json, :created_by)",
        [
            _param("id", dashboard_id),
            _param("project", str(project)),
            _param("gold_table", config["gold_table"]),
            _param("title", (title or "Untitled dashboard").strip()[:120]),
            _param("config_json", config_json),
            _param("created_by", created_by),
        ],
    )
    return {"dashboard_id": dashboard_id, "title": title, "config": config}


def fetch_dashboards(w: Any, project: str | None = None) -> list[dict[str, Any]]:
    params = []
    where = ""
    if project:
        where = " WHERE project_name = :project"
        params = [_param("project", str(project))]
    resp = _run_sql(
        w,
        _warehouse_id(w),
        "SELECT dashboard_id, created_at, project_name, gold_table, title, "
        "config_json, created_by FROM " + DASHBOARDS_TABLE + where
        + " ORDER BY created_at DESC LIMIT 200",
        params or None,
    )
    rows = _rows(resp)
    for r in rows:
        try:
            r["config"] = json.loads(r.get("config_json") or "{}")
        except json.JSONDecodeError:
            r["config"] = {}
    return rows


def delete_dashboard(w: Any, dashboard_id: str) -> None:
    if not re.fullmatch(r"[a-f0-9]{8,32}", str(dashboard_id)):
        raise ValueError("Invalid dashboard id.")
    _run_sql(
        w,
        _warehouse_id(w),
        "DELETE FROM " + DASHBOARDS_TABLE + " WHERE dashboard_id = :id",
        [_param("id", str(dashboard_id))],
    )
