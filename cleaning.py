"""DataPilot AI — typed cleaning plans (Phase 5).

A cleaning plan is a validated JSON document that describes how to turn a
Silver table into a Gold table. The plan is built interactively in the app,
validated here, previewed by the datapilotai-cleaner serverless job
(mode=preview, no data written) and saved as a draft. Approval and Gold
publish come in Phase 6.

Every user value is parameter-bound; identifiers are strictly validated.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

import ast as _ast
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
from silver import SILVER_TABLE_PATTERN

PLAN_VERSION = "1.0"
CLEANER_JOB_ID = 1087766798680239
CLEANING_PLANS_TABLE = CATALOG + "." + SCHEMA + ".cleaning_plans"
CLEANING_RUNS_TABLE = CATALOG + "." + SCHEMA + ".cleaning_runs"
GOLD_TABLE_PATTERN = re.compile(r"workspace\.datapilotai\.gold_[a-z0-9][a-z0-9_]*")
POLL_SECONDS = 5
POLL_TIMEOUT_S = 600
MAX_OPS = 20

CAST_TYPES = {"int", "bigint", "double", "float", "string", "boolean", "date", "timestamp"}
OP_LABELS = {
    "drop_nulls": "Drop rows with nulls",
    "drop_duplicates": "Drop duplicate rows",
    "cast_column": "Change column type",
    "rename_column": "Rename column",
    "trim_strings": "Trim whitespace",
    "fill_nulls": "Fill nulls with a value",
    "drop_columns": "Drop columns",
    "custom_code": "Custom transformation (PySpark)",
}
CUSTOM_CODE_MAX_CHARS = 10000
CUSTOM_CODE_TEMPLATE = '''def transform(df):
    """df is a PySpark DataFrame — return the transformed DataFrame."""
    from pyspark.sql import functions as F

    return df  # replace with your transformation'''
DIFF_SAMPLE_ROWS = 50

_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")


def _validate_silver(table: str) -> str:
    if not SILVER_TABLE_PATTERN.fullmatch(table):
        raise ValueError("Not a valid Silver table name: " + str(table))
    return table


def _validate_gold(table: str) -> str:
    if not GOLD_TABLE_PATTERN.fullmatch(table):
        raise ValueError("Not a valid Gold table name: " + str(table))
    return table


def derive_gold_table(project: str, silver_table: str) -> str:
    """Deterministic: silver_<stem> -> gold_<stem> (already snake_case)."""
    _validate_silver(silver_table)
    table = silver_table.replace(".silver_", ".gold_", 1)
    return _validate_gold(table)


def new_plan(project: str, silver_table: str, operations: list[dict] | None = None) -> dict[str, Any]:
    project = safe_name(project)
    _validate_silver(silver_table)
    return {
        "plan_version": PLAN_VERSION,
        "project": project,
        "silver_table": silver_table,
        "gold_table": derive_gold_table(project, silver_table),
        "operations": list(operations or []),
    }


def suggest_operations(profile: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Rule-based suggestions derived from the latest profile snapshot."""
    if not profile:
        return []
    suggestions: list[dict[str, Any]] = []
    text_cols_with_nulls: list[str] = []
    for col in profile.get("columns", []):
        if col.get("nulls", 0) > 0:
            suggestions.append({
                "op": "drop_nulls",
                "columns": [col["name"]],
                "reason": f"{col['nulls']} nulls ({col['null_pct']}%) in {col['name']}",
            })
        if col.get("type") == "string":
            text_cols_with_nulls.append(col["name"])
    if text_cols_with_nulls:
        suggestions.append({
            "op": "trim_strings",
            "columns": text_cols_with_nulls,
            "reason": "leading/trailing spaces in " + ", ".join(text_cols_with_nulls),
        })
    return suggestions


def validate_custom_code(code: str) -> list[str]:
    """Validate a custom PySpark transformation snippet."""
    if not isinstance(code, str) or not code.strip():
        return ["custom code is empty"]
    if len(code) > CUSTOM_CODE_MAX_CHARS:
        return ["custom code too long (max " + str(CUSTOM_CODE_MAX_CHARS) + " chars)"]
    try:
        tree = _ast.parse(code)
    except SyntaxError as exc:
        return ["syntax error: " + str(exc)]
    funcs = [n.name for n in _ast.walk(tree) if isinstance(n, _ast.FunctionDef)]
    if "transform" not in funcs:
        return ["must define a function transform(df) that returns a DataFrame"]
    return []


def validate_plan(plan: dict[str, Any], table_columns: list[str]) -> list[str]:
    """Return a list of validation errors (empty means valid)."""
    errors: list[str] = []
    try:
        _validate_silver(plan.get("silver_table") or "")
    except ValueError as exc:
        errors.append(str(exc))
    try:
        _validate_gold(plan.get("gold_table") or "")
    except ValueError as exc:
        errors.append(str(exc))
    if plan.get("plan_version") != PLAN_VERSION:
        errors.append("plan_version must be " + PLAN_VERSION)
    cols = set(table_columns)
    ops = plan.get("operations")
    if not isinstance(ops, list):
        errors.append("operations must be a list")
        return errors
    if len(ops) > MAX_OPS:
        errors.append("too many operations (max " + str(MAX_OPS) + ")")
    renames: dict[str, str] = {}
    for i, op in enumerate(ops):
        kind = op.get("op")
        label = "operation " + str(i + 1) + " (" + str(kind) + ")"
        if kind not in OP_LABELS:
            errors.append(label + ": unknown operation")
            continue
        cols_out = []
        for j, c in enumerate(table_columns):
            cols_out.append(renames.get(c, c))
        available = set(cols_out)

        def _need_columns(op=op) -> list[str] | None:
            value = op.get("columns")
            if not isinstance(value, list) or not value:
                return None
            return value

        if kind in ("drop_nulls", "trim_strings", "drop_columns"):
            value = _need_columns()
            if value is None:
                errors.append(label + ": at least one column required")
            else:
                for c in value:
                    if c not in available:
                        errors.append(label + ": unknown column " + str(c))
        elif kind == "drop_duplicates":
            value = op.get("columns")
            if value is not None:
                if not isinstance(value, list):
                    errors.append(label + ": columns must be a list")
                else:
                    for c in value:
                        if c not in available:
                            errors.append(label + ": unknown column " + str(c))
        elif kind == "cast_column":
            if op.get("column") not in available:
                errors.append(label + ": unknown column " + str(op.get("column")))
            if op.get("to_type") not in CAST_TYPES:
                errors.append(label + ": to_type must be one of " + ", ".join(sorted(CAST_TYPES)))
        elif kind == "rename_column":
            src, dst = op.get("from"), op.get("to")
            if src not in available:
                errors.append(label + ": unknown column " + str(src))
            if not isinstance(dst, str) or not _IDENT.fullmatch(dst):
                errors.append(label + ": new name must be lowercase snake_case")
            elif dst in available and dst != src:
                errors.append(label + ": column " + dst + " already exists")
            else:
                renames[src] = dst
        elif kind == "fill_nulls":
            if op.get("column") not in available:
                errors.append(label + ": unknown column " + str(op.get("column")))
            if not isinstance(op.get("value"), str):
                errors.append(label + ": value must be a string")
        elif kind == "custom_code":
            for err in validate_custom_code(op.get("code")):
                errors.append(label + ": " + err)
    return errors


def fetch_run_result(w: Any, preview_token: str) -> dict[str, Any] | None:
    """Latest cleaning_runs row for a preview token, or None."""
    statement = (
        "SELECT run_at, mode, silver_table, gold_table, before_rows, after_rows,"
        " ops_json, diff_json, status, message FROM " + CLEANING_RUNS_TABLE
        + " WHERE preview_token = :token ORDER BY run_at DESC LIMIT 1"
    )
    parameters: list[StatementParameterListItem] = [_param("token", preview_token)]
    rows = _rows(_run_sql(w, get_warehouse_id(w), statement, parameters))
    if not rows:
        return None
    row = dict(rows[0])
    row["before_rows"] = int(row["before_rows"])
    row["after_rows"] = int(row["after_rows"])
    row["ops"] = json.loads(row.get("ops_json") or "[]")
    diff_raw = row.get("diff_json")
    row["diff"] = json.loads(diff_raw) if diff_raw else None
    return row


def run_cleaner(w: Any, plan: dict[str, Any], mode: str) -> dict[str, Any]:
    """Trigger the cleaner job (preview or execute) and wait for the result."""
    if mode not in ("preview", "execute"):
        raise ValueError("mode must be preview or execute")
    token = "tok-" + uuid.uuid4().hex[:12]
    run = w.jobs.run_now(
        job_id=CLEANER_JOB_ID,
        notebook_params={"plan_json": json.dumps(plan), "mode": mode, "preview_token": token},
    )
    run_id = run.run_id
    deadline = time.time() + POLL_TIMEOUT_S
    result_state = ""
    while time.time() < deadline:
        state = w.jobs.get_run(run_id=run_id).state
        life = state.life_cycle_state.value if state.life_cycle_state else ""
        result_state = state.result_state.value if state.result_state else ""
        if life in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
            break
        time.sleep(POLL_SECONDS)
    else:
        return {"run_id": run_id, "state": "TIMEOUT", "preview_token": token,
                "message": "cleaner job did not finish in " + str(POLL_TIMEOUT_S) + "s"}
    if result_state != "SUCCESS":
        return {"run_id": run_id, "state": result_state or "FAILED", "preview_token": token,
                "message": "cleaner job run failed"}
    result = fetch_run_result(w, token) or {}
    return {
        "run_id": run_id,
        "state": result_state,
        "preview_token": token,
        "before_rows": result.get("before_rows"),
        "after_rows": result.get("after_rows"),
        "status": result.get("status"),
        "message": result.get("message") or "",
        "ops": result.get("ops") or [],
        "diff": result.get("diff"),
    }


def save_plan(w: Any, plan: dict[str, Any]) -> str:
    """Save a draft plan; returns the plan_id."""
    try:
        created_by = w.current_user.me().user_name
    except Exception:  # noqa: BLE001 - audit field is best-effort
        created_by = "unknown"
    plan_id = "plan-" + uuid.uuid4().hex[:12]
    statement = (
        "INSERT INTO " + CLEANING_PLANS_TABLE
        + " VALUES (:plan_id, current_timestamp(), :project, :silver_table,"
        " :gold_table, :plan_json, :status, :created_by)"
    )
    parameters: list[StatementParameterListItem] = [
        _param("plan_id", plan_id),
        _param("project", plan["project"]),
        _param("silver_table", plan["silver_table"]),
        _param("gold_table", plan["gold_table"]),
        _param("plan_json", json.dumps(plan)),
        _param("status", "draft"),
        _param("created_by", created_by),
    ]
    _run_sql(w, get_warehouse_id(w), statement, parameters)
    return plan_id


def fetch_plans(w: Any, project: str, limit: int = 20) -> list[dict[str, Any]]:
    """Saved cleaning plans for a project (newest first)."""
    statement = (
        "SELECT plan_id, created_at, silver_table, gold_table, status, created_by FROM "
        + CLEANING_PLANS_TABLE + " WHERE project_name = :project"
        " ORDER BY created_at DESC LIMIT " + str(int(limit))
    )
    parameters: list[StatementParameterListItem] = [
        _param("project", safe_name(project))
    ]
    return _rows(_run_sql(w, get_warehouse_id(w), statement, parameters))


GOLD_PUBLICATIONS_TABLE = CATALOG + "." + SCHEMA + ".gold_publications"


def save_publication(
    w: Any,
    project: str,
    plan: dict[str, Any],
    result: dict[str, Any],
) -> None:
    """Record an approved Gold publish in the audit table."""
    try:
        published_by = w.current_user.me().user_name
    except Exception:  # noqa: BLE001 - audit field is best-effort
        published_by = "unknown"
    statement = (
        "INSERT INTO " + GOLD_PUBLICATIONS_TABLE
        + " VALUES (current_timestamp(), :project, :silver_table, :gold_table,"
        " :run_id, :before_rows, :after_rows, :ops_json, :published_by)"
    )
    parameters: list[StatementParameterListItem] = [
        _param("project", safe_name(project)),
        _param("silver_table", plan["silver_table"]),
        _param("gold_table", plan["gold_table"]),
        _param("run_id", str(result.get("run_id") or "")),
        _param("before_rows", int(result.get("before_rows") or 0)),
        _param("after_rows", int(result.get("after_rows") or 0)),
        _param("ops_json", json.dumps(result.get("ops") or [])),
        _param("published_by", published_by),
    ]
    _run_sql(w, get_warehouse_id(w), statement, parameters)


def fetch_publications(w: Any, project: str, limit: int = 20) -> list[dict[str, Any]]:
    """Published Gold tables for a project (newest first)."""
    statement = (
        "SELECT published_at, silver_table, gold_table, run_id, after_rows, published_by FROM "
        + GOLD_PUBLICATIONS_TABLE + " WHERE project_name = :project"
        " ORDER BY published_at DESC LIMIT " + str(int(limit))
    )
    parameters: list[StatementParameterListItem] = [
        _param("project", safe_name(project))
    ]
    return _rows(_run_sql(w, get_warehouse_id(w), statement, parameters))
