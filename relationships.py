# DataPilot AI v2 Phase 3: dataset understanding + relationship discovery.
#
# Deterministic engine: schemas and keys are read from Unity Catalog, all
# candidate evidence (uniqueness, value overlap, join row counts) is computed
# with SQL on the real data. The LLM is only used to EXPLAIN entities, never
# to decide relationships.

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from databricks.sdk.service.sql import StatementParameterListItem

import agents as ai_agents
import registry
import silver as silver_layer

CATALOG = "workspace"
SCHEMA = "datapilotai"
RELATIONSHIPS_TABLE = CATALOG + "." + SCHEMA + ".relationships"
COLUMN_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SYSTEM_COLUMNS = {"_bronze_path", "_silver_at", "_cleaned_at"}
MIN_OVERLAP_RATIO = 0.3
MIN_CONFIDENCE = 0.35
MAX_TABLES_PER_DATASET = 25
MAX_CANDIDATES = 30

_TYPE_FAMILIES = {
    "tinyint": "int", "smallint": "int", "int": "int", "bigint": "int",
    "float": "num", "double": "num", "decimal": "num",
    "string": "string", "varchar": "string", "char": "string",
    "date": "date", "timestamp": "date", "boolean": "bool",
}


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
    timeout_s: int = 180,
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


def _me(w: Any) -> str:
    try:
        return w.current_user.me().user_name
    except Exception:  # noqa: BLE001 - audit field is best-effort
        return "unknown"


def _assert_column(name: Any) -> str:
    text = str(name or "")
    if not COLUMN_PATTERN.fullmatch(text):
        raise ValueError("Unsafe column name: " + repr(name))
    return text


def _type_family(data_type: str) -> str:
    base = str(data_type or "string").strip().lower()
    base = base.split("(")[0]
    if base in _TYPE_FAMILIES:
        return _TYPE_FAMILIES[base]
    return "other"


def _type_compat(fa: str, fb: str) -> float:
    if fa == fb:
        return 1.0
    pair = {fa, fb}
    if pair == {"int", "string"}:
        return 0.7
    if pair == {"num", "string"} or pair == {"int", "num"}:
        return 0.8
    return 0.3


# --- schema reading ------------------------------------------------------

def describe_columns(w: Any, table: str) -> list[dict[str, Any]]:
    # [{name, type}] from DESCRIBE TABLE, skipping partition metadata rows.
    resp = _run_sql(w, "DESCRIBE TABLE " + table)
    out = []
    for r in _rows(resp):
        name = r.get("col_name") or ""
        if not name or name.startswith("#") or not name.strip():
            continue
        if not COLUMN_PATTERN.fullmatch(name.strip()):
            continue
        out.append({"name": name.strip(), "type": r.get("data_type") or ""})
    return out


def dataset_tables(w: Any, project: str, dataset: str) -> list[dict[str, Any]]:
    # Silver tables that exist for the files registered in a dataset group.
    files = registry.list_dataset_files(w, project, dataset)
    out = []
    for f in files[:MAX_TABLES_PER_DATASET]:
        try:
            table = silver_layer.derive_silver_table(project, f["file_name"])
        except ValueError:
            continue
        if registry.table_row_count(w, table) is None:
            continue
        out.append({"file_name": f["file_name"], "table": table, "file_format": f.get("file_format")})
    return out


def _column_stats(w: Any, table: str, columns: list[str]) -> dict[str, Any]:
    # One statement: total rows + per-column non-null and distinct counts.
    parts = ["count(*) AS n_total"]
    for c in columns:
        safe = _assert_column(c)
        parts.append("count(" + safe + ") AS nn_" + safe)
        parts.append("count(DISTINCT " + safe + ") AS d_" + safe)
    stmt = "SELECT " + ", ".join(parts) + " FROM " + table
    rows = _rows(_run_sql(w, stmt))
    if not rows:
        return {}
    return rows[0]


# --- discovery ------------------------------------------------------------

def discover_relationships(w: Any, project: str, dataset: str) -> dict[str, Any]:
    # Deterministic schema + key + relationship discovery for a dataset group.
    tables = dataset_tables(w, project, dataset)
    if not tables:
        raise ValueError(
            "No transformed Silver tables found for dataset " + dataset
            + ". Run the transform first (Transform page)."
        )

    table_info: list[dict[str, Any]] = []
    for t in tables:
        cols = [c for c in describe_columns(w, t["table"]) if c["name"] not in SYSTEM_COLUMNS]
        names = [c["name"] for c in cols]
        stats = _column_stats(w, t["table"], names) if names else {}
        n_total = int(float(stats.get("n_total") or 0))
        col_details = []
        for c in cols:
            nn = int(float(stats.get("nn_" + c["name"]) or 0))
            d = int(float(stats.get("d_" + c["name"]) or 0))
            is_pk = d > 1 and nn > 0 and d == nn and nn == n_total
            col_details.append(
                {
                    "name": c["name"],
                    "type": c["type"],
                    "family": _type_family(c["type"]),
                    "non_null": nn,
                    "distinct": d,
                    "is_pk": is_pk,
                }
            )
        table_info.append(
            {
                "file_name": t["file_name"],
                "table": t["table"],
                "rows": n_total,
                "columns": col_details,
                "pks": [c["name"] for c in col_details if c["is_pk"]],
            }
        )

    by_table = {t["table"]: t for t in table_info}
    col_map = {
        t["table"]: {c["name"]: c for c in t["columns"]} for t in table_info
    }

    candidates = []
    ordered = sorted(by_table)
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            ta, tb = ordered[i], ordered[j]
            names_a = {c["name"]: c for c in by_table[ta]["columns"]}
            names_b = {c["name"]: c for c in by_table[tb]["columns"]}
            common = set(names_a) & set(names_b)
            for cname in sorted(common):
                ca, cb = names_a[cname], names_b[cname]
                cand = _evaluate_candidate(w, ta, ca, tb, cb, by_table)
                if cand is not None:
                    candidates.append(cand)
                if len(candidates) >= MAX_CANDIDATES * 3:
                    break

    candidates.sort(key=lambda c: c["confidence"], reverse=True)
    candidates = [c for c in candidates if c["confidence"] >= MIN_CONFIDENCE][:MAX_CANDIDATES]

    return {
        "project": registry._safe_project(project) if hasattr(registry, "_safe_project") else project,
        "dataset": dataset,
        "tables": table_info,
        "candidates": candidates,
    }


def _evaluate_candidate(
    w: Any, table_a: str, col_a: dict[str, Any],
    table_b: str, col_b: dict[str, Any],
    by_table: dict[str, Any],
) -> dict[str, Any] | None:
    # Value-validate one column pair. Returns a candidate dict or None.
    ca, cb = _assert_column(col_a["name"]), _assert_column(col_b["name"])
    stmt = (
        "SELECT "
        "(SELECT count(*) FROM "
        "(SELECT DISTINCT cast(" + ca + " AS STRING) AS v FROM " + table_a
        + " WHERE " + ca + " IS NOT NULL) x "
        "JOIN (SELECT DISTINCT cast(" + cb + " AS STRING) AS v FROM " + table_b
        + " WHERE " + cb + " IS NOT NULL) y ON x.v = y.v) AS overlap, "
        "(SELECT count(*) FROM " + table_a + " a JOIN " + table_b
        + " b ON cast(a." + ca + " AS STRING) = cast(b." + cb + " AS STRING)) AS join_rows"
    )
    try:
        rows = _rows(_run_sql(w, stmt))
    except Exception:  # noqa: BLE001 - unreadable pair -> skip
        return None
    if not rows:
        return None
    overlap = int(float(rows[0].get("overlap") or 0))
    join_rows = int(float(rows[0].get("join_rows") or 0))

    rows_a = by_table[table_a]["rows"]
    rows_b = by_table[table_b]["rows"]
    d_a, d_b = col_a["distinct"], col_b["distinct"]
    nn_a, nn_b = col_a["non_null"], col_b["non_null"]

    min_dist = min(d_a, d_b)
    overlap_ratio = (overlap / min_dist) if min_dist > 0 else 0.0
    if overlap_ratio < MIN_OVERLAP_RATIO:
        return None

    unique_a = d_a > 0 and d_a == nn_a
    unique_b = d_b > 0 and d_b == nn_b
    if unique_a and unique_b:
        cardinality = "one-to-one"
        side_uniq = min(d_a / nn_a if nn_a else 0.0, d_b / nn_b if nn_b else 0.0)
    elif unique_a and not unique_b:
        cardinality = "one-to-many"
        side_uniq = d_a / nn_a if nn_a else 0.0
    elif not unique_a and unique_b:
        cardinality = "many-to-one"
        side_uniq = d_b / nn_b if nn_b else 0.0
    else:
        cardinality = "many-to-many"
        side_uniq = min(d_a / nn_a if nn_a else 0.0, d_b / nn_b if nn_b else 0.0) * 0.8

    compat = _type_compat(col_a["family"], col_b["family"])
    confidence = 0.55 * overlap_ratio + 0.30 * side_uniq + 0.15 * compat
    if cardinality == "many-to-many":
        confidence *= 0.8
    confidence = round(max(0.0, min(1.0, confidence)), 3)

    growth = (join_rows / max(rows_a, rows_b)) if max(rows_a, rows_b) > 0 else 0.0
    return {
        "left_table": table_a,
        "left_column": col_a["name"],
        "right_table": table_b,
        "right_column": col_b["name"],
        "cardinality": cardinality,
        "confidence": confidence,
        "overlap": overlap,
        "overlap_ratio": round(overlap_ratio, 3),
        "join_rows": join_rows,
        "growth_factor": round(growth, 3),
        "join_risk": growth > 1.05,
        "orphans_left": max(0, d_a - overlap),
        "orphans_right": max(0, d_b - overlap),
    }


# --- persistence ----------------------------------------------------------

def _pair_key(left_table: str, left_column: str, right_table: str, right_column: str) -> tuple[str, str, str, str]:
    return (left_table, left_column, right_table, right_column)


def set_relationship_status(
    w: Any, project: str, dataset: str, cand: dict[str, Any], status: str, note: str = "",
) -> str:
    # Insert or update the decision for one candidate pair. Returns the rel id.
    safe = registry._safe_project(project)
    key = _pair_key(
        cand["left_table"], cand["left_column"], cand["right_table"], cand["right_column"]
    )
    existing = _rows(_run_sql(
        w,
        "SELECT rel_id FROM " + RELATIONSHIPS_TABLE
        + " WHERE left_table = :lt AND left_column = :lc AND right_table = :rt"
        + " AND right_column = :rc AND project_name = :p AND dataset_name = :d"
        + " ORDER BY created_at DESC LIMIT 1",
        [
            _param("lt", key[0]), _param("lc", key[1]), _param("rt", key[2]),
            _param("rc", key[3]), _param("p", safe), _param("d", dataset),
        ],
    ))
    evidence = {
        k: cand.get(k)
        for k in (
            "overlap", "overlap_ratio", "join_rows", "growth_factor", "join_risk",
            "orphans_left", "orphans_right",
        )
    }
    evidence["note"] = note
    if existing:
        rel_id = existing[0]["rel_id"]
        _run_sql(
            w,
            "UPDATE " + RELATIONSHIPS_TABLE + " SET status = :status, confidence = :conf,"
            " cardinality = :card, evidence_json = :ev WHERE rel_id = :id",
            [
                _param("status", status),
                _param("conf", float(cand.get("confidence") or 0)),
                _param("card", str(cand.get("cardinality") or "")),
                _param("ev", json.dumps(evidence, default=str)[:8000]),
                _param("id", rel_id),
            ],
        )
        return rel_id
    rel_id = "rel-" + uuid.uuid4().hex[:12]
    _run_sql(
        w,
        "INSERT INTO " + RELATIONSHIPS_TABLE + " VALUES (:id, current_timestamp(), :p, :d,"
        " :lt, :lc, :rt, :rc, :card, :conf, :status, :ev, :by)",
        [
            _param("id", rel_id), _param("p", safe), _param("d", dataset),
            _param("lt", key[0]), _param("lc", key[1]), _param("rt", key[2]), _param("rc", key[3]),
            _param("card", str(cand.get("cardinality") or "")),
            _param("conf", float(cand.get("confidence") or 0)),
            _param("status", status),
            _param("ev", json.dumps(evidence, default=str)[:8000]),
            _param("by", _me(w)),
        ],
    )
    return rel_id


def list_relationships(
    w: Any, project: str, dataset: str, status: str | None = None,
) -> list[dict[str, Any]]:
    # Saved decisions; newest decision wins per pair (all rows returned, UI dedupes).
    where = " WHERE project_name = :p AND dataset_name = :d"
    params = [_param("p", registry._safe_project(project)), _param("d", dataset)]
    if status:
        where += " AND status = :st"
        params.append(_param("st", status))
    resp = _run_sql(
        w,
        "SELECT rel_id, created_at, left_table, left_column, right_table, right_column,"
        " cardinality, confidence, status, evidence_json FROM " + RELATIONSHIPS_TABLE + where
        + " ORDER BY created_at DESC LIMIT 200",
        params,
    )
    rows = _rows(resp)
    seen = set()
    deduped = []
    for r in rows:
        k = _pair_key(r["left_table"], r["left_column"], r["right_table"], r["right_column"])
        if k in seen:
            continue
        seen.add(k)
        deduped.append(r)
    return deduped


# --- AI explanation (grounded; never decides relationships) -----------------

def explain_dataset(w: Any, discovery: dict[str, Any]) -> dict[str, Any]:
    # Ask the model to label entities + summarize the dataset from REAL schema facts.
    compact = {
        "tables": [
            {
                "table": t["table"].rsplit(".", 1)[-1],
                "rows": t["rows"],
                "columns": [c["name"] for c in t["columns"]][:15],
                "pk_candidates": t["pks"],
            }
            for t in discovery.get("tables", [])
        ],
        "candidate_relationships": [
            {
                "left": c["left_table"].rsplit(".", 1)[-1] + "." + c["left_column"],
                "right": c["right_table"].rsplit(".", 1)[-1] + "." + c["right_column"],
                "cardinality": c["cardinality"],
                "confidence": c["confidence"],
            }
            for c in discovery.get("candidates", [])[:12]
        ],
    }
    system = (
        "You are a data model reviewer. You receive real table schemas, row counts, "
        "primary-key candidates and value-validated relationship candidates from a "
        "dataset group. Describe the likely business meaning of each table and the "
        "overall dataset in one short summary. Do not invent columns, tables or "
        "numbers. Respond with JSON only, no prose outside JSON, in the shape: "
        "{\"entities\": [{\"table\": \"...\", \"meaning\": \"...\", \"role\": \"fact|dimension|reference\"}], "
        "\"summary\": \"...\"}"
    )
    user = "DATASET FACTS JSON: " + json.dumps(compact, default=str)
    content = ai_agents.query_llm(w, system, user, max_tokens=900)
    parsed = ai_agents._extract_json_robust(content)
    entities = parsed.get("entities")
    if not isinstance(entities, list):
        entities = []
    summary = str(parsed.get("summary") or "")[:2000]
    result = {"entities": entities, "summary": summary, "raw": content[:2000]}
    registry.log_agent_activity(
        w, "dataset_understanding_agent", "explain_dataset",
        input_ref="dataset:" + str(discovery.get("dataset")),
        output={"entities": len(entities), "summary_chars": len(summary)},
        status="success",
    )
    return result
