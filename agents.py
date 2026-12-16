"""AI agents (Phase 7): schema agent + transformation agent.

The agents read a Silver table's profile snapshot and ask the model serving
endpoint for typed cleaning suggestions. Every suggestion is re-validated
through the same strict plan rules as manual operations (cleaning.validate_plan),
so the model can only ever propose operations the plan system already supports.
AI suggests - the user decides.
"""

import json
import re
from typing import Any

from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

import cleaning

AGENT_ENDPOINT = "databricks-gpt-oss-120b"
AGENT_MAX_TOKENS = 900
AGENT_TEMPERATURE = 0.0
MAX_SUGGESTIONS = 20

SCHEMA_AGENT_OPS = {"cast_column", "rename_column", "drop_columns"}
TRANSFORMATION_AGENT_OPS = {"drop_nulls", "drop_duplicates", "trim_strings", "fill_nulls"}

_TYPE_ALIASES = {
    "integer": "int", "int64": "int", "long": "bigint",
    "str": "string", "varchar": "string", "text": "string",
    "float64": "double", "decimal": "double", "number": "double",
    "bool": "boolean", "datetime": "timestamp", "datetime64": "timestamp",
}

_SYSTEM_PROMPT = (
    "You are a careful data engineer reviewing a cleaned Delta table profile. "
    "Propose only operations from the allowed list, using EXACT column names from "
    "the schema. Respond with JSON only - no prose, no markdown fences - in the "
    "shape: {\"suggestions\": [{\"op\": \"...\", ...fields..., \"reason\": \"...\"}]}. "
    "At most " + str(MAX_SUGGESTIONS) + " suggestions. If nothing needs fixing, "
    "return an empty suggestions list."
)


def query_llm(w: Any, system: str, user: str) -> str:
    """One chat completion against the workspace model serving endpoint."""
    response = w.serving_endpoints.query(
        name=AGENT_ENDPOINT,
        messages=[
            ChatMessage(role=ChatMessageRole.SYSTEM, content=system),
            ChatMessage(role=ChatMessageRole.USER, content=user),
        ],
        max_tokens=AGENT_MAX_TOKENS,
        temperature=AGENT_TEMPERATURE,
    )
    body = response if isinstance(response, dict) else response.as_dict()
    choices = body.get("choices") or []
    if not choices:
        raise ValueError("model returned no choices")
    message = choices[0].get("message") or {}
    return message.get("content") or ""


def _extract_json(content: str) -> dict[str, Any]:
    """Parse the JSON object from a model reply, tolerating fences/prose."""
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("model reply did not contain a JSON object")


def _normalize_op(raw: Any, allowed_ops: set[str]) -> dict[str, Any] | None:
    """Coerce one model suggestion into a typed plan op, or None."""
    if not isinstance(raw, dict):
        return None
    kind = raw.get("op")
    if kind not in allowed_ops:
        return None
    op: dict[str, Any] = {"op": kind}
    if kind in ("drop_nulls", "trim_strings", "drop_columns", "drop_duplicates"):
        cols = raw.get("columns")
        if not isinstance(cols, list) or not cols:
            return None
        cols = [str(c).strip() for c in cols if str(c).strip()]
        if not cols:
            return None
        op["columns"] = cols
    elif kind == "cast_column":
        to_type = str(raw.get("to_type") or "").strip().lower()
        to_type = _TYPE_ALIASES.get(to_type, to_type)
        if not raw.get("column") or to_type not in cleaning.CAST_TYPES:
            return None
        op["column"] = str(raw["column"]).strip()
        op["to_type"] = to_type
    elif kind == "rename_column":
        if not raw.get("from") or not raw.get("to"):
            return None
        op["from"] = str(raw["from"]).strip()
        op["to"] = str(raw["to"]).strip().lower()
    elif kind == "fill_nulls":
        if not raw.get("column") or raw.get("value") is None:
            return None
        op["column"] = str(raw["column"]).strip()
        op["value"] = str(raw["value"])
    return op


def _run_agent(w: Any, profile: dict[str, Any], columns: list[str], allowed_ops: set[str],
               task: str) -> dict[str, Any]:
    """Common agent flow: prompt -> parse -> normalize -> validate each op."""
    schema_text = json.dumps({"columns": columns}, indent=2)
    profile_text = json.dumps(profile, indent=2, default=str)[:6000]
    user_prompt = (
        "Task: " + task + "\n\n"
        "Allowed operations (with their JSON fields):\n"
        "- cast_column: {op, column, to_type} - to_type one of "
        + str(sorted(cleaning.CAST_TYPES)) + "\n"
        "- rename_column: {op, from, to} - to must be lowercase snake_case\n"
        "- drop_columns: {op, columns}\n"
        "- drop_nulls: {op, columns}\n"
        "- drop_duplicates: {op, columns} (columns optional = all)\n"
        "- trim_strings: {op, columns}\n"
        "- fill_nulls: {op, column, value} - value as a plain string\n\n"
        "You may ONLY use these ops: " + str(sorted(allowed_ops)) + "\n\n"
        "Table schema:\n" + schema_text + "\n\n"
        "Profile snapshot (n_rows, per-column stats, top values):\n" + profile_text
    )
    content = query_llm(w, _SYSTEM_PROMPT, user_prompt)
    parsed = _extract_json(content)
    raw_suggestions = parsed.get("suggestions")
    if not isinstance(raw_suggestions, list):
        raise ValueError("model reply JSON has no suggestions list")

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for raw in raw_suggestions[:MAX_SUGGESTIONS]:
        op = _normalize_op(raw, allowed_ops)
        if op is None:
            rejected.append({"suggestion": json.dumps(raw)[:200], "why": "not a supported operation shape"})
            continue
        dummy = cleaning.new_plan("agent", "workspace.datapilotai.silver_agent", [op])
        errors = cleaning.validate_plan(dummy, columns)
        if errors:
            rejected.append({"suggestion": json.dumps(op)[:200], "why": "; ".join(errors)})
            continue
        entry = dict(op)
        entry["reason"] = str(raw.get("reason") or "")[:200]
        if not any({k: v for k, v in e.items() if k != "reason"} == {k: v for k, v in entry.items() if k != "reason"}
                   for e in accepted):
            accepted.append(entry)
    return {"suggestions": accepted, "rejected": rejected, "raw": content[:2000]}


def schema_agent(w: Any, profile: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    """Suggest schema improvements: casts, renames, column drops."""
    return _run_agent(
        w, profile, columns, SCHEMA_AGENT_OPS,
        "Improve the table SCHEMA: wrong column types (cast_column), unclear or "
        "inconsistent column names (rename_column), or columns that are empty or "
        "useless (drop_columns). Do not propose dropping columns that hold data.",
    )


def transformation_agent(w: Any, profile: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    """Suggest row-level cleaning: nulls, duplicates, whitespace, fill values."""
    return _run_agent(
        w, profile, columns, TRANSFORMATION_AGENT_OPS,
        "Improve ROW QUALITY: drop rows with nulls in key columns (drop_nulls), "
        "remove duplicate rows (drop_duplicates), trim whitespace in text columns "
        "(trim_strings), or fill nulls with a sensible constant (fill_nulls).",
    )
