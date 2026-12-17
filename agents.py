"""AI agents (Phase 7): schema agent + transformation agent.
Phase 10 adds the Dashboard Agent (natural language -> validated chart
specs) and the Business Insights Agent (grounded in a facts snapshot
computed from the actual Gold data; every number is verified).

The agents read a table's profile/facts and ask the model serving
endpoint for typed suggestions. Every suggestion is re-validated
through the same strict rules as manual operations (cleaning.validate_plan,
dashboards.validate_chart), so the model can only ever propose what
the systems already support. AI suggests - the user decides.
"""

import json
import re
from typing import Any

from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

import cleaning
import dashboards as dashboards_layer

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


def query_llm(w: Any, system: str, user: str, max_tokens: int = AGENT_MAX_TOKENS) -> str:
    """One chat completion against the workspace model serving endpoint."""
    response = w.serving_endpoints.query(
        name=AGENT_ENDPOINT,
        messages=[
            ChatMessage(role=ChatMessageRole.SYSTEM, content=system),
            ChatMessage(role=ChatMessageRole.USER, content=user),
        ],
        max_tokens=max_tokens,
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


def _extract_json_robust(content: str) -> dict[str, Any]:
    """Parse the first balanced JSON object in a model reply.

    Tolerates markdown fences, prose around the JSON, and trailing junk
    after the object: scans for the first brace-balanced object and parses
    only that, so a second object or stray text never breaks parsing.
    """
    text = content.strip()
    if text.startswith("```"):
        nl = text.find(chr(10))
        if nl != -1:
            text = text[nl + 1:]
        if text.endswith("```"):
            text = text[:-3].rstrip()
    bs = chr(92)
    quote = chr(34)
    open_b = chr(123)
    close_b = chr(125)
    start = text.find(open_b)
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == bs:
                    escaped = True
                elif ch == quote:
                    in_string = False
            elif ch == quote:
                in_string = True
            elif ch == open_b:
                depth += 1
            elif ch == close_b:
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
        start = text.find(open_b, start + 1)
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
    parsed = _extract_json_robust(content)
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


def _audited(agent_name: str):
    # v2 Phase 1: audit trail for every agent call (best-effort, never raises
    # into the app; a logging failure must never break the agent itself).
    def deco(fn):
        def wrapper(w, *args, **kwargs):
            result = None
            status = "success"
            try:
                result = fn(w, *args, **kwargs)
                return result
            except BaseException:
                status = "failed"
                raise
            finally:
                try:
                    import registry as registry_layer

                    input_ref = ""
                    for a in args:
                        if isinstance(a, dict) and a.get("table"):
                            input_ref = "table:" + str(a["table"])
                            break
                    if not input_ref:
                        for a in args:
                            if isinstance(a, str) and a.startswith("workspace."):
                                input_ref = "table:" + a
                                break
                    out = result if isinstance(result, dict) else {"raw": str(result)[:200]}
                    registry_layer.log_agent_activity(
                        w,
                        agent_name,
                        fn.__name__,
                        input_ref=input_ref,
                        output=out,
                        status=status,
                    )
                except Exception:
                    pass
        return wrapper
    return deco


@_audited("schema_agent")
def schema_agent(w: Any, profile: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    """Suggest schema improvements: casts, renames, column drops."""
    return _run_agent(
        w, profile, columns, SCHEMA_AGENT_OPS,
        "Improve the table SCHEMA: wrong column types (cast_column), unclear or "
        "inconsistent column names (rename_column), or columns that are empty or "
        "useless (drop_columns). Do not propose dropping columns that hold data.",
    )


@_audited("transformation_agent")
def transformation_agent(w: Any, profile: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    """Suggest row-level cleaning: nulls, duplicates, whitespace, fill values."""
    return _run_agent(
        w, profile, columns, TRANSFORMATION_AGENT_OPS,
        "Improve ROW QUALITY: drop rows with nulls in key columns (drop_nulls), "
        "remove duplicate rows (drop_duplicates), trim whitespace in text columns "
        "(trim_strings), or fill nulls with a sensible constant (fill_nulls).",
    )


# --- Dashboard Agent (Phase 10) -----------------------------------------

_DASH_PROMPT_LEGACY = '''
    "You are an analytics engineer building charts over one SQL Delta table. "
    "Respond with JSON only - no prose, no markdown fences - in the shape: "
    '{\"charts\": [{\"chart\": \"...\", \"x\": \"...\", \"y\": \"...\", "
    "\"agg\": \"...\", \"limit\": 100, \"title\": \"...\", "
    "\"filters\": [{\"column\": \"...\", \"op\": \"...\", \"value\": \"...\"}]}]}'. "
    "At most 4 charts. Use ONLY column names from the schema, exactly as given. "
    "Aggregate only numeric columns; group by categorical or date columns. "
    "Only add filters when the user request names a specific value."
)


'''

DASHBOARD_AGENT_SYSTEM = (
    "You are an analytics engineer building charts over one SQL Delta table. "
    "Respond with JSON only - no prose, no markdown fences - in the shape: "
    '{"charts": [{"chart": "...", "x": "...", "y": "...", '
    '"agg": "...", "limit": 100, "title": "...", '
    '"filters": [{"column": "...", "op": "...", "value": "..."}]}]}. '
    "At most 4 charts. Use ONLY column names from the schema, exactly as given. "
    "Aggregate only numeric columns; group by categorical or date columns. "
    "Only add filters when the user request names a specific value."
)


@_audited("dashboard_agent")
def suggest_dashboard_charts(
    w: Any, request: str, gold_table: str, columns: list[dict[str, Any]]
) -> dict[str, Any]:
    """Dashboard Agent: natural-language request -> validated chart specs.

    Every chart the model proposes is validated with the same strict rules
    as the manual builder (dashboards.validate_chart) against the real
    columns of the Gold table; anything invalid is rejected, never executed.
    """
    schema_lines = "\n".join(
        "- " + str(c["column_name"]) + ": " + str(c["data_type"]) for c in columns
    )
    user_prompt = (
        "User request: " + str(request).strip() + "\n\n"
        "Gold table: " + str(gold_table) + "\n"
        "Schema (column: type):\n" + schema_lines + "\n\n"
        "Rules:\n"
        "- chart must be one of " + str(list(dashboards_layer.CHART_TYPES)) + "\n"
        "- agg must be one of " + str(list(dashboards_layer.AGGREGATIONS))
        + " or an empty string for raw rows (only valid for chart types scatter or table)\n"
        "- y is required for sum/avg/min/max/count distinct and must be a numeric "
        "column; for count, omit y; for raw rows y is a second column to show\n"
        "- filters, when used, use op one of " + str(list(dashboards_layer.FILTER_OPS))
        + " with value an exact string from the data domain\n"
        "- limit between 20 and 1000\n"
        "- x should be a categorical or date column for aggregation charts\n"
    )
    content = query_llm(w, DASHBOARD_AGENT_SYSTEM, user_prompt, max_tokens=1400)
    parsed = _extract_json_robust(content)
    raw_charts = parsed.get("charts")
    if not isinstance(raw_charts, list):
        raise ValueError("model reply JSON has no charts list")
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for raw in raw_charts[:5]:
        try:
            cfg = dashboards_layer.validate_chart(raw, columns)
        except ValueError as exc:
            rejected.append({"suggestion": json.dumps(raw)[:200], "why": str(exc)})
        else:
            accepted.append(cfg)
    return {"charts": accepted, "rejected": rejected, "raw": content[:2000]}


# --- Business Insights Agent (Phase 10) ----------------------------------

_INSIGHTS_PROMPT_LEGACY = '''
    "You are a business analyst writing short, evidence-based insights about "
    "one dataset. RULES: every number you mention MUST appear exactly in the "
    "FACTS JSON provided - never invent, estimate, round or derive numbers. "
    "If a claim cannot be supported by the facts, do not make it. "
    "Respond with JSON only - no prose, no markdown fences - in the shape: "
    '{\"insights\": [{\"insight\": \"...\", \"evidence\": \"...\"}]}'. "
    "At most 6 insights. Keep each insight to one or two sentences."
)


'''

INSIGHTS_AGENT_SYSTEM = (
    "You are a business analyst writing short, evidence-based insights about "
    "one dataset. RULES: every number you mention MUST appear exactly in the "
    "FACTS JSON provided - never invent, estimate, round or derive numbers. "
    "If a claim cannot be supported by the facts, do not make it. "
    "Respond with JSON only - no prose, no markdown fences - in the shape: "
    '{"insights": [{"insight": "...", "evidence": "..."}]}. '
    "At most 6 insights. Keep each insight to one or two sentences."
)


def _unverified_numbers(text: str, facts_text: str) -> list[str]:
    """Numbers in text that do not appear anywhere in the facts."""
    missing: list[str] = []
    for token in re.findall(r"\d+(?:[.,]\d+)*", text):
        if token not in facts_text and token.replace(",", "") not in facts_text:
            missing.append(token)
    return missing


@_audited("insights_agent")
def insights_agent(w: Any, stats: dict[str, Any]) -> dict[str, Any]:
    """Business Insights Agent: facts snapshot -> verified insights.

    The model only ever sees numbers computed from the actual Gold table,
    and every insight is re-checked: if it mentions a number that is not in
    the facts, it is rejected before display.
    """
    facts_text = json.dumps(stats, indent=2, default=str)
    user_prompt = (
        "FACTS JSON (computed from the Gold table - the only numbers you may use):\n"
        + facts_text[:12000] + "\n\n"
        "Write up to 6 short business insights grounded ONLY in these facts. "
        "Mention the concrete numbers and which column/fact they come from. "
        "Do not mention any number that is not in the FACTS JSON."
    )
    content = query_llm(w, INSIGHTS_AGENT_SYSTEM, user_prompt, max_tokens=1400)
    parsed = _extract_json_robust(content)
    raw_list = parsed.get("insights")
    if not isinstance(raw_list, list):
        raise ValueError("model reply JSON has no insights list")
    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for raw in raw_list[:8]:
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("insight") or "").strip()
        evidence = str(raw.get("evidence") or "").strip()
        if not text:
            continue
        missing = _unverified_numbers(text + " " + evidence, facts_text)
        if missing:
            rejected.append({
                "suggestion": (text + " / " + evidence)[:300],
                "why": "numbers not in facts: " + ", ".join(missing[:5]),
            })
        else:
            verified.append({"insight": text[:500], "evidence": evidence[:500]})
    return {"insights": verified, "rejected": rejected, "facts": stats, "raw": content[:2000]}
