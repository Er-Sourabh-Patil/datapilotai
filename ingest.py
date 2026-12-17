"""DataPilot AI — Bronze-layer ingestion (Phase 2).

Streamlit-free, testable logic: validate a CSV, land the original bytes in
the Bronze Unity Catalog Volume (never modified, never overwritten), and log
an audit row in the ingestion_metadata Delta table. All Databricks access
goes through a databricks-sdk WorkspaceClient passed in by the caller.
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

from databricks.sdk.service.sql import StatementParameterListItem

CATALOG = "workspace"
SCHEMA = "datapilotai"
VOLUME = "bronze_raw"
VOLUME_ROOT = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
METADATA_TABLE = f"{CATALOG}.{SCHEMA}.ingestion_metadata"

MAX_FILE_BYTES = 100 * 1024 * 1024  # 100 MB MVP cap
PREVIEW_ROWS = 5
FILE_FORMATS = ("csv", "tsv", "xlsx", "json", "jsonl", "txt", "api")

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


_XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _xlsx_col_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - 64)
    return idx - 1


def parse_xlsx_rows(data: bytes) -> list[dict[str, str]]:
    """Parse the first worksheet of an .xlsx workbook with stdlib only.

    An .xlsx file is a zip of XML: shared strings + one worksheet. Rows come
    back as dicts keyed by the header row, all values as strings — type
    inference happens in the Silver job. Works everywhere (app, job,
    scratch) because it needs no Excel library.
    """
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sroot.findall(_XLSX_NS + "si"):
                shared.append(
                    "".join(t.text or "" for t in si.iter(_XLSX_NS + "t"))
                )
        sheet_name = next(
            n for n in z.namelist()
            if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        root = ET.fromstring(z.read(sheet_name))
        grid: list[dict[int, str]] = []
        for row in root.iter(_XLSX_NS + "row"):
            cells: dict[int, str] = {}
            for c in row.findall(_XLSX_NS + "c"):
                idx = _xlsx_col_index(c.get("r", "A1"))
                ctype = c.get("t", "n")
                v = c.find(_XLSX_NS + "v")
                if ctype == "inlineStr":
                    is_el = c.find(_XLSX_NS + "is")
                    val = (
                        "".join(t.text or "" for t in is_el.iter(_XLSX_NS + "t"))
                        if is_el is not None else ""
                    )
                elif ctype == "s":
                    val = shared[int(v.text)] if v is not None and v.text else ""
                else:
                    val = v.text if v is not None and v.text is not None else ""
                cells[idx] = val
            grid.append(cells)
    if not grid:
        return []
    width = max(max(r) for r in grid if r) + 1
    header = [grid[0].get(i, f"col{i + 1}") for i in range(width)]
    return [
        {header[i]: r.get(i, "") for i in range(width)} for r in grid[1:]
    ]


def _sniff_structured_text(data: bytes) -> str | None:
    """Return a delimiter if a .txt file looks like a delimited table."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None
    lines = [l for l in text.splitlines() if l.strip()][:10]
    if len(lines) < 2:
        return None
    for delimiter in ("\t", "|", ";"):
        counts = {line.count(delimiter) for line in lines}
        if len(counts) == 1 and next(iter(counts)) >= 1:
            return delimiter
    return None


def detect_format(file_name: str, data: bytes) -> str:
    """Detect one of FILE_FORMATS from the extension (+ sniffing for .txt).

    A .txt that looks like a consistent tab/pipe/semicolon table is treated
    as tsv so Silver gets typed columns; free text stays txt (one row per
    line).
    """
    lower = file_name.strip().lower()
    if lower.endswith(".csv"):
        return "csv"
    if lower.endswith(".tsv"):
        return "tsv"
    if lower.endswith((".xlsx", ".xls")):
        return "xlsx"
    if lower.endswith((".jsonl", ".ndjson")):
        return "jsonl"
    if lower.endswith(".json"):
        return "json"
    if lower.endswith(".txt"):
        return "tsv" if _sniff_structured_text(data) else "txt"
    raise ValueError(
        "Unsupported file type — use .csv, .tsv, .txt, .xlsx or .json/.jsonl"
    )


def validate_any(data: bytes, file_name: str) -> dict[str, Any]:
    """Validate any supported format. Returns a report dict; never raises."""
    report: dict[str, Any] = {
        "file_name": file_name,
        "size_bytes": len(data),
        "ok": False,
        "error": None,
        "file_format": None,
    }
    if not data:
        report["error"] = "File is empty."
        return report
    if len(data) > MAX_FILE_BYTES:
        report["error"] = (
            f"File is {len(data) / 1e6:.1f} MB; the cap is 100 MB."
        )
        return report
    try:
        fmt = detect_format(file_name, data)
    except ValueError as exc:
        report["error"] = str(exc)
        return report
    report["file_format"] = fmt

    if fmt in ("csv", "tsv"):
        inner = validate_csv(data, file_name)  # sniffs , ; \t | delimiters
        if not inner["ok"]:
            report["error"] = inner["error"]
            return report
        report.update(
            {k: inner[k] for k in
             ("delimiter", "headers", "n_columns", "n_rows", "ragged_rows", "preview")}
        )
        report["ok"] = True
        return report

    if fmt == "xlsx":
        try:
            rows = parse_xlsx_rows(data)
        except Exception:  # noqa: BLE001 - any zip/xml failure is "bad file"
            report["error"] = "Not a readable .xlsx workbook."
            return report
        if not rows:
            report["error"] = "The workbook's first sheet has no data rows."
            return report
        headers = list(rows[0])
        report.update(
            {
                "headers": headers,
                "n_columns": len(headers),
                "n_rows": len(rows),
                "preview": [list(r.values()) for r in rows[:PREVIEW_ROWS]],
            }
        )
        report["ok"] = True
        return report

    if fmt == "json":
        try:
            parsed = json.loads(data.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            report["error"] = "Not valid JSON: " + str(exc)[:200]
            return report
        records = parsed if isinstance(parsed, list) else [parsed]
        if not records:
            report["error"] = "JSON contains no records."
            return report
        report["n_rows"] = len(records)
        report["ok"] = True
        return report

    if fmt == "jsonl":
        try:
            lines = [
                l for l in data.decode("utf-8-sig").splitlines() if l.strip()
            ]
            records = [json.loads(l) for l in lines]
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            report["error"] = "Not valid JSON Lines: " + str(exc)[:200]
            return report
        if not records:
            report["error"] = "File has no JSON records."
            return report
        report["n_rows"] = len(records)
        report["ok"] = True
        return report

    # txt: free text, one Silver row per non-empty line
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    n_lines = len([l for l in text.splitlines() if l.strip()])
    if not n_lines:
        report["error"] = "Text file has no content."
        return report
    report["n_rows"] = n_lines
    report["ok"] = True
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


def ingest_file(
    w: Any,
    project: str,
    file_name: str,
    data: bytes,
    uploaded_by: str | None = None,
) -> dict[str, Any]:
    """Validate + land any supported format in Bronze, write its audit row."""
    started = time.time()
    report = validate_any(data, file_name)
    if not report["ok"]:
        raise ValueError(report["error"])
    file_format = report["file_format"]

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
        "INSERT INTO " + METADATA_TABLE + " "
        "(ingested_at, project_name, file_name, volume_path, size_bytes, "
        "uploaded_by, status, notes, file_format) VALUES (current_timestamp(), "
        ":project, :file_name, :volume_path, :size_bytes, :uploaded_by, "
        "'success', 'multi-format bronze landing', :file_format)"
    )
    parameters = [
        _param("project", safe_name(project)),
        _param("file_name", safe_name(file_name)),
        _param("volume_path", volume_path),
        _param("size_bytes", len(data), "INT"),
        _param("uploaded_by", uploaded_by),
        _param("file_format", file_format),
    ]
    _run_sql(w, get_warehouse_id(w), statement, parameters)

    # v2 Phase 1: run-level ingestion audit (best-effort, never blocks landing)
    try:
        import registry as registry_layer

        registry_layer.log_ingestion_run(
            w,
            project,
            "file",
            file_name,
            "batch",
            "success",
            records=report.get("n_rows"),
            size_bytes=len(data),
            duration_s=round(time.time() - started, 3),
            notes={"volume_path": volume_path, "file_format": file_format},
        )
    except Exception:
        pass

    return {**report, "volume_path": volume_path, "uploaded_by": uploaded_by}


_BLOCKED_HOSTS = re.compile(
    r"^(localhost$|127\.|0\.|10\.|169\.254\.|192\.168\.|"
    r"172\.(1[6-9]|2\d|3[01])\.|\[?::1\]?$)"
)


# Curated quick-start sources: major finance, medical and open-data APIs.
# style must exactly match one of the app's "Send key as" options.
API_PRESETS = {
    "OpenAQ — global air quality (key required)": {
        "url": "https://api.openaq.org/v3/locations?limit=25",
        "style": "X-API-Key header (OpenAQ, PurpleAir…)",
        "key_required": True,
        "name_hint": "openaq_locations",
        "note": "v3 API; free key at explore.openaq.org. The old /v2/ endpoints are retired (HTTP 410).",
    },
    "Frankfurter — ECB exchange rates (finance, no key)": {
        "url": "https://api.frankfurter.app/latest?from=USD&to=EUR,GBP,INR",
        "style": "No key",
        "key_required": False,
        "name_hint": "fx_ecb_rates",
        "note": "European Central Bank daily reference rates.",
    },
    "ExchangeRate-API — live FX rates (finance, no key)": {
        "url": "https://open.er-api.com/v6/latest/USD",
        "style": "No key",
        "key_required": False,
        "name_hint": "fx_live_rates",
        "note": "Live mid-market rates for 160+ currencies.",
    },
    "Alpha Vantage — stocks & FX (finance, key required)": {
        "url": "https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol=IBM",
        "style": "Query param: apikey (Alpha Vantage…)",
        "key_required": True,
        "name_hint": "alphavantage_quote",
        "note": "Free key at alphavantage.co — the key travels in the apikey query param, never in the stored URL.",
    },
    "CoinGecko — crypto prices (finance, no key)": {
        "url": "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin,ethereum&vs_currencies=usd,inr",
        "style": "No key",
        "key_required": False,
        "name_hint": "crypto_prices",
        "note": "Simple spot prices; add ids/vs_currencies params as needed.",
    },
    "openFDA — drug adverse events (medical, no key)": {
        "url": "https://api.fda.gov/drug/event.json?limit=25",
        "style": "No key",
        "key_required": False,
        "name_hint": "openfda_drug_events",
        "note": "FDA FAERS adverse-event reports; try /drug/label.json or /food/enforcement.json too.",
    },
    "ClinicalTrials.gov — studies (medical, no key)": {
        "url": "https://clinicaltrials.gov/api/v2/studies?pageSize=25",
        "style": "No key",
        "key_required": False,
        "name_hint": "clinical_trials",
        "note": "Global registry of clinical studies; filter with query.term=…",
    },
    "RxNav — drug information (medical, no key)": {
        "url": "https://rxnav.nlm.nih.gov/REST/drugs.json?name=paracetamol",
        "style": "No key",
        "key_required": False,
        "name_hint": "rxnav_drugs",
        "note": "NIH RxNorm drug lookup; change the name= param.",
    },
    "WHO GHO — health indicators (medical, no key)": {
        "url": "https://ghoapi.azureedge.net/api/NCD_BMI_18C?$top=25",
        "style": "No key",
        "key_required": False,
        "name_hint": "who_gho",
        "note": "WHO Global Health Observatory; swap the indicator code (see ghoapi.azureedge.net).",
    },
    "JSONPlaceholder — demo data (no key)": {
        "url": "https://jsonplaceholder.typicode.com/users",
        "style": "No key",
        "key_required": False,
        "name_hint": "demo_users",
        "note": "Fake REST API — safe for testing the whole pipeline.",
    },
}


def _assert_public_host(url: str) -> str:
    """SSRF guard: only public http(s) targets, resolved to public IPs.

    Blocks non-http schemes, loopback/private/link-local/reserved hostnames
    (including .local/.internal) and any host whose DNS resolves to a
    non-global address — so internal services and cloud metadata endpoints
    cannot be reached even via a DNS alias.
    """
    import ipaddress
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("URL must start with http:// or https://.")
    host = (parsed.hostname or "").lower()
    if not host or _BLOCKED_HOSTS.match(host) or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError("Blocked host — only public API endpoints are allowed.")
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValueError("Cannot resolve host: " + str(exc)) from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise ValueError("Blocked host — resolves to a non-public address.")
    return url


def fetch_api_response(
    url: str,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Fetch a public HTTP(S) API response. Returns a report; never raises.

    Same 100 MB cap as uploads; JSON is parsed when possible so "System
    validates ... API responses" holds. Redirects are followed manually and
    every hop re-validated by the SSRF guard, so a redirect cannot be used
    to reach internal services.
    """
    report: dict[str, Any] = {
        "url": url, "ok": False, "error": None, "status_code": None,
        "content_type": None, "is_json": False, "data": None, "size_bytes": 0,
    }
    if not isinstance(url, str) or not url.strip():
        report["error"] = "API URL is required."
        return report
    try:
        import requests

        current_url = url.strip()
        resp = None
        for _hop in range(4):  # follow up to 3 redirects, re-validating each hop
            try:
                _assert_public_host(current_url)
            except ValueError as exc:
                report["error"] = str(exc)
                return report
            resp = requests.get(
                current_url,
                headers={**({"User-Agent": "DataPilotAI/1.0"}), **(headers or {})},
                params=params if _hop == 0 else None,
                timeout=timeout_s,
                stream=True,
                allow_redirects=False,
            )
            if resp.is_redirect or resp.is_permanent_redirect:
                location = resp.headers.get("location", "")
                if not location:
                    break
                from urllib.parse import urljoin

                current_url = urljoin(current_url, location)
                resp.close()
                resp = None
                continue
            break
        if resp is None:
            report["error"] = "Too many redirects."
            return report
        with resp:
            report["status_code"] = resp.status_code
            report["content_type"] = resp.headers.get("content-type", "")
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                total += len(chunk)
                if total > MAX_FILE_BYTES:
                    report["error"] = "Response exceeds the 100 MB cap."
                    return report
                chunks.append(chunk)
        data = b"".join(chunks)
        if report["status_code"] >= 400:
            report["error"] = (
                "API returned HTTP " + str(report["status_code"]) + "."
            )
            return report
        if not data:
            report["error"] = "API response is empty."
            return report
        # Webpage guard: the URL must be an API endpoint, not a site homepage.
        ctype = (report["content_type"] or "").lower()
        head = data[:512].lstrip().lower()
        if "text/html" in ctype or head.startswith(b"<!doctype html") or head.startswith(b"<html"):
            report["error"] = (
                "The endpoint returned a webpage (HTML), not API data. Use the "
                "API endpoint URL — usually it includes a version path such as "
                "/v3/... and returns JSON (e.g. https://api.openaq.org/v3/locations), "
                "not the site homepage."
            )
            return report
        report["data"] = data
        report["size_bytes"] = len(data)
        try:
            json.loads(data.decode("utf-8-sig"))
            report["is_json"] = True
        except (UnicodeDecodeError, json.JSONDecodeError):
            report["is_json"] = False
        report["ok"] = True
        return report
    except Exception as exc:  # noqa: BLE001 - network errors surface to the user
        report["error"] = type(exc).__name__ + ": " + str(exc)[:300]
        return report


def land_api_response(
    w: Any,
    project: str,
    source_name: str,
    url: str,
    data: bytes,
    uploaded_by: str | None = None,
) -> dict[str, Any]:
    """Land a raw API response in Bronze and write its audit row."""
    if not data:
        raise ValueError("Nothing to land — the API response is empty.")
    safe_source = safe_name(source_name or "response")
    if not safe_source.endswith(".json"):
        safe_source += ".json"
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    rel = f"{safe_name(project)}/{stamp}_api_{safe_source}"
    volume_path = f"{VOLUME_ROOT}/{rel}"
    w.files.upload(file_path=volume_path, contents=io.BytesIO(data), overwrite=True)

    if uploaded_by is None:
        try:
            uploaded_by = w.current_user.me().user_name
        except Exception:
            uploaded_by = "unknown"

    statement = (
        "INSERT INTO " + METADATA_TABLE + " "
        "(ingested_at, project_name, file_name, volume_path, size_bytes, "
        "uploaded_by, status, notes, file_format) VALUES (current_timestamp(), "
        ":project, :file_name, :volume_path, :size_bytes, :uploaded_by, "
        "'success', :notes, 'api')"
    )
    parameters = [
        _param("project", safe_name(project)),
        _param("file_name", "api_" + safe_source),
        _param("volume_path", volume_path),
        _param("size_bytes", len(data), "INT"),
        _param("uploaded_by", uploaded_by),
        _param("notes", (url or "")[:500]),
    ]
    _run_sql(w, get_warehouse_id(w), statement, parameters)

    # v2 Phase 1: run-level ingestion audit (best-effort, never blocks landing)
    try:
        import registry as registry_layer

        registry_layer.log_ingestion_run(
            w,
            project,
            "api",
            source_name,
            "api",
            "success",
            records=None,
            size_bytes=len(data),
            duration_s=None,
            notes={"volume_path": volume_path, "url": (url or "")[:200]},
        )
    except Exception:
        pass

    return {
        "volume_path": volume_path,
        "size_bytes": len(data),
        "file_format": "api",
        "uploaded_by": uploaded_by,
    }


def fetch_history(w: Any, project: str, limit: int = 20) -> list[dict[str, Any]]:
    """Return the most recent ingestion audit rows for a project."""
    statement = (
        "SELECT ingested_at, file_name, volume_path, size_bytes, "
        "uploaded_by, status, file_format FROM " + METADATA_TABLE + " "
        "WHERE project_name = :project "
        "ORDER BY ingested_at DESC LIMIT " + str(int(limit))
    )
    parameters = [_param("project", safe_name(project))]
    return _rows(_run_sql(w, get_warehouse_id(w), statement, parameters))
