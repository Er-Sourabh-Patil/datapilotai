"""DataPilot AI — Agentic Big Data Engineering & Analytics Platform.

Phase 1: Streamlit shell with home page and project navigation.
Phase 2: CSV upload, validation and Bronze landing in a Unity Catalog Volume.
Phase 3: PySpark Bronze → Silver transforms via a serverless job.
Phase 4: Silver data profiling with saved snapshots for cleaning suggestions.
Phase 5: typed JSON cleaning plans — build, validate and preview without writing data.
"""

import json
from typing import Any

import streamlit as st

import agents as ai_agents
import cleaning as cleaning_layer
import dashboards as dashboard_layer
import ingest as bronze
import profile as profiler
import registry as registry_layer
import relationships as relationship_layer
import silver as silver_layer

st.set_page_config(
    page_title="DataPilot AI",
    page_icon="🛩️",
    layout="wide",
)

# --- Navigation registry -------------------------------------------------
# label -> (icon, phase, render function name)
PAGES = {
    "Home": ("🏠", "1", "render_home"),
    "Projects": ("📁", "1", "render_projects"),
    "Ingest": ("📥", "2", "render_ingest"),
    "Datasets": ("🗂️", "2", "render_datasets"),
    "Relationships": ("🕸️", "3", "render_relationships"),
    "Transform": ("⚙️", "3", "render_transform"),
    "Profile": ("🔍", "4", "render_profile"),
    "Clean & Approve": ("🧹", "5", "render_clean"),
    "AI Agents": ("🤖", "7", "render_agents"),
    "Dashboards": ("📊", "9", "render_dashboards"),
    "Insights": ("💡", "10", "render_insights"),
}


@st.cache_resource
def get_client():
    """One shared Databricks SDK client per app process.

    Inside Databricks Apps the SDK authenticates automatically using the
    app's context, so no tokens or secrets appear in source code.
    """
    from databricks.sdk import WorkspaceClient

    return WorkspaceClient()


# --- Project state -------------------------------------------------------
def get_projects() -> list[str]:
    """Projects known to this session; persisted history comes from the
    ingestion_metadata table on the Ingest page."""
    if "projects" not in st.session_state:
        st.session_state.projects = []
    return st.session_state.projects


def sidebar() -> None:
    st.sidebar.title("🛩️ DataPilot AI")
    st.sidebar.caption("Agentic Big Data Engineering & Analytics")

    st.sidebar.divider()
    page_label = st.sidebar.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.session_state.page = page_label

    st.sidebar.divider()
    st.sidebar.subheader("Projects")
    projects = get_projects()
    # v2: pull registered projects from Unity Catalog (best-effort)
    try:
        w = get_client()
        for p in registry_layer.list_projects(w):
            if p["name"] not in projects:
                projects.append(p["name"])
    except Exception:
        pass  # registry unavailable -> fall back to session projects
    if projects:
        st.session_state.active_project = st.sidebar.selectbox(
            "Active project", projects
        )
    else:
        st.sidebar.info("No projects yet - create one on the Projects page.")

    st.sidebar.caption("Manage projects on the 📁 Projects page.")

    return page_label


# --- Pages ---------------------------------------------------------------
def render_home() -> None:
    st.title("🛩️ DataPilot AI")
    st.subheader("Upload → Transform → Profile → Clean → Analyze — with AI assistance")
    st.markdown(
        """
DataPilot AI is an agentic data engineering and analytics workspace built on
**Databricks Free Edition**: files land in **Unity Catalog Volumes** (Bronze),
are structured with **PySpark** into **Delta** tables (Silver), and are cleaned
under your explicit approval into analytics-ready **Gold** tables.
"""
    )

    project = st.session_state.get("active_project")
    if project:
        st.success(f"Active project: **{project}**")

    st.divider()
    st.markdown("### Roadmap")
    st.markdown(
        """
| Step | Phase | Status |
| --- | --- | --- |
| App shell & navigation | 1 | ✅ done |
| Upload to Bronze Volume | 2 | ✅ done |
| PySpark Bronze → Silver | 3 | ✅ done |
| Data profiling | 4 | ✅ done |
| Cleaning plans & preview | 5 | ✅ done |
| Approval & Gold publish | 6 | ✅ done |
| AI agents (schema + transform) | 7 | ✅ done |
| Multi-format + API ingestion | 8 | ✅ done |
| Manual dashboards (Plotly) | 9 | ✅ done |
| AI dashboards & insights | 10 | ✅ done |
| Hardening, docs, full E2E | 11 | ✅ done |
| v2: project workspace foundation | 12 | ✅ done |
| v2: multi-file ingestion | 13 | ✅ done |
| v2: relationships + explorer | 14 | ✅ done |
| v2: advanced Spark processing | 15 | ✅ done |
"""
    )

    st.divider()
    st.markdown("#### Architecture")
    st.code(
        "Streamlit UI  →  Unity Catalog Volumes (Bronze)  →  Delta Silver (PySpark)  "
        "→  approved Gold Delta  →  Plotly dashboards + insights",
        language="text",
    )


# --- Projects page (v2 Phase 1) ------------------------------------------
def render_projects() -> None:
    # Project workspace: registry + per-project asset counts + run history.
    st.title("📁 Projects")
    st.caption(
        "One project = one workspace: files, tables, cleaning history, "
        "dashboards and audit trail in one place."
    )
    w = get_client()

    with st.form("create_project_form", clear_on_submit=True):
        c1, c2 = st.columns([1, 2])
        name = c1.text_input("Project name", placeholder="lowercase_name")
        desc = c2.text_input("Description", placeholder="What is this project about?")
        if st.form_submit_button("Create project", type="primary"):
            if not name.strip():
                st.warning("Enter a project name.")
            else:
                try:
                    result = registry_layer.create_project(w, name, desc)
                    projects = get_projects()
                    if result["name"] not in projects:
                        projects.append(result["name"])
                    st.session_state.active_project = result["name"]
                    st.success("Created project: " + result["name"])
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    st.divider()
    st.subheader("Registered projects")

    try:
        registered = registry_layer.list_projects(w)
    except Exception as exc:
        st.error("Could not load projects: " + str(exc))
        registered = []

    if not registered:
        st.info("No registered projects yet - create one above.")

    for p in registered:
        pname = p["name"]
        counts = None
        try:
            counts = registry_layer.get_project_summary(w, pname)
        except Exception:
            counts = None
        is_active = st.session_state.get("active_project") == pname
        header = ("🎯 " if is_active else "") + pname
        with st.expander(header, expanded=is_active):
            m_left, m_right = st.columns(2)
            m_left.caption("Created: " + str(p.get("created_at")))
            m_left.caption(
                "Description: " + (p.get("description") or "-")
            )
            m_right.caption("Project id: " + str(p.get("project_id")))
            m_right.caption("Created by: " + str(p.get("created_by")))
            if counts:
                k1, k2, k3 = st.columns(3)
                k1.metric("Files landed", counts.get("files_landed", 0))
                k2.metric("Silver tables", counts.get("silver_tables", 0))
                k3.metric("Gold tables", counts.get("gold_tables", 0))
                k1.metric("Dashboards", counts.get("dashboards", 0))
                k2.metric("Publications", counts.get("publications", 0))
                k3.metric("Ingestion runs", counts.get("ingestion_runs", 0))
            else:
                st.caption("Asset counts unavailable for this project.")
            if st.button("Set as active project", key="setactive_" + pname):
                st.session_state.active_project = pname
                if pname not in get_projects():
                    get_projects().append(pname)
                st.rerun()
            try:
                runs = registry_layer.fetch_ingestion_runs(w, pname, limit=5)
            except Exception:
                runs = []
            if runs:
                st.caption("Recent ingestion runs")
                st.dataframe(runs, use_container_width=True, hide_index=True)
            else:
                st.caption("No ingestion runs recorded yet (new v2 audit trail).")

    try:
        legacy = registry_layer.legacy_project_names(w)
    except Exception:
        legacy = []
    if legacy:
        st.divider()
        st.subheader("Legacy projects (v1 data, not yet registered)")
        st.caption(
            "These projects have ingested data but no workspace entry. "
            "Register them to manage them here."
        )
        for lname in legacy:
            lc1, lc2 = st.columns([3, 1])
            lc1.write(lname)
            if lc2.button("Register", key="register_" + lname):
                try:
                    registry_layer.create_project(w, lname, "imported from v1")
                    if lname not in get_projects():
                        get_projects().append(lname)
                    st.success("Registered " + lname)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))


def render_ingest() -> None:
    st.title("📥 Ingest — land raw data in Bronze")
    project = st.session_state.get("active_project")
    if not project:
        st.warning("Create or select a project in the sidebar first.")
        return
    try:
        safe_project = bronze.safe_name(project)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.markdown(f"Active project: **{safe_project}**")
    st.caption(
        "Files and API responses are stored as original bytes in Unity Catalog "
        "volume `workspace.datapilotai.bronze_raw` — validated first, timestamped "
        "on landing, and never overwritten. Supported: CSV, TSV, TXT, Excel "
        "(.xlsx) and JSON / JSON Lines."
    )

    # v2 Phase 2: dataset groups - related files ingested as one unit.
    try:
        dsets = registry_layer.list_datasets(get_client(), project)
    except Exception:
        dsets = []
    ds_options = ["(single files - no dataset)"] + [d["dataset_name"] for d in dsets] + ["➕ New dataset…"]
    ds_label = st.selectbox("Dataset group", ds_options, key="ingest_dataset_select")
    if ds_label == "➕ New dataset…":
        with st.form("new_dataset_form", clear_on_submit=True):
            nd1, nd2 = st.columns(2)
            nd_name = nd1.text_input("Dataset name", placeholder="ecommerce_core")
            nd_desc = nd2.text_input("Description", placeholder="related e-commerce tables")
            if st.form_submit_button("Create dataset"):
                if not nd_name.strip():
                    st.warning("Enter a dataset name.")
                else:
                    try:
                        registry_layer.register_dataset(get_client(), project, nd_name, nd_desc)
                        st.session_state.ingest_dataset = nd_name.strip().lower()
                        st.success("Dataset created - reselect it in the list above.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
    elif ds_label == "(single files - no dataset)":
        st.session_state.ingest_dataset = None
    else:
        st.session_state.ingest_dataset = ds_label
        st.caption("Files landed now are registered into dataset: **" + ds_label + "**")
    st.session_state.ingest_auto_transform = st.checkbox(
        "Auto-run Silver transform after each landing (dataset mode)",
        value=False,
        help="Runs the PySpark Bronze to Silver job for each file right after it lands.",
    )

    uploads = st.file_uploader(
        "Files to ingest",
        type=["csv", "tsv", "txt", "xlsx", "xls", "json", "jsonl", "ndjson"],
        accept_multiple_files=True,
    )
    if not uploads:
        st.info("Choose one or more files — each is validated before anything is stored.")
    else:
        for upload in uploads:
            data = upload.getvalue()
            with st.expander(f"📄 {upload.name} ({len(data) / 1024:.1f} KB)", expanded=len(uploads) == 1):
                try:
                    fmt = bronze.detect_format(upload.name, data)
                except ValueError as exc:
                    st.error(str(exc))
                    continue
                report = bronze.validate_any(data, upload.name)
                if not report["ok"]:
                    st.error(f"Validation failed: {report['error']}")
                    continue
                st.success("Detected format: **" + fmt + "**")
                col1, col2, col3 = st.columns(3)
                col1.metric("Rows", f"{report.get('n_rows', 0):,}")
                col2.metric("Columns", report.get("n_columns", "—"))
                col3.metric("Size", f"{report['size_bytes'] / 1024:.1f} KB")
                if report.get("delimiter"):
                    st.caption("Delimiter " + repr(report["delimiter"]) + " · headers: "
                               + ", ".join(map(str, report.get("headers", []))))
                elif report.get("headers"):
                    st.caption("Headers: " + ", ".join(map(str, report["headers"])))
                if report.get("ragged_rows"):
                    st.warning(
                        "Some rows have a different column count (kept as-is in "
                        f"Bronze): lines {report['ragged_rows']}"
                    )
                if report.get("preview"):
                    with st.expander("Preview (first rows)"):
                        st.table(report["preview"])
                if st.button("Land in Bronze", key="land_" + upload.name,
                             type="primary", use_container_width=True):
                    with st.spinner("Uploading original bytes and writing audit row…"):
                        try:
                            result = bronze.ingest_file(
                                get_client(), project, upload.name, data
                            )
                        except Exception as exc:  # noqa: BLE001 - surface to user
                            st.error(f"Ingestion failed: {exc}")
                        else:
                            st.session_state["last_ingest"] = result
                            ds = st.session_state.get("ingest_dataset")
                            if ds:
                                try:
                                    registry_layer.register_file(
                                        get_client(), project, ds, upload.name,
                                        result["volume_path"],
                                        str(result.get("file_format") or "csv"),
                                        result.get("size_bytes") or len(data),
                                        status="landed",
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    st.warning(
                                        "Landed, but dataset registration failed: " + str(exc)
                                    )
                            if ds and st.session_state.get("ingest_auto_transform"):
                                with st.spinner("Silver transform for " + upload.name + "…"):
                                    try:
                                        tresult = silver_layer.run_silver_transform(
                                            get_client(), project, result["volume_path"],
                                            upload.name,
                                            file_format=str(result.get("file_format") or "csv"),
                                        )
                                        if tresult.get("state") == "SUCCESS":
                                            registry_layer.update_file_status(
                                                get_client(), project, ds, upload.name, "silver"
                                            )
                                            st.success(
                                                "Silver table ready: "
                                                + str(tresult.get("silver_table"))
                                            )
                                        else:
                                            st.error(
                                                "Transform ended with state "
                                                + str(tresult.get("state"))
                                            )
                                    except Exception as exc:  # noqa: BLE001
                                        st.error("Auto Silver transform failed: " + str(exc))
                            else:
                                st.rerun()

    last = st.session_state.get("last_ingest")
    if last:
        st.success("Stored in Bronze ✅ (" + str(last.get("file_format")) + ")")
        st.code(last["volume_path"], language="text")

    st.divider()
    st.subheader("API source ingestion")
    st.caption(
        "Fetch a public HTTP(S) API endpoint and land its raw response in Bronze "
        "as JSON. The response is validated (JSON parsed when possible) and the "
        "same 100 MB cap applies. Private/loopback hosts are blocked."
    )
    preset_names = ["Custom URL…"] + list(bronze.API_PRESETS)

    def _apply_preset() -> None:
        spec = bronze.API_PRESETS.get(st.session_state.get("api_preset_select") or "")
        if spec:
            st.session_state["api_url_widget"] = spec["url"]
            st.session_state["auth_style_widget"] = spec["style"]
            st.session_state["api_source_name_widget"] = spec["name_hint"]

    preset = st.selectbox(
        "Quick-start: pick a well-known API (finance, medical, open data…)",
        preset_names,
        key="api_preset_select",
        on_change=_apply_preset,
    )
    spec = bronze.API_PRESETS.get(preset or "")
    if spec:
        st.caption("ℹ️ " + spec["note"])

    with st.form("api_ingest_form"):
        api_url = st.text_input(
            "API URL (must be the endpoint that returns JSON — not the site homepage)",
            key="api_url_widget",
        )
        col_k, col_s = st.columns([3, 2])
        api_key = col_k.text_input(
            "API key (optional — masked, never stored or logged)",
            type="password",
            help="Sent only on the fetch request. It is not written "
            "to Bronze metadata, notes, or any audit table.",
        )
        auth_style = col_s.selectbox(
            "Send key as",
            ["No key",
             "X-API-Key header (OpenAQ, PurpleAir…)",
             "Authorization: Bearer",
             "Authorization: ApiKey",
             "x-api-key header (lowercase)",
             "Query param: apikey (Alpha Vantage…)"],
            key="auth_style_widget",
        )
        col_h, col_p = st.columns(2)
        api_headers = col_h.text_area(
            "Extra headers (optional JSON, e.g. {\"Accept\": \"application/json\"})",
            height=80,
        )
        api_params = col_p.text_area(
            "Query params (optional JSON, e.g. {\"page\": \"1\"})",
            height=80,
        )
        api_name = st.text_input(
            "Source name (used for the Bronze file name)",
            key="api_source_name_widget",
        )
        submitted = st.form_submit_button("Fetch & land in Bronze", type="primary")
    if submitted:
        extra_headers = None
        params = None
        parse_error = None
        if api_headers.strip():
            try:
                extra_headers = json.loads(api_headers)
                if not isinstance(extra_headers, dict):
                    parse_error = "Extra headers must be a JSON object."
            except json.JSONDecodeError as exc:
                parse_error = "Extra headers are not valid JSON: " + str(exc)
        if not parse_error and api_params.strip():
            try:
                params = json.loads(api_params)
                if not isinstance(params, dict):
                    parse_error = "Query params must be a JSON object."
            except json.JSONDecodeError as exc:
                parse_error = "Query params are not valid JSON: " + str(exc)
        headers = dict(extra_headers) if extra_headers else {}
        key = api_key.strip()
        if not parse_error and key:
            if auth_style.startswith("X-API-Key"):
                headers["X-API-Key"] = key
            elif auth_style.startswith("x-api-key"):
                headers["x-api-key"] = key
            elif auth_style.endswith("Bearer"):
                headers["Authorization"] = "Bearer " + key
            elif auth_style.startswith("Authorization: ApiKey"):
                headers["Authorization"] = "ApiKey " + key
            elif auth_style.startswith("Query param:"):
                qname = auth_style.split(":", 1)[1].strip().split(" ")[0]
                params = {**(params or {}), qname: key}
        headers = headers or None
        needs_key = bool(spec and spec.get("key_required"))
        if parse_error:
            st.error(parse_error)
        elif needs_key and not key:
            st.error(
                "This API requires an API key — paste it above. See the preset "
                "note for where to get a free key."
            )
        else:
            with st.spinner("Fetching the API response…"):
                fetched = bronze.fetch_api_response(api_url, headers, params)
            if not fetched["ok"]:
                st.error("API fetch failed: " + str(fetched["error"]))
            else:
                kind = "JSON" if fetched["is_json"] else fetched.get("content_type") or "raw"
                st.info(
                    "Fetched HTTP " + str(fetched["status_code"]) + " · " + str(kind)
                    + " · " + f"{fetched['size_bytes'] / 1024:.1f} KB"
                )
                if not fetched["is_json"]:
                    st.warning(
                        "Response is not JSON — it will still be stored in Bronze, "
                        "but the Silver transform expects JSON."
                    )
                with st.spinner("Landing the raw response in Bronze…"):
                    try:
                        landed = bronze.land_api_response(
                            get_client(), project, api_name, api_url, fetched["data"]
                        )
                    except Exception as exc:  # noqa: BLE001 - surface to user
                        st.error(f"Landing failed: {exc}")
                    else:
                        st.session_state["last_ingest"] = landed
                        st.rerun()

    st.divider()
    st.subheader("Recent ingestions for this project")
    try:
        history = bronze.fetch_history(get_client(), project)
    except Exception as exc:  # noqa: BLE001 - history is non-critical
        st.warning(f"Could not load ingestion history: {exc}")
        return
    if history:
        st.dataframe(history, use_container_width=True, hide_index=True)
    else:
        st.info("No ingestions recorded for this project yet.")


# --- Datasets page (v2 Phase 2) -------------------------------------------
def render_datasets() -> None:
    st.title("🗂️ Datasets")
    st.caption(
        "Dataset groups: related files ingested and transformed together. "
        "Each file keeps its own Silver Delta table; relationships are discovered in a later phase."
    )
    project = st.session_state.get("active_project")
    if not project:
        st.warning("Create or select a project in the sidebar first.")
        return
    w = get_client()
    try:
        dsets = registry_layer.list_datasets(w, project)
    except Exception as exc:
        st.error("Could not load datasets: " + str(exc))
        return
    if not dsets:
        st.info(
            "No datasets yet. Go to Ingest, choose New dataset in the Dataset group "
            "box, and upload related files into it."
        )
    for d in dsets:
        name = d["dataset_name"]
        try:
            summary = registry_layer.dataset_summary(w, project, name)
            files = registry_layer.list_dataset_files(w, project, name)
        except Exception:
            summary = None
            files = []
        with st.expander("🗂️ " + name + " - " + str(len(files)) + " file(s)"):
            st.caption("Description: " + (d.get("description") or "-"))
            if summary:
                sc1, sc2, sc3 = st.columns(3)
                sc1.metric("Files", summary["files"])
                sc2.metric("Total size", str(round(summary["total_bytes"] / 1024.0, 1)) + " KB")
                sc3.metric("Silver-ready", summary["statuses"].get("silver", 0))
            rows = []
            for f in files:
                try:
                    stab = silver_layer.derive_silver_table(project, f["file_name"])
                except ValueError:
                    stab = None
                count = registry_layer.table_row_count(w, stab) if stab else None
                rows.append(
                    {
                        "file": f["file_name"],
                        "format": f.get("file_format"),
                        "status": f.get("status"),
                        "silver_table": stab or "-",
                        "rows": count,
                    }
                )
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.caption("No files registered in this dataset yet.")


# --- Relationships page (v2 Phase 3) --------------------------------------
def render_relationships() -> None:
    st.title("🕸️ Relationship Explorer")
    st.caption(
        "Value-validated relationship discovery for dataset groups. Candidates "
        "are computed from real data (uniqueness, value overlap, join row counts); "
        "you approve or reject each one. The AI explains entities - it never decides relationships."
    )
    project = st.session_state.get("active_project")
    if not project:
        st.warning("Create or select a project in the sidebar first.")
        return
    w = get_client()
    try:
        dsets = registry_layer.list_datasets(w, project)
    except Exception as exc:  # noqa: BLE001 - surface to user
        st.error("Could not load datasets: " + str(exc))
        return
    if not dsets:
        st.info("No datasets yet - create one on the Ingest page and transform it first.")
        return
    dsel = st.selectbox("Dataset", [d["dataset_name"] for d in dsets])

    if st.button("Discover relationships", type="primary"):
        with st.spinner("Analyzing schemas, keys and value overlaps with SQL…"):
            try:
                st.session_state.rel_discovery = relationship_layer.discover_relationships(
                    w, project, dsel
                )
                st.session_state.rel_dataset = dsel
                st.session_state.pop("rel_explain", None)
            except Exception as exc:  # noqa: BLE001 - surface to user
                st.error("Discovery failed: " + str(exc))

    discovery = (
        st.session_state.get("rel_discovery")
        if st.session_state.get("rel_dataset") == dsel
        else None
    )
    if discovery is None:
        st.info("Run discovery to analyze this dataset (it needs Silver tables).")
        return

    try:
        saved = relationship_layer.list_relationships(w, project, dsel)
    except Exception:
        saved = []
    saved_status = {}
    for r in saved:
        key = (r["left_table"], r["left_column"], r["right_table"], r["right_column"])
        saved_status[key] = r["status"]

    st.divider()
    st.subheader("Tables and primary-key candidates")
    for t in discovery["tables"]:
        short = t["table"].split(".")[-1]
        pk_text = ", ".join(t["pks"]) if t["pks"] else "none detected"
        with st.expander(short + " — " + str(t["rows"]) + " rows | PK: " + pk_text):
            st.dataframe(t["columns"], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Candidate relationships (value-validated)")
    st.caption("Sorted by confidence. Join risk flags pairs that multiply rows when joined.")
    if not discovery["candidates"]:
        st.info("No value-validated candidates found for this dataset.")
    for idx, c in enumerate(discovery["candidates"]):
        la = c["left_table"].split(".")[-1] + "." + c["left_column"]
        rb = c["right_table"].split(".")[-1] + "." + c["right_column"]
        key = (c["left_table"], c["left_column"], c["right_table"], c["right_column"])
        state = saved_status.get(key)
        badge = ""
        if state == "approved":
            badge = " | ✅ approved"
        elif state == "rejected":
            badge = " | 🚫 rejected"
        title = (
            la + "  " + c["cardinality"] + "  " + rb
            + "  (confidence " + str(int(round(c["confidence"] * 100))) + "%)" + badge
        )
        with st.expander(title):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Confidence", str(int(round(c["confidence"] * 100))) + "%")
            m2.metric("Distinct overlap", str(c["overlap"]))
            m3.metric("Join row count", str(c["join_rows"]))
            m4.metric("Row growth", str(round(c["growth_factor"], 2)) + "x")
            if c["join_risk"]:
                st.warning(
                    "Join risk: joining these tables multiplies rows ("
                    + str(round(c["growth_factor"], 2)) + "x). Check the cardinality before analytics."
                )
            st.caption(
                "Orphan values - left: " + str(c["orphans_left"])
                + ", right: " + str(c["orphans_right"])
                + " | overlap ratio: " + str(c["overlap_ratio"])
            )
            b1, b2 = st.columns(2)
            if b1.button("Approve", key="rel_ok_" + str(idx), type="primary",
                         disabled=(state == "approved")):
                try:
                    relationship_layer.set_relationship_status(w, project, dsel, c, "approved")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error("Could not save: " + str(exc))
            if b2.button("Reject", key="rel_no_" + str(idx),
                         disabled=(state == "rejected")):
                try:
                    relationship_layer.set_relationship_status(w, project, dsel, c, "rejected")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error("Could not save: " + str(exc))

    approved = [r for r in saved if r["status"] == "approved"]
    st.divider()
    st.subheader("Approved relationship graph")
    if not approved:
        st.caption("No approved relationships yet - approve candidates above to build the graph.")
    else:
        for r in approved:
            la = r["left_table"].split(".")[-1] + "." + r["left_column"]
            rb = r["right_table"].split(".")[-1] + "." + r["right_column"]
            st.markdown("- `" + la + "` — **" + r["cardinality"] + "** → `" + rb + "`")

    st.divider()
    st.subheader("Dataset understanding (AI)")
    st.caption("Entity meanings and a dataset summary, grounded in the real schema facts above.")
    if st.button("Explain this dataset"):
        with st.spinner("Asking the model to describe the entities (grounded in real schema)…"):
            try:
                st.session_state.rel_explain = relationship_layer.explain_dataset(w, discovery)
            except Exception as exc:  # noqa: BLE001 - surface to user
                st.error("Explanation failed: " + str(exc))
    explain = st.session_state.get("rel_explain")
    if explain:
        st.markdown(explain["summary"])
        if explain["entities"]:
            st.dataframe(explain["entities"], use_container_width=True, hide_index=True)


def render_transform() -> None:
    st.title("⚙️ Transform — Bronze → Silver (PySpark)")
    project = st.session_state.get("active_project")
    if not project:
        st.warning("Create or select a project in the sidebar first.")
        return
    st.markdown(f"Active project: **{bronze.safe_name(project)}**")
    st.caption(
        "PySpark runs on a serverless job: the app triggers it, waits for "
        "completion, and the Silver Delta table appears in Unity Catalog. "
        "Silver applies schema + standardized column names; nulls and "
        "duplicates are handled later, in the cleaning phase."
    )
    mode_label = st.selectbox(
        "Processing mode (v2)",
        [
            "batch — full rebuild from this file",
            "incremental — append only never-processed Bronze files (idempotent)",
            "streaming — Auto Loader + checkpoint (csv/tsv/json/jsonl/txt)",
        ],
        help="batch rebuilds Silver from the one Bronze file; incremental appends "
        "new landings of the same file and skips already-processed ones; "
        "streaming processes the whole project directory for this file name "
        "with a checkpoint, so reprocessed files are never read twice.",
    )
    mode = mode_label.split(" ", 1)[0]

    try:
        history = bronze.fetch_history(get_client(), project)
    except Exception as exc:  # noqa: BLE001 - surface to user
        st.warning(f"Could not load Bronze files: {exc}")
        return
    if not history:
        st.info("No Bronze files for this project yet — upload one on the Ingest page first.")
        return

    choices = {
        f"{h['file_name']} — ingested {h['ingested_at']}": h for h in history
    }
    label = st.selectbox("Bronze file to transform", list(choices))
    chosen = choices[label]

    try:
        silver_table = silver_layer.derive_silver_table(project, chosen["file_name"])
    except ValueError as exc:
        st.error(f"Cannot derive a Silver table name: {exc}")
        return

    col1, col2 = st.columns(2)
    col1.markdown("**Bronze source (original, read-only)**")
    col1.code(chosen["volume_path"], language="text")
    col2.markdown("**Silver Delta table to build**")
    col2.code(silver_table, language="text")

    if st.button("Run PySpark transform", type="primary", use_container_width=True):
        with st.spinner("Running the PySpark job on serverless compute…"):
            try:
                result = silver_layer.run_silver_transform(
                    get_client(), project, chosen["volume_path"], chosen["file_name"],
                    file_format=chosen.get("file_format") or "csv",
                    mode=mode,
                )
            except Exception as exc:  # noqa: BLE001 - surface to user
                st.error(f"Could not run the transform job: {exc}")
            else:
                if result["state"] == "SUCCESS":
                    st.session_state["last_transform"] = result
                    st.rerun()
                else:
                    st.error(
                        f"Transform run ended with state {result['state']}. "
                        f"{result['message']}"
                    )

    last = st.session_state.get("last_transform")
    if last:
        st.success(f"Last transform ✅ `{last['silver_table']}`")

    st.divider()
    st.subheader("Transform a whole dataset (v2)")
    try:
        dsets = registry_layer.list_datasets(get_client(), project)
    except Exception:
        dsets = []
    if not dsets:
        st.info("No dataset groups yet - create one on the Ingest page.")
    else:
        dsel = st.selectbox("Dataset to transform", [d["dataset_name"] for d in dsets])
        try:
            dfiles = registry_layer.list_dataset_files(get_client(), project, dsel)
        except Exception:
            dfiles = []
        if not dfiles:
            st.info("No files registered in this dataset yet - land files into it on the Ingest page.")
        else:
            pending = []
            for f in dfiles:
                try:
                    stab = silver_layer.derive_silver_table(project, f["file_name"])
                except ValueError:
                    stab = None
                pending.append((f, stab))
            st.caption(str(len(pending)) + " file(s) in dataset " + dsel + ". Files transform sequentially - one serverless job each.")
            prog = st.progress(0.0, text="Ready to transform " + dsel)
            if st.button("Transform all files", type="primary"):
                done = 0
                results = []
                for f, stab in pending:
                    prog.progress(
                        done / len(pending) if pending else 1.0,
                        text="Transforming " + str(f["file_name"]),
                    )
                    try:
                        if not stab:
                            results.append([f["file_name"], "skipped", "no silver table name"])
                            continue
                        r = silver_layer.run_silver_transform(
                            get_client(), project, f["volume_path"], f["file_name"],
                            file_format=str(f.get("file_format") or "csv"),
                            mode=mode,
                        )
                        if r.get("state") == "SUCCESS":
                            registry_layer.update_file_status(
                                get_client(), project, dsel, f["file_name"], "silver"
                            )
                            results.append([f["file_name"], "SUCCESS", r.get("silver_table", stab)])
                        else:
                            results.append([f["file_name"], str(r.get("state")), str(r.get("message", ""))])
                    except Exception as exc:  # noqa: BLE001 - keep processing the rest
                        results.append([f["file_name"], "failed", str(exc)])
                    done += 1
                    prog.progress(done / len(pending), text=str(done) + " / " + str(len(pending)) + " done")
                ok = sum(1 for x in results if x[1] == "SUCCESS")
                if results and ok == len(results):
                    st.success("All " + str(ok) + " files transformed to Silver.")
                else:
                    st.warning(str(ok) + " of " + str(len(results)) + " succeeded - details:")
                st.dataframe(
                    [{"file": a, "status": b, "detail": c} for a, b, c in results],
                    use_container_width=True,
                    hide_index=True,
                )

    st.divider()
    st.subheader("Recent processing runs (measured metrics)")
    st.caption("All numbers are measured by the PySpark job (Spark counts, file sizes, Delta history) — never estimated.")
    try:
        mrows = silver_layer.list_processing_metrics(get_client(), project)
    except Exception as exc:  # noqa: BLE001 - non-critical
        st.warning(f"Could not load processing metrics: {exc}")
        return
    if mrows:
        st.dataframe(mrows, use_container_width=True, hide_index=True)
    else:
        st.info("No processing runs recorded yet — run a transform above.")

    st.divider()
    st.subheader("Silver tables for this project")
    try:
        tables = silver_layer.list_silver_tables(get_client(), project)
    except Exception as exc:  # noqa: BLE001 - non-critical
        st.warning(f"Could not load Silver tables: {exc}")
        return
    if tables:
        st.dataframe(tables, use_container_width=True, hide_index=True)
    else:
        st.info("No Silver tables yet — run the transform above.")


def render_profile() -> None:
    st.title("🔍 Profile — Silver data quality at a glance")
    project = st.session_state.get("active_project")
    if not project:
        st.warning("Create or select a project in the sidebar first.")
        return
    st.markdown(f"Active project: **{bronze.safe_name(project)}**")
    st.caption(
        "Profiling runs on the SQL warehouse: row counts, nulls, distincts, "
        "min/max, mean for numeric columns and top values for text columns. "
        "Each profile is saved as a snapshot that Phase 5 cleaning suggestions "
        "will build on."
    )

    try:
        tables = silver_layer.list_silver_tables(get_client(), project)
    except Exception as exc:  # noqa: BLE001 - surface to user
        st.warning(f"Could not load Silver tables: {exc}")
        return
    if not tables:
        st.info("No Silver tables yet — run a transform on the Transform page first.")
        return

    latest: dict[str, dict] = {}
    for row in tables:  # newest first; keep the latest per table
        latest.setdefault(row["silver_table"], row)
    table_name = st.selectbox("Silver table to profile", list(latest))

    if st.button("Profile this table", type="primary", use_container_width=True):
        try:
            with st.spinner("Computing column statistics…"):
                result = profiler.profile_table(get_client(), table_name)
                profiler.save_profile(get_client(), table_name, result)
        except Exception as exc:  # noqa: BLE001 - surface to user
            st.error(f"Profiling failed: {exc}")
        else:
            st.session_state["last_profile"] = result
            st.rerun()

    last = st.session_state.get("last_profile")
    if last and last.get("table") == table_name:
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", f"{last['n_rows']:,}")
        col2.metric("Columns", last["n_columns"])
        flagged = sum(1 for c in last["columns"] if c["nulls"] > 0)
        col3.metric("Columns with nulls", flagged)

        st.subheader("Column statistics")
        stats = [
            {
                "column": c["name"],
                "type": c["type"],
                "non-null": c["non_null"],
                "nulls": c["nulls"],
                "null %": c["null_pct"],
                "distinct": c["distinct"],
                "min": c["min"],
                "max": c["max"],
                "mean": c.get("mean"),
            }
            for c in last["columns"]
        ]
        st.dataframe(stats, use_container_width=True, hide_index=True)

        text_cols = [c for c in last["columns"] if "top_values" in c]
        if text_cols:
            st.subheader("Top values (text columns)")
            for c in text_cols:
                with st.expander(f"{c['name']} — {c['distinct']} distinct"):
                    st.table(c["top_values"])

    st.divider()
    st.subheader("Saved profile snapshots")
    try:
        snapshots = profiler.fetch_profiles(get_client(), table_name)
    except Exception as exc:  # noqa: BLE001 - non-critical
        st.warning(f"Could not load snapshots: {exc}")
        return
    if snapshots:
        st.dataframe(snapshots, use_container_width=True, hide_index=True)
    else:
        st.info("No snapshot yet for this table — run the profile above.")


def render_clean() -> None:
    st.title("🧹 Clean & Approve — build a typed cleaning plan")
    project = st.session_state.get("active_project")
    if not project:
        st.warning("Create or select a project in the sidebar first.")
        return
    project = bronze.safe_name(project)
    st.markdown(f"Active project: **{project}**")
    st.caption(
        "Build a cleaning plan as a validated JSON document. Previewing runs "
        "the plan in the serverless cleaner job WITHOUT writing any data — it "
        "only reports row counts per operation. Approval and Gold publish "
        "follow in Phase 6."
    )

    try:
        tables = silver_layer.list_silver_tables(get_client(), project)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not load Silver tables: {exc}")
        return
    if not tables:
        st.info("No Silver tables yet — run a transform first.")
        return
    latest: dict[str, dict] = {}
    for row in tables:
        latest.setdefault(row["silver_table"], row)
    table_name = st.selectbox("Silver table to clean", list(latest))

    # current columns come from the latest profile, else from the table itself
    profile_data = None
    try:
        profile_data = profiler.fetch_latest_profile(get_client(), table_name)
    except Exception:  # noqa: BLE001 - profiling is optional for planning
        pass
    if profile_data:
        columns = [c["name"] for c in profile_data["columns"]]
    else:
        try:
            columns = [c["name"] for c in profiler.describe_table(get_client(), table_name)]
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not read columns: {exc}")
            return

    ops: list[dict] = st.session_state.get("clean_ops", [])
    if st.session_state.get("clean_table") != table_name:
        ops = []
        st.session_state["clean_table"] = table_name
        st.session_state["clean_ops"] = ops

    # --- suggestions from the profile -----------------------------------
    if profile_data:
        suggestions = cleaning_layer.suggest_operations(profile_data)
        if suggestions:
            st.subheader("Suggestions from your profile")
            st.dataframe(
                [{"operation": s["op"], "columns": ", ".join(s["columns"]), "why": s["reason"]}
                 for s in suggestions],
                use_container_width=True, hide_index=True,
            )
            if st.button("Add all suggestions", use_container_width=True):
                existing = [tuple(sorted(o.items())) for o in ops]
                for s in suggestions:
                    entry = {k: v for k, v in s.items() if k != "reason"}
                    if tuple(sorted(entry.items())) not in existing:
                        ops.append(entry)
                st.session_state["clean_ops"] = ops
                st.rerun()

    # --- operation editor -------------------------------------------------
    st.subheader("Operations")
    with st.form("add_op_form", border=True):
        kind = st.selectbox("Operation", list(cleaning_layer.OP_LABELS),
                           format_func=lambda k: cleaning_layer.OP_LABELS[k])
        new_op: dict = {"op": kind}
        if kind in ("drop_nulls", "trim_strings", "drop_columns"):
            new_op["columns"] = st.multiselect("Columns", columns)
        elif kind == "drop_duplicates":
            chosen = st.multiselect("Columns (empty = all columns)", columns)
            if chosen:
                new_op["columns"] = chosen
        elif kind == "cast_column":
            new_op["column"] = st.selectbox("Column", columns)
            new_op["to_type"] = st.selectbox("New type", sorted(cleaning_layer.CAST_TYPES))
        elif kind == "rename_column":
            new_op["from"] = st.selectbox("Column", columns)
            new_op["to"] = st.text_input("New name (lowercase snake_case)")
        elif kind == "fill_nulls":
            new_op["column"] = st.selectbox("Column", columns)
            new_op["value"] = st.text_input("Fill value (text)")
        if st.form_submit_button("Add operation", type="primary"):
            ops.append(new_op)
            st.session_state["clean_ops"] = ops
            st.rerun()

    for i, op in enumerate(ops):
        if op["op"] == "custom_code":
            summary = "custom PySpark code (" + str(len(op.get("code") or "")) + " chars)"
        else:
            summary = "`" + json.dumps({k: v for k, v in op.items() if k != "op"}) + "`"
        col_a, col_b = st.columns([6, 1])
        col_a.markdown(f"**{i + 1}. {cleaning_layer.OP_LABELS[op['op']]}** — {summary}")
        if col_b.button("✕", key="rm" + str(i)):
            ops.pop(i)
            st.session_state["clean_ops"] = ops
            st.rerun()

    # --- custom transformation editor (runs on the Databricks cleaner job) -
    st.subheader("Custom transformation (PySpark)")
    st.caption("Write a transform(df) function — df is a PySpark DataFrame; it runs on the Databricks cleaner job when you preview or execute.")
    custom_code = st.text_area(
        "Custom PySpark code",
        value=st.session_state.get("custom_code_text") or cleaning_layer.CUSTOM_CODE_TEMPLATE,
        height=220,
        key="custom_code_text",
    )
    if st.button("Add custom transformation to plan", use_container_width=True):
        code_errors = cleaning_layer.validate_custom_code(custom_code)
        if code_errors:
            st.error("Custom code invalid: " + " | ".join(code_errors))
        else:
            ops.append({"op": "custom_code", "code": custom_code})
            st.session_state["clean_ops"] = ops
            st.rerun()

    plan = cleaning_layer.new_plan(project, table_name, ops)
    st.caption("Plan JSON")
    st.code(json.dumps(plan, indent=2), language="json")

    # --- validate + preview ----------------------------------------------
    col1, col2 = st.columns(2)
    if col1.button("Validate & preview", type="primary", use_container_width=True):
        errors = cleaning_layer.validate_plan(plan, columns)
        if errors:
            st.session_state["clean_preview"] = None
            st.error("Plan invalid: " + " | ".join(errors))
        else:
            try:
                with st.spinner("Running preview job (no data is written)…"):
                    result = cleaning_layer.run_cleaner(get_client(), plan, "preview")
            except Exception as exc:  # noqa: BLE001
                st.session_state["clean_preview"] = None
                st.error(f"Preview failed: {exc}")
            else:
                st.session_state["clean_preview_plan"] = json.dumps(plan, sort_keys=True)
                st.session_state["clean_preview"] = result
                st.rerun()
    if col2.button("Save plan as draft", use_container_width=True):
        errors = cleaning_layer.validate_plan(plan, columns)
        if errors:
            st.error("Plan invalid: " + " | ".join(errors))
        else:
            try:
                plan_id = cleaning_layer.save_plan(get_client(), plan)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not save plan: {exc}")
            else:
                st.success(f"Draft saved: {plan_id}")

    preview = st.session_state.get("clean_preview")
    if preview:
        if preview.get("state") != "SUCCESS":
            st.error("Preview job failed: " + str(preview.get("message")))
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows before", f"{preview['before_rows']:,}")
            c2.metric("Rows after", f"{preview['after_rows']:,}")
            c3.metric("Rows changed", f"{preview['before_rows'] - preview['after_rows']:,}")
            if preview.get("ops"):
                st.dataframe(
                    [{"operation": e["op"]["op"], "detail": json.dumps(
                        {k: v for k, v in e["op"].items() if k != "op"}),
                      "rows before": e["rows_in"], "rows after": e["rows_out"]}
                     for e in preview["ops"]],
                    use_container_width=True, hide_index=True,
                )
            diff = preview.get("diff")
            if diff:
                st.subheader("Preview diff")
                removed_n = diff.get("removed_count") or 0
                added_n = diff.get("added_count") or 0
                st.markdown(
                    "🔴 **− " + str(removed_n) + " rows removed**  "
                    "  🟢 **+ " + str(added_n) + " rows added**"
                )
                schema_diff = diff.get("schema_diff") or {}
                schema_rows = (
                    [{"change": "− removed", "column": c, "detail": ""} for c in schema_diff.get("removed_columns", [])]
                    + [{"change": "+ added", "column": c, "detail": ""} for c in schema_diff.get("added_columns", [])]
                    + [{"change": "~ type changed", "column": t["column"], "detail": t["from"] + " → " + t["to"]}
                       for t in schema_diff.get("type_changed", [])]
                )
                if schema_rows:
                    st.caption("Schema changes")
                    st.dataframe(schema_rows, use_container_width=True, hide_index=True)
                removed_sample = diff.get("removed_sample") or []
                added_sample = diff.get("added_sample") or []
                if removed_sample:
                    with st.expander("− Removed rows (" + str(len(removed_sample)) + " shown)", expanded=False):
                        st.dataframe(removed_sample, use_container_width=True)
                if added_sample:
                    with st.expander("+ Added rows (" + str(len(added_sample)) + " shown)", expanded=False):
                        st.dataframe(added_sample, use_container_width=True)
                if not removed_sample and not added_sample and removed_n == 0 and added_n == 0:
                    st.success("No row-level changes on common columns.")
            st.info("Nothing was written — approve below to publish the Gold table.")
            # --- approval: publish to Gold (explicit user approval required) ---
            st.subheader("Approve & publish to Gold")
            if st.session_state.get("clean_preview_plan") != json.dumps(plan, sort_keys=True):
                st.warning("The plan changed since this preview — run Validate & preview again before approving.")
            else:
                st.caption(
                    "Publishes `" + plan["silver_table"] + "` → `" + plan["gold_table"]
                    + "` (overwrites that Gold table if it exists). This is the only step that writes data."
                )
                approved = st.checkbox(
                    "I approve publishing this cleaned result as the Gold table `" + plan["gold_table"] + "`"
                )
                if st.button("Approve & publish to Gold", type="primary", use_container_width=True,
                             disabled=not approved):
                    try:
                        with st.spinner("Running execute job (writes the Gold table)…"):
                            pub = cleaning_layer.run_cleaner(get_client(), plan, "execute")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Publish failed: {exc}")
                    else:
                        if pub.get("state") == "SUCCESS" and pub.get("status") == "executed":
                            try:
                                cleaning_layer.save_publication(get_client(), project, plan, pub)
                            except Exception as exc:  # noqa: BLE001
                                st.warning(
                                    "Gold published, but the audit row could not be saved: " + str(exc)
                                    + " (the app service principal needs MODIFY on gold_publications)"
                                )
                            else:
                                st.success("✅ Gold published: `" + plan["gold_table"] + "` ("
                                           + f"{pub['after_rows']:,}" + " rows)")
                        else:
                            st.error("Publish job failed: " + str(pub.get("message")))

    st.divider()
    st.subheader("Saved cleaning plans")
    try:
        plans = cleaning_layer.fetch_plans(get_client(), project)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not load plans: {exc}")
        return
    if plans:
        st.dataframe(plans, use_container_width=True, hide_index=True)
    else:
        st.info("No saved plans yet for this project.")

    st.divider()
    st.subheader("Published Gold tables")
    try:
        pubs = cleaning_layer.fetch_publications(get_client(), project)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not load publications: {exc}")
        return
    if pubs:
        st.dataframe(pubs, use_container_width=True, hide_index=True)
    else:
        st.info("No Gold tables published yet for this project.")


def render_agents() -> None:
    st.title("🤖 AI Agents — suggestions you approve")
    project = st.session_state.get("active_project")
    if not project:
        st.warning("Create or select a project in the sidebar first.")
        return
    project = bronze.safe_name(project)
    st.markdown(f"Active project: **{project}**")
    st.caption(
        "The agents read this table's profile and ask the " + ai_agents.AGENT_ENDPOINT
        + " model serving endpoint for typed cleaning operations. Every suggestion is "
        "re-validated against the same strict plan rules as manual operations — "
        "AI only suggests, you decide. Added suggestions land in Clean & Approve."
    )

    try:
        tables = silver_layer.list_silver_tables(get_client(), project)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not load Silver tables: {exc}")
        return
    if not tables:
        st.info("No Silver tables yet — run a transform first.")
        return
    latest: dict[str, dict] = {}
    for row in tables:
        latest.setdefault(row["silver_table"], row)
    table_name = st.selectbox("Silver table to review", list(latest))

    profile_data = None
    try:
        profile_data = profiler.fetch_latest_profile(get_client(), table_name)
    except Exception:  # noqa: BLE001
        pass
    if profile_data:
        columns = [c["name"] for c in profile_data["columns"]]
        st.caption("Using the latest profile snapshot (" + str(profile_data.get("n_rows", "?"))
                   + " rows, " + str(len(columns)) + " columns).")
    else:
        st.warning("No profile snapshot yet — agents will work from the schema only. Run the Profile page for richer suggestions.")
        try:
            described = profiler.describe_table(get_client(), table_name)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not read columns: {exc}")
            return
        columns = [c["name"] for c in described]
        profile_data = {"n_rows": None, "n_columns": len(columns), "columns": described}

    if "agent_results" not in st.session_state:
        st.session_state["agent_results"] = {}
    results = st.session_state["agent_results"]
    if results.get("table") != table_name:
        results["table"] = table_name
        results["schema"] = None
        results["transform"] = None

    col1, col2 = st.columns(2)
    if col1.button("Run schema agent", use_container_width=True):
        try:
            with st.spinner("Asking the schema agent…"):
                results["schema"] = ai_agents.schema_agent(get_client(), profile_data, columns)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Schema agent failed: {exc}")
    if col2.button("Run transformation agent", use_container_width=True):
        try:
            with st.spinner("Asking the transformation agent…"):
                results["transform"] = ai_agents.transformation_agent(get_client(), profile_data, columns)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Transformation agent failed: {exc}")

    def show_agent_result(key: str, title: str) -> None:
        result = results.get(key)
        if not result:
            return
        st.subheader(title)
        suggestions = result.get("suggestions") or []
        if suggestions:
            for i, s in enumerate(suggestions):
                op = {k: v for k, v in s.items() if k != "reason"}
                detail = json.dumps({k: v for k, v in op.items() if k != "op"})
                label = cleaning_layer.OP_LABELS.get(op["op"], op["op"])
                col_a, col_b = st.columns([6, 2])
                col_a.markdown(f"**{i + 1}. {label}** — `{detail}`  \n_{s.get('reason', '')}_")
                if col_b.button("➕ Add to plan", key=key + "_" + str(i), use_container_width=True):
                    ops = st.session_state.get("clean_ops", [])
                    if st.session_state.get("clean_table") != table_name:
                        ops = []
                        st.session_state["clean_table"] = table_name
                    if op not in ops:
                        ops.append(op)
                    st.session_state["clean_ops"] = ops
                    st.success("Added to the cleaning plan — open Clean & Approve to preview and approve.")
                    st.rerun()
        else:
            st.info("No suggestions — the model found nothing to fix.")
        if result.get("rejected"):
            with st.expander("Rejected by validation (" + str(len(result["rejected"])) + ")"):
                st.dataframe(result["rejected"], use_container_width=True)
        with st.expander("Raw model reply"):
            st.code(result.get("raw") or "", language="text")

    show_agent_result("schema", "Schema agent suggestions")
    show_agent_result("transform", "Transformation agent suggestions")


def _plot_chart_preview(client: Any, cfg: dict, gold_table: str, key: str = "pv") -> bool:
    """Run one chart's query and render its Plotly preview.

    Returns True when the query ran (even with zero rows) — False only on error.
    """
    import pandas as pd
    import plotly.express as px

    head = cfg.get("title") or (cfg["agg"] + " by " + cfg["x"] if cfg["agg"] else cfg["x"])
    st.markdown("**" + head + "**")
    try:
        result = dashboard_layer.run_chart_query(client, cfg, gold_table)
    except Exception as exc:  # noqa: BLE001 - surface to user
        st.error("Chart failed: " + str(exc))
        return False
    df = pd.DataFrame(result["rows"])
    if df.empty:
        st.warning("No rows returned for this chart.")
        return True
    if cfg["agg"]:
        ycol = next(c for c in df.columns if c != cfg["x"])
        df[ycol] = pd.to_numeric(df[ycol], errors="coerce")
        df[cfg["x"]] = df[cfg["x"]].astype(str)
        if cfg["chart"] == "line":
            fig = px.line(df, x=cfg["x"], y=ycol, markers=True)
        elif cfg["chart"] == "area":
            fig = px.area(df, x=cfg["x"], y=ycol)
        elif cfg["chart"] == "pie":
            fig = px.pie(df, names=cfg["x"], values=ycol)
        else:
            fig = px.bar(df, x=cfg["x"], y=ycol)
        st.plotly_chart(fig, use_container_width=True, key=key)
    elif cfg["chart"] == "scatter" and cfg["y"]:
        df[cfg["y"]] = pd.to_numeric(df[cfg["y"]], errors="coerce")
        st.plotly_chart(px.scatter(df, x=cfg["x"], y=cfg["y"]), use_container_width=True, key=key)
    else:
        st.dataframe(df, use_container_width=True)
    return True


def render_dashboards() -> None:
    st.title("📊 Dashboards — charts over approved Gold data")
    st.caption(
        "Pick a Gold dataset, configure charts (type, columns, aggregation, "
        "filters), preview with Plotly and save the dashboard as a JSON "
        "config you can reopen any time. Dashboards read **approved Gold "
        "tables only** — nothing else is reachable from this page."
    )
    try:
        import pandas as pd
        import plotly.express as px
    except ImportError as exc:
        st.error("Plotly/pandas missing from the app environment: " + str(exc))
        return
    client = get_client()
    project = st.session_state.get("active_project")
    if not project:
        st.warning("Create or select a project in the sidebar first.")
        return
    try:
        gold_tables = dashboard_layer.list_gold_tables(client)
    except Exception as exc:  # noqa: BLE001 - surface to user
        st.error(f"Could not reach the SQL warehouse: {exc}")
        return
    if not gold_tables:
        st.info("No Gold tables yet — approve and publish a cleaning plan first.")
        return

    build_tab, saved_tab = st.tabs(["🛠️ Build & preview", "📁 Saved dashboards"])

    with build_tab:
        chosen_idx = 0
        wanted = st.session_state.get("dash_gold")
        if wanted in gold_tables:
            chosen_idx = gold_tables.index(wanted)
        gold_table = st.selectbox("Gold dataset", gold_tables, index=chosen_idx)
        st.session_state["dash_gold"] = gold_table
        try:
            cols = dashboard_layer.list_columns(client, gold_table)
        except Exception as exc:  # noqa: BLE001 - surface to user
            st.error(f"Could not read columns: {exc}")
            return
        col_names = [c["column_name"] for c in cols]
        col_types = {c["column_name"]: c["data_type"] for c in cols}
        st.caption("Columns: " + " · ".join(
            f"{n} ({col_types[n]})" for n in col_names
        ))

        with st.form("chart_builder"):
            st.markdown("**New chart**")
            c1, c2, c3 = st.columns(3)
            chart_type = c1.selectbox("Chart type", list(dashboard_layer.CHART_TYPES))
            x_col = c2.selectbox("X / category column", col_names)
            y_col = c3.selectbox("Y / value column", ["—"] + col_names)
            c4, c5 = st.columns(2)
            agg = c4.selectbox(
                "Aggregation",
                ["count", "sum", "avg", "min", "max", "count distinct", "(none — raw rows)"],
            )
            limit = c5.number_input("Max rows", 10, 10000, 500)
            chart_title = st.text_input("Chart title (optional)")
            st.markdown("**Filters** (optional — tick to enable)")
            filter_slots = []
            for i in range(3):
                fc1, fc2, fc3, fc4 = st.columns([1, 2, 1, 2])
                enabled = fc1.checkbox("", key="flt_en_" + str(i), label_visibility="collapsed")
                fcol = fc2.selectbox("column", ["—"] + col_names, key="flt_col_" + str(i), label_visibility="collapsed")
                fop = fc3.selectbox("op", list(dashboard_layer.FILTER_OPS), key="flt_op_" + str(i), label_visibility="collapsed")
                fval = fc4.text_input("value", key="flt_val_" + str(i), label_visibility="collapsed")
                if enabled:
                    filter_slots.append({"column": fcol, "op": fop, "value": fval})
            added = st.form_submit_button("➕ Add chart to dashboard", type="primary")
        if added:
            chart_cfg = {
                "chart": chart_type,
                "x": x_col,
                "y": None if y_col == "—" else y_col,
                "agg": "" if agg.startswith("(none") else agg,
                "limit": int(limit),
                "filters": filter_slots,
                "title": chart_title,
            }
            try:
                normalized = dashboard_layer.validate_chart(chart_cfg)
            except ValueError as exc:
                st.error(str(exc))
            else:
                charts = st.session_state.get("dash_charts", [])
                if st.session_state.get("dash_gold_prev") not in (None, gold_table):
                    charts = []
                charts.append(normalized)
                st.session_state["dash_charts"] = charts
                st.session_state["dash_gold_prev"] = gold_table
                st.rerun()

        charts = st.session_state.get("dash_charts", [])
        if not charts:
            st.info("No charts yet — configure one above and add it.")
        else:
            st.markdown(f"**Dashboard draft** — {len(charts)} chart(s) over `{gold_table}`")
            for i, cfg in enumerate(charts):
                head = cfg.get("title") or (cfg["agg"] + " by " + cfg["x"] if cfg["agg"] else cfg["x"])
                with st.expander(f"{i + 1}. {head} ({cfg['chart']})"):
                    try:
                        chart_sql = dashboard_layer.build_chart_sql(cfg, gold_table)[0]
                    except ValueError as exc:
                        chart_sql = "(re-add this chart — it does not match the selected Gold table: " + str(exc) + ")"
                    st.caption("```sql\n" + chart_sql + "\n```")
                    r1, r2 = st.columns([1, 5])
                    if r1.button("🗑️ Remove", key="rm_chart_" + str(i)):
                        charts.pop(i)
                        st.session_state["dash_charts"] = charts
                        st.rerun()

            if st.button("▶️ Preview all charts", type="primary", use_container_width=True):
                st.session_state["dash_preview"] = True
            if st.session_state.get("dash_preview"):
                ok_all = True
                for i, cfg in enumerate(charts):
                    ok_all = _plot_chart_preview(client, cfg, gold_table, key="pv_" + str(i)) and ok_all
                if ok_all:
                    st.success("Preview OK — save the dashboard below.")

            st.divider()
            dash_title = st.text_input("Dashboard title", placeholder="Sales overview")
            if st.button("💾 Save dashboard", type="primary", use_container_width=True):
                if not dash_title.strip():
                    st.error("Give the dashboard a title first.")
                else:
                    with st.spinner("Saving dashboard config…"):
                        try:
                            saved = dashboard_layer.save_dashboard(
                                client, project, gold_table, dash_title.strip(), charts
                            )
                        except Exception as exc:  # noqa: BLE001 - surface to user
                            st.error(f"Could not save: {exc}")
                            st.warning(
                                "If this is a permission error, the app service "
                                "principal needs MODIFY on `workspace.datapilotai.dashboards_metadata`."
                            )
                        else:
                            st.session_state["dash_charts"] = []
                            st.session_state["dash_preview"] = False
                            st.success(
                                "Saved ✅ Dashboard **" + saved["dashboard_id"] + "** — open it in Saved dashboards."
                            )

    with saved_tab:
        try:
            saved_list = dashboard_layer.fetch_dashboards(client, project)
        except Exception as exc:  # noqa: BLE001 - surface to user
            st.warning(f"Could not load saved dashboards: {exc}")
            return
        if not saved_list:
            st.info("No saved dashboards for this project yet.")
            return
        for d in saved_list:
            with st.expander(
                "📊 " + str(d["title"]) + " — " + str(d["gold_table"])
                + " (" + str(d.get("created_at", ""))[:19] + ")"
            ):
                st.caption(
                    "id " + str(d["dashboard_id"]) + " · by " + str(d.get("created_by", ""))
                    + " · " + str(len((d.get("config") or {}).get("charts", []))) + " chart(s)"
                )
                dc1, dc2 = st.columns(2)
                if dc1.button("📂 Open in builder", key="open_dash_" + d["dashboard_id"]):
                    cfg = d.get("config") or {}
                    st.session_state["dash_charts"] = cfg.get("charts", [])
                    st.session_state["dash_gold"] = d["gold_table"]
                    st.session_state["dash_gold_prev"] = d["gold_table"]
                    st.session_state["dash_preview"] = False
                    st.rerun()
                if dc2.button("🗑️ Delete", key="del_dash_" + d["dashboard_id"]):
                    try:
                        dashboard_layer.delete_dashboard(client, d["dashboard_id"])
                    except Exception as exc:  # noqa: BLE001 - surface to user
                        st.error(f"Delete failed: {exc}")
                    else:
                        st.rerun()


def render_insights() -> None:
    st.title("💡 Insights — AI dashboards & business insights")
    st.caption(
        "The **Dashboard Agent** turns a plain-language request into validated "
        "chart specs, previewed with real query results before anything is saved. "
        "The **Business Insights Agent** works from a facts snapshot computed "
        "from your Gold table — every number it states is verified against "
        "those facts, and anything unverified is rejected. AI suggests — you decide."
    )
    client = get_client()
    project = st.session_state.get("active_project")
    if not project:
        st.warning("Create or select a project in the sidebar first.")
        return
    try:
        gold_tables = dashboard_layer.list_gold_tables(client)
    except Exception as exc:  # noqa: BLE001 - surface to user
        st.error(f"Could not reach the SQL warehouse: {exc}")
        return
    if not gold_tables:
        st.info("No Gold tables yet — approve and publish a cleaning plan first.")
        return

    dash_tab, ins_tab = st.tabs(["🤖 AI dashboard", "💡 Business insights"])

    # --- Dashboard Agent --------------------------------------------------
    with dash_tab:
        gold_table = st.selectbox("Gold dataset", gold_tables, key="ai_gold")
        try:
            cols = dashboard_layer.list_columns(client, gold_table)
        except Exception as exc:  # noqa: BLE001 - surface to user
            st.error(f"Could not read columns: {exc}")
            return
        st.caption("Columns: " + " · ".join(
            f"{c['column_name']} ({c['data_type']})" for c in cols
        ))
        request = st.text_area(
            "Describe the dashboard you want",
            placeholder="e.g. a bar chart of registration counts by district, "
                        "and a table of the top enterprise activities",
            key="ai_dash_request",
        )
        if st.button("✨ Generate charts", type="primary", use_container_width=True):
            if len(request.strip()) < 5:
                st.error("Describe the dashboard first (a short sentence is enough).")
            else:
                try:
                    with st.spinner("Asking the Dashboard Agent…"):
                        result = ai_agents.suggest_dashboard_charts(
                            client, request.strip(), gold_table, cols
                        )
                except Exception as exc:  # noqa: BLE001 - surface to user
                    st.error(f"Dashboard agent failed: {exc}")
                else:
                    st.session_state["ai_dash_result"] = {**result, "gold_table": gold_table}

        result = st.session_state.get("ai_dash_result")
        if result and result.get("gold_table") == gold_table:
            charts = result.get("charts") or []
            if not charts:
                st.warning("The model produced no valid charts — try rewording the request.")
            else:
                st.markdown(f"**{len(charts)} chart(s) suggested** — live preview from real data:")
                for i, cfg in enumerate(charts):
                    with st.expander(
                        f"{i + 1}. {cfg.get('title') or cfg['x']} ({cfg['chart']})",
                        expanded=True,
                    ):
                        try:
                            chart_sql = dashboard_layer.build_chart_sql(cfg, gold_table)[0]
                        except ValueError as exc:
                            chart_sql = "(invalid: " + str(exc) + ")"
                        st.caption("```sql\n" + chart_sql + "\n```")
                        _plot_chart_preview(client, cfg, gold_table, key="aip_" + str(i))
                st.divider()
                dash_title = st.text_input(
                    "Dashboard title", value="AI: " + request.strip()[:60], key="ai_dash_title"
                )
                if st.button("💾 Save AI dashboard", type="primary", use_container_width=True):
                    if not dash_title.strip():
                        st.error("Give the dashboard a title first.")
                    else:
                        with st.spinner("Saving dashboard config…"):
                            try:
                                saved = dashboard_layer.save_dashboard(
                                    client, project, gold_table, dash_title.strip(), charts
                                )
                            except Exception as exc:  # noqa: BLE001 - surface to user
                                st.error(f"Could not save: {exc}")
                            else:
                                st.session_state.pop("ai_dash_result", None)
                                st.success(
                                    "Saved ✅ Dashboard **" + saved["dashboard_id"]
                                    + "** — open it on the Dashboards page."
                                )
            if result.get("rejected"):
                with st.expander("⚠️ Rejected by validation (" + str(len(result["rejected"])) + ")"):
                    st.dataframe(result["rejected"], use_container_width=True)
            with st.expander("Raw model reply"):
                st.code(result.get("raw") or "", language="text")

    # --- Business Insights Agent -----------------------------------------
    with ins_tab:
        gold_table2 = st.selectbox("Gold dataset", gold_tables, key="ins_gold")
        if st.button("💡 Generate insights", type="primary", use_container_width=True):
            try:
                with st.spinner("Computing facts from the Gold table…"):
                    stats = dashboard_layer.compute_stats(client, gold_table2)
                with st.spinner("Asking the Business Insights Agent…"):
                    result2 = ai_agents.insights_agent(client, stats)
            except Exception as exc:  # noqa: BLE001 - surface to user
                st.error(f"Insights agent failed: {exc}")
            else:
                st.session_state["ins_result"] = {**result2, "gold_table": gold_table2}

        result2 = st.session_state.get("ins_result")
        if result2 and result2.get("gold_table") == gold_table2:
            facts = result2.get("facts") or {}
            with st.expander(
                "📎 Facts used (grounded — " + f"{facts.get('row_count', 0):,}"
                + " rows analysed)", expanded=False
            ):
                st.json(facts)
            insights = result2.get("insights") or []
            if not insights:
                st.warning(
                    "No verified insights — every suggestion mentioned a number "
                    "that is not in the computed facts. Regenerate to try again."
                )
            for i, item in enumerate(insights):
                st.markdown(f"**{i + 1}. {item['insight']}**")
                if item.get("evidence"):
                    st.caption("Evidence: " + item["evidence"])
            if result2.get("rejected"):
                with st.expander(
                    "⚠️ Rejected — unverified numbers (" + str(len(result2["rejected"])) + ")"
                ):
                    st.dataframe(result2["rejected"], use_container_width=True)
            with st.expander("Raw model reply"):
                st.code(result2.get("raw") or "", language="text")


def render_placeholder(label: str) -> None:
    st.title(f"{PAGES[label][0]} {label}")
    st.info(
        f"This workflow step is built in **Phase {PAGES[label][1]}**. "
        "The app shell and navigation are working — this page is the next milestone."
    )
    project = st.session_state.get("active_project")
    if project:
        st.markdown(f"Active project: **{project}**")


# --- Entry point ---------------------------------------------------------
def main() -> None:
    page_label = sidebar()
    renderer = PAGES[page_label][2]
    try:
        if renderer == "render_placeholder":
            render_placeholder(page_label)
        else:
            globals()[renderer]()
    except Exception as exc:  # noqa: BLE001 - last-resort page guard
        st.error(
            "Something went wrong on this page: " + str(exc)
            + "\n\nCheck the details below, fix the issue and rerun. "
            "If it is a permissions or connectivity error, retry after a "
            "minute — the app may have woken up its compute."
        )
        with st.expander("Error details"):
            st.code(__import__("traceback").format_exc(), language="text")


if __name__ == "__main__":
    main()
