"""DataPilot AI — Agentic Big Data Engineering & Analytics Platform.

Phase 1: Streamlit shell with home page and project navigation.
Phase 2: CSV upload, validation and Bronze landing in a Unity Catalog Volume.
Phase 3: PySpark Bronze → Silver transforms via a serverless job.
"""

import streamlit as st

import ingest as bronze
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
    "Ingest": ("📥", "2", "render_ingest"),
    "Transform": ("⚙️", "3", "render_transform"),
    "Profile": ("🔍", "4", "render_placeholder"),
    "Clean & Approve": ("🧹", "5", "render_placeholder"),
    "Dashboards": ("📊", "9", "render_placeholder"),
    "Insights": ("💡", "10", "render_placeholder"),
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
    if projects:
        st.session_state.active_project = st.sidebar.selectbox(
            "Active project", projects
        )
    else:
        st.sidebar.info("No projects yet — create one below.")

    with st.sidebar.form("new_project", clear_on_submit=True):
        name = st.text_input("New project name", placeholder="e.g. sales-demo")
        if st.form_submit_button("Create project") and name.strip():
            clean = name.strip()
            if clean in projects:
                st.sidebar.warning(f"Project '{clean}' already exists.")
            else:
                projects.append(clean)
                st.session_state.active_project = clean
                st.rerun()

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
| Data profiling | 4 | ⏳ next |
| Cleaning GUI & approval | 5–6 | ⏳ planned |
| Agents & dashboards | 7–10 | ⏳ planned |
"""
    )

    st.divider()
    st.markdown("#### Architecture")
    st.code(
        "Streamlit UI  →  Unity Catalog Volumes (Bronze)  →  Delta Silver (PySpark)  "
        "→  approved Gold Delta  →  Plotly dashboards + insights",
        language="text",
    )


def render_ingest() -> None:
    st.title("📥 Ingest — land raw files in Bronze")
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
        "Files are stored as original bytes in Unity Catalog volume "
        "`workspace.datapilotai.bronze_raw` — validated first, timestamped on "
        "landing, and never overwritten."
    )

    upload = st.file_uploader("CSV file", type=["csv"], accept_multiple_files=False)
    if upload is None:
        st.info("Choose a CSV file — it is validated before anything is stored.")
    else:
        data = upload.getvalue()
        report = bronze.validate_csv(data, upload.name)
        if not report["ok"]:
            st.error(f"Validation failed: {report['error']}")
        else:
            col1, col2, col3 = st.columns(3)
            col1.metric("Data rows", f"{report['n_rows']:,}")
            col2.metric("Columns", report["n_columns"])
            col3.metric("Size", f"{report['size_bytes'] / 1024:.1f} KB")
            st.caption(
                f"Delimiter {report['delimiter']!r} · headers: "
                f"{', '.join(map(str, report['headers']))}"
            )
            if report["ragged_rows"]:
                st.warning(
                    "Some rows have a different column count (kept as-is in "
                    f"Bronze): lines {report['ragged_rows']}"
                )
            with st.expander("Preview (first 5 data rows)"):
                st.table(report["preview"][1:])

            if st.button("Land in Bronze", type="primary", use_container_width=True):
                with st.spinner("Uploading original bytes and writing audit row…"):
                    try:
                        result = bronze.ingest_csv(
                            get_client(), project, upload.name, data
                        )
                    except Exception as exc:  # noqa: BLE001 - surface to user
                        st.error(f"Ingestion failed: {exc}")
                    else:
                        st.session_state["last_ingest"] = result
                        st.rerun()

    last = st.session_state.get("last_ingest")
    if last:
        st.success("Stored in Bronze ✅")
        st.code(last["volume_path"], language="text")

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
                    get_client(), project, chosen["volume_path"], chosen["file_name"]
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
    if renderer == "render_placeholder":
        render_placeholder(page_label)
    else:
        globals()[renderer]()


if __name__ == "__main__":
    main()
