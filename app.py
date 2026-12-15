"""DataPilot AI — Agentic Big Data Engineering & Analytics Platform.

Phase 1: Streamlit shell with home page and project navigation.
Each later phase plugs a workflow step into the PAGES registry below.
"""

import streamlit as st

st.set_page_config(
    page_title="DataPilot AI",
    page_icon="🛩️",
    layout="wide",
)

# --- Navigation registry -------------------------------------------------
# label -> (icon, phase, render function)
PAGES = {
    "Home": ("🏠", "1", "render_home"),
    "Ingest": ("📥", "2", "render_placeholder"),
    "Transform": ("⚙️", "3", "render_placeholder"),
    "Profile": ("🔍", "4", "render_placeholder"),
    "Clean & Approve": ("🧹", "5", "render_placeholder"),
    "Dashboards": ("📊", "9", "render_placeholder"),
    "Insights": ("💡", "10", "render_placeholder"),
}


# --- Project state -------------------------------------------------------
def get_projects() -> list[str]:
    """Projects known to this session (metadata table arrives in Phase 2)."""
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
| Upload to Bronze Volume | 2 | ⏳ next |
| PySpark Bronze → Silver | 3 | ⏳ planned |
| Data profiling | 4 | ⏳ planned |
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
    if renderer == "render_home":
        render_home()
    else:
        render_placeholder(page_label)


if __name__ == "__main__":
    main()
