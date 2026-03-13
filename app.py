"""
POET Invoice Coding Agent — Web UI
Connects to Azure AI Foundry via azure-ai-projects SDK
"""

import streamlit as st
import json
import os

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="POET Invoice Coding Agent",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #0078D4 0%, #00B4D8 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 2rem;
    }
    .main-header h1 { color: white; margin: 0; font-size: 1.8rem; }
    .main-header p { color: rgba(255,255,255,0.85); margin: 0.3rem 0 0; font-size: 0.95rem; }
    .tool-call {
        background: #FFF3CD;
        border-left: 4px solid #FFC107;
        padding: 0.5rem 1rem;
        margin: 0.3rem 0;
        border-radius: 0 6px 6px 0;
        font-family: monospace;
        font-size: 0.85rem;
    }
    .tool-result {
        background: #D4EDDA;
        border-left: 4px solid #28A745;
        padding: 0.5rem 1rem;
        margin: 0.3rem 0;
        border-radius: 0 6px 6px 0;
        font-family: monospace;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>🎯 POET Invoice Coding Agent</h1>
    <p>Azure AI Foundry — Delta Utilities Enterprise AI</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Knowledge Base (Real Data)")

    try:
        with open("poet_knowledge_base.json", "r") as f:
            kb = json.load(f)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Projects", len(kb.get("projects", [])))
            st.metric("Exp Types", len(kb.get("expenditure_types", [])))
        with col2:
            st.metric("Departments", len(kb.get("departments", [])))
            st.metric("Tasks", len(kb.get("tasks", [])))

        st.metric("SLA Rules", len(kb.get("sla_poet_mappings", [])))
        st.metric("Cheat Sheet", len(kb.get("cheat_sheet_mappings", [])))
        total = sum(len(v) for v in kb.values())
        st.markdown(f"**Total: {total:,} records**")
    except FileNotFoundError:
        st.warning("Knowledge base not found.")

    st.markdown("---")
    st.markdown("### 🔗 Azure OpenAI")
    st.markdown(f"**Endpoint:** `...cognitiveservices.azure.com`")
    st.markdown(f"**Model:** gpt-4o")

    st.markdown("---")
    st.markdown("### 🏗️ Architecture")
    st.code("""
Invoice (image/text)
       ↓
Azure AI Foundry Agent
  ├─ search_projects()
  ├─ search_departments()
  ├─ search_expenditure_types()
  ├─ search_tasks()
  ├─ lookup_cheat_sheet()
  └─ validate_poet_combination()
       ↓
Validated POET Code
    """, language=None)


# ─────────────────────────────────────────────
# INITIALIZE AGENT
# ─────────────────────────────────────────────
@st.cache_resource
def get_agent():
    """Initialize the POET Agent (cached across reruns)."""
    from poet_agent import POETAgent
    return POETAgent()


# ─────────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📄 Upload Invoice", "✏️ Describe Invoice", "🔍 POET Lookup"])


# ── TAB 1: Upload Invoice ──
with tab1:
    st.markdown("#### Upload an invoice (PDF or image)")
    uploaded_file = st.file_uploader(
        "Drop your invoice here",
        type=["png", "jpg", "jpeg", "webp", "pdf"],
        help="Supports PDF, PNG, JPG, WebP"
    )

    if uploaded_file:
        col1, col2 = st.columns([1, 1])

        is_pdf = uploaded_file.name.lower().endswith(".pdf")
        temp_path = os.path.join(os.environ.get("TEMP", "/tmp"), uploaded_file.name)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getvalue())

        with col1:
            if is_pdf:
                # Convert first page of PDF to image for preview
                try:
                    import fitz  # PyMuPDF
                    doc = fitz.open(temp_path)
                    page = doc[0]
                    pix = page.get_pixmap(dpi=200)
                    img_path = temp_path.replace(".pdf", "_page1.png")
                    pix.save(img_path)
                    doc.close()
                    st.image(img_path, caption=f"Invoice Preview (page 1 of PDF)", use_container_width=True)
                except ImportError:
                    st.info("📄 PDF uploaded: " + uploaded_file.name)
                    st.caption("Install PyMuPDF for preview: `pip install PyMuPDF`")
                except Exception as e:
                    st.info("📄 PDF uploaded: " + uploaded_file.name)
            else:
                st.image(uploaded_file, caption="Uploaded Invoice", use_container_width=True)

        with col2:
            if st.button("🚀 Analyze Invoice", type="primary", use_container_width=True, key="analyze_img"):
                with st.spinner("🧠 Agent analyzing invoice..."):
                    try:
                        agent = get_agent()

                        if is_pdf:
                            # Convert PDF pages to images, then process
                            result = agent.process_invoice_pdf(temp_path)
                        else:
                            result = agent.process_invoice_image(temp_path)

                        # Show tool calls
                        if agent.tool_log:
                            st.markdown("#### 🔧 Agent Tool Calls")
                            for log in agent.tool_log:
                                st.markdown(
                                    f'<div class="tool-call">🔧 {log["tool"]}({json.dumps(log["args"])})</div>',
                                    unsafe_allow_html=True
                                )

                        st.markdown("---")
                        st.markdown("### ✅ POET Code Recommendation")
                        st.markdown(result)
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                        st.info("Make sure AOAI_KEY environment variable is set.")


# ── TAB 2: Text Description ──
with tab2:
    st.markdown("#### Describe the invoice or expense")

    # Quick examples
    st.markdown("**Quick examples:**")
    ex1, ex2, ex3, ex4 = st.columns(4)

    with ex1:
        if st.button("🖥️ Dynatrace", use_container_width=True):
            st.session_state["invoice_text"] = (
                "Dynatrace LLC invoice #INV-2026-0342 dated March 1, 2026. "
                "Annual Dynatrace Platform subscription license for enterprise "
                "monitoring and observability. Amount: $187,500.00 USD."
            )
    with ex2:
        if st.button("📱 Verizon", use_container_width=True):
            st.session_state["invoice_text"] = (
                "Verizon Wireless invoice February 2026. "
                "25 mobile device lines for field operations crew. "
                "Monthly service. Amount: $3,247.50."
            )
    with ex3:
        if st.button("💼 Accenture", use_container_width=True):
            st.session_state["invoice_text"] = (
                "Accenture invoice for Oracle ERP implementation consulting. "
                "February 2026. 320 hours at $275/hr. Amount: $88,000.00."
            )
    with ex4:
        if st.button("🔧 ServiceNow", use_container_width=True):
            st.session_state["invoice_text"] = (
                "ServiceNow annual ITSM platform subscription renewal. "
                "Invoice dated January 15, 2026. Amount: $142,000.00 USD."
            )

    invoice_text = st.text_area(
        "Invoice description",
        value=st.session_state.get("invoice_text", ""),
        height=150,
        placeholder="e.g., Dynatrace annual subscription invoice for $187,500..."
    )

    if st.button("🚀 Determine POET Code", type="primary", use_container_width=True, key="analyze_text"):
        if invoice_text.strip():
            with st.spinner("🧠 Agent working..."):
                try:
                    agent = get_agent()
                    result = agent.process_invoice_text(invoice_text)

                    # Show tool calls in real time
                    if agent.tool_log:
                        st.markdown("#### 🔧 Agent Tool Calls")
                        for log in agent.tool_log:
                            st.markdown(
                                f'<div class="tool-call">🔧 {log["tool"]}({json.dumps(log["args"])})</div>',
                                unsafe_allow_html=True
                            )
                            with st.expander(f"📋 Result preview", expanded=False):
                                st.code(log.get("result_preview", ""), language="json")

                    st.markdown("---")
                    st.markdown("### ✅ POET Code Recommendation")
                    st.markdown(result)

                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.info("Make sure AOAI_KEY environment variable is set.")
        else:
            st.warning("Enter an invoice description first.")


# ── TAB 3: Direct POET Lookup & Validation ──
with tab3:
    st.markdown("#### Search POET Reference Data")

    search_col1, search_col2 = st.columns([1, 3])
    with search_col1:
        search_type = st.selectbox("Search:", ["Projects", "Expenditure Types", "Departments", "Tasks", "Cheat Sheet"])
    with search_col2:
        search_query = st.text_input("Query", placeholder="e.g., Dynatrace, 256, 1600, AG-CITS")

    if st.button("🔍 Search", use_container_width=True, key="search") and search_query:
        try:
            from poet_agent import (
                search_projects, search_expenditure_types,
                search_departments, search_tasks, lookup_cheat_sheet
            )

            fn_map = {
                "Projects": search_projects,
                "Expenditure Types": search_expenditure_types,
                "Departments": search_departments,
                "Tasks": search_tasks,
                "Cheat Sheet": lookup_cheat_sheet
            }

            results = json.loads(fn_map[search_type](search_query))

            if results:
                st.success(f"Found {len(results)} results")
                for r in results:
                    with st.expander(f"{r.get('code', r.get('task_code', r.get('project_code', '')))} — {r.get('name', r.get('description', r.get('expenditure_description', '')))}"):
                        st.json(r)
            else:
                st.warning("No results found.")
        except Exception as e:
            st.error(f"Error: {str(e)}")

    st.markdown("---")
    st.markdown("#### 🔒 Validate a POET Combination")

    v1, v2, v3, v4 = st.columns(4)
    with v1:
        v_project = st.text_input("P (Project)", placeholder="CIDU100024", key="vp")
    with v2:
        v_dept = st.text_input("O (Dept)", placeholder="1600", key="vo")
    with v3:
        v_exp = st.text_input("E (Expenditure)", placeholder="256", key="ve")
    with v4:
        v_task = st.text_input("T (Task)", placeholder="AG-CITS", key="vt")

    if st.button("✅ Validate", use_container_width=True, key="validate"):
        if all([v_project, v_dept, v_exp, v_task]):
            try:
                from poet_agent import validate_poet_combination
                result = json.loads(validate_poet_combination(v_project, v_dept, v_exp, v_task))

                poet_str = f"{v_project}-{v_dept}-{v_exp}-{v_task}"

                if result["all_elements_valid"] and not result["warnings"]:
                    st.success(f"✅ `{poet_str}` is VALID")
                elif result["all_elements_valid"]:
                    st.warning(f"⚠️ `{poet_str}` — all elements exist but with warnings:")
                    for w in result["warnings"]:
                        st.markdown(f"- {w}")
                else:
                    st.error(f"❌ `{poet_str}` — INVALID:")
                    for w in result["warnings"]:
                        st.markdown(f"- {w}")

                with st.expander("Full validation details"):
                    st.json(result)
            except Exception as e:
                st.error(f"Error: {str(e)}")
        else:
            st.warning("Fill in all 4 POET elements.")


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #888; font-size: 0.8rem;'>"
    "POET Invoice Coding Agent v2.0 | Azure AI Foundry Projects SDK | Delta Utilities AIOps"
    "</div>",
    unsafe_allow_html=True
)
