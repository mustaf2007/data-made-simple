import streamlit as st
import pandas as pd
import os
from io import BytesIO
from src.data_engine import load_dataset, profile_dataset, clean_dataset
from src.data_cleaning import apply_cleaning_plan
from src.analytics import run_analysis, make_chart, get_date_columns, sort_dataset_chronologically, export_dataset_csv
from src.ml_engine import train_model, train_classifier, predict_one, forecast_series
from src.ai_engine import ask_abacus
from src.storage import save_dataset_record, list_dataset_records, save_query
from src.reports import build_report, make_pdf_bytes, make_excel_bytes

st.set_page_config(page_title="Data Made Simple", page_icon="🧠", layout="wide")

def configured_secret(name):
    value = os.getenv(name, "")
    if value:
        return value
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""
THEMES = {
    "Light": {"bg":"#f7f9fc","surface":"#ffffff","sidebar":"#f0f4fa","text":"#172033","muted":"#64748b","border":"#e2e8f0","primary":"#315efb","accent":"#eaf0ff"},
    "Dark": {"bg":"#0b1220","surface":"#121c2d","sidebar":"#0f1929","text":"#e8eef8","muted":"#9aabc2","border":"#26364d","primary":"#7c9cff","accent":"#1b2b4b"},
    "Forest": {"bg":"#f3f8f3","surface":"#ffffff","sidebar":"#e8f1e8","text":"#173326","muted":"#60776a","border":"#d4e3d7","primary":"#238653","accent":"#e1f3e8"},
    "Ocean": {"bg":"#f1f8fb","surface":"#ffffff","sidebar":"#e5f1f7","text":"#123044","muted":"#5c7888","border":"#d4e5ed","primary":"#087ea4","accent":"#dff3fa"},
    "Violet": {"bg":"#f7f5fb","surface":"#ffffff","sidebar":"#eee9f7","text":"#2c2140","muted":"#76688d","border":"#e2d9ef","primary":"#7952b3","accent":"#eee5fb"},
}
if "dm_theme" not in st.session_state:
    st.session_state.dm_theme = "Light"
palette = THEMES.get(st.session_state.dm_theme, THEMES["Light"])
st.markdown(f"""
<style>
:root {{
  --dm-bg: {palette["bg"]};
  --dm-surface: {palette["surface"]};
  --dm-sidebar: {palette["sidebar"]};
  --dm-text: {palette["text"]};
  --dm-muted: {palette["muted"]};
  --dm-border: {palette["border"]};
  --dm-primary: {palette["primary"]};
  --dm-accent: {palette["accent"]};
}}
html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
  font-family: 'DM Sans', 'Segoe UI', sans-serif;
}}
[data-testid="stAppViewContainer"] {{ background: var(--dm-bg); color: var(--dm-text); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: var(--dm-sidebar); border-right: 1px solid var(--dm-border); }}
[data-testid="stSidebar"] * {{ color: var(--dm-text); }}
[data-testid="stSidebar"] [data-testid="stRadio"] label {{ padding: .22rem .35rem; border-radius: 8px; }}
.block-container {{ padding-top: 1.15rem; padding-bottom: 3.5rem; max-width: 1420px; }}
h1, h2, h3 {{ font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif; letter-spacing: -0.03em; color: var(--dm-text); }}
h1 {{ font-size: clamp(1.8rem, 3vw, 2.35rem); font-weight: 760; }}
h2 {{ font-size: 1.45rem; font-weight: 720; margin-top: 1.4rem; }}
h3 {{ font-size: 1.12rem; font-weight: 680; }}
p, label, li, [data-testid="stMarkdownContainer"] {{ color: var(--dm-text); }}
[data-testid="stMetric"] {{ background: var(--dm-surface); border: 1px solid var(--dm-border); padding: 1.05rem 1.15rem; border-radius: 15px; box-shadow: 0 3px 14px rgba(15,23,42,.035); }}
[data-testid="stMetricLabel"] {{ color: var(--dm-muted); font-size: .82rem; font-weight: 650; }}
[data-testid="stMetricValue"] {{ font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif; font-weight: 760; letter-spacing: -.03em; }}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
  border-radius: 10px; font-weight: 650; border-color: var(--dm-border); min-height: 2.55rem; transition: all .15s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: var(--dm-primary); color: var(--dm-primary); }}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] {{
  background: var(--dm-primary); border-color: var(--dm-primary); color: white;
}}
div[data-testid="stDataFrame"], div[data-testid="stTable"] {{
  border: 1px solid var(--dm-border); border-radius: 12px; overflow: hidden; background: var(--dm-surface);
}}
div[data-testid="stFileUploader"] {{ border: 1px dashed var(--dm-primary); border-radius: 14px; padding: .65rem; background: var(--dm-surface); }}
[data-testid="stTabs"] button[aria-selected="true"] {{ border-bottom-color: var(--dm-primary); color: var(--dm-primary); }}
[data-testid="stAlert"] {{ border-radius: 12px; border: 1px solid var(--dm-border); }}
[data-testid="stExpander"] {{ border: 1px solid var(--dm-border); border-radius: 12px; background: var(--dm-surface); }}
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea, [data-testid="stNumberInput"] input {{
  border-radius: 9px; background: var(--dm-surface);
}}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {{ border-radius: 9px; }}
.dm-topbar {{ display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:.8rem 1.05rem; margin:0 0 1.25rem; border:1px solid var(--dm-border); border-radius:15px; background:var(--dm-surface); box-shadow:0 4px 18px rgba(15,23,42,.035); }}
.dm-brand {{ display:flex; align-items:center; gap:.75rem; }}
.dm-mark {{ display:grid; place-items:center; width:2.55rem; height:2.55rem; border-radius:11px; background:var(--dm-accent); color:var(--dm-primary); font-size:1.25rem; font-weight:800; }}
.dm-brand-title {{ font-weight:800; letter-spacing:-.025em; font-size:1.05rem; line-height:1.2; }}
.dm-brand-subtitle {{ color:var(--dm-muted); font-size:.76rem; margin-top:.15rem; }}
.dm-status {{ border:1px solid var(--dm-border); background:var(--dm-accent); color:var(--dm-primary); border-radius:999px; padding:.38rem .7rem; font-size:.72rem; font-weight:750; letter-spacing:.045em; white-space:nowrap; }}
.dm-kicker {{ color:var(--dm-muted); font-size:.76rem; font-weight:750; letter-spacing:.09em; text-transform:uppercase; margin-bottom:.25rem; }}
.dm-step {{ height:100%; padding:1rem; border:1px solid var(--dm-border); border-radius:13px; background:var(--dm-surface); }}
.dm-step-number {{ color:var(--dm-primary); font-size:.75rem; font-weight:800; letter-spacing:.08em; }}
.dm-step-title {{ font-weight:750; margin:.35rem 0; }}
.dm-step-copy {{ color:var(--dm-muted); font-size:.88rem; line-height:1.5; }}
.small-muted {{ color: var(--dm-muted); font-size: .85rem; }}
@media (max-width: 700px) {{ .dm-topbar {{ align-items:flex-start; }} .dm-status {{ font-size:.65rem; }} }}
</style>
""", unsafe_allow_html=True)

if "datasets" not in st.session_state: st.session_state.datasets = {}
if "active_dataset" not in st.session_state: st.session_state.active_dataset = None
if "model" not in st.session_state: st.session_state.model = None

with st.sidebar:
    st.markdown("### 📊 Data Made Simple")
    st.caption("UNIVERSAL DATA INTELLIGENCE")
    st.selectbox("Appearance", list(THEMES), key="dm_theme", help="Choose a workspace colour theme.")
    st.markdown("---")
    st.caption("WORKSPACE NAVIGATION")
    from src.supabase_backend import configured, current_user, current_role, sign_out
    cloud_auth_enabled = configured()
    signed_in_user = current_user()
    if cloud_auth_enabled and signed_in_user:
        profile = st.session_state.get("supabase_profile", {})
        st.caption(f"Signed in: {signed_in_user.get('email','')}")
        st.caption(f"Role: {profile.get('role','ANALYST')}")
        if st.button("Sign out", use_container_width=True):
            sign_out()
            st.rerun()
    elif cloud_auth_enabled:
        st.caption("Authentication required")
    pages = [
        "Executive Dashboard", "Datasets", "Data Cleaning Studio", "Data Analysis", "Visualization",
        "Machine Learning", "AI Assistant", "Reports & Downloads", "Settings"
    ]
    if cloud_auth_enabled and signed_in_user and current_role() == "ADMIN":
        pages.append("Administration")
    page = st.radio("Workspace", pages)
    st.divider()
    st.caption("Local-first data processing")
    st.caption("Version 1.0 · Streamlit migration")

def active():
    key = st.session_state.active_dataset
    return st.session_state.datasets.get(key) if key else None

def dataset_selector():
    keys = list(st.session_state.datasets)
    if not keys:
        st.info("Upload a CSV or Excel dataset in **Datasets** to get started.")
        return None
    labels = {k: st.session_state.datasets[k]["name"] for k in keys}
    current = st.session_state.active_dataset if st.session_state.active_dataset in keys else keys[0]
    selected = st.selectbox("Active dataset", keys, index=keys.index(current),
                            format_func=lambda x: labels[x], key="active_selector")
    st.session_state.active_dataset = selected
    return active()


from src.supabase_backend import configured as supabase_configured, current_user as supabase_current_user
if supabase_configured() and not supabase_current_user():
    st.title("Welcome to Data Made Simple")
    st.caption("Sign in to access your private datasets and workspace.")
    from src.supabase_backend import sign_in, sign_up
    login_tab, signup_tab = st.tabs(["Sign in", "Create account"])
    with login_tab:
        with st.form("data_made_simple_signin"):
            email = st.text_input("Email address")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        if submitted:
            try:
                sign_in(email.strip(), password)
                st.rerun()
            except Exception as e:
                st.error(f"Sign-in failed: {e}")
    with signup_tab:
        with st.form("data_made_simple_signup"):
            name = st.text_input("Full name")
            new_email = st.text_input("Email address", key="signup_email")
            new_password = st.text_input("Password", type="password", key="signup_password")
            confirm_password = st.text_input("Confirm password", type="password")
            create = st.form_submit_button("Create account", type="primary", use_container_width=True)
        if create:
            if not name.strip() or not new_email.strip():
                st.error("Name and email are required.")
            elif len(new_password) < 10:
                st.error("Use a password with at least 10 characters.")
            elif new_password != confirm_password:
                st.error("Passwords do not match.")
            else:
                try:
                    result = sign_up(new_email.strip(), new_password, name.strip())
                    if result.session:
                        sign_in(new_email.strip(), new_password)
                        st.rerun()
                    else:
                        st.success("Account created. Check your email for the verification link, then sign in.")
                except Exception as e:
                    st.error(f"Account creation failed: {e}")
    st.stop()

# Consistent product masthead across all authenticated workspace pages.
st.markdown(
    """
    <div class="dm-topbar">
      <div class="dm-brand">
        <div class="dm-mark">D</div>
        <div>
          <div class="dm-brand-title">Data Made Simple</div>
          <div class="dm-brand-subtitle">Explore data. Find insight. Make better decisions.</div>
        </div>
      </div>
      <div class="dm-status">● LOCAL-FIRST WORKSPACE</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Executive Dashboard":
    st.markdown('<div class="dm-kicker">WORKSPACE OVERVIEW</div>', unsafe_allow_html=True)
    st.title("Executive Dashboard")
    st.write("A clear starting point for exploring, analyzing, modeling and reporting on structured data.")
    ds = dataset_selector()
    if ds:
        df = ds["data"]
        p = profile_dataset(df)
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Columns", f"{len(df.columns):,}")
        c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
        c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
        st.subheader("Dataset preview")
        st.dataframe(df.head(12), use_container_width=True)
        st.subheader("Data quality overview")
        st.dataframe(p["columns"], use_container_width=True, hide_index=True)
        from src.supabase_backend import configured as cloud_configured, current_user as cloud_user
        if cloud_configured() and cloud_user() and ds.get("cloud_id"):
            with st.expander("Save this dashboard"):
                dashboard_name = st.text_input("Dashboard name", value=f'{ds["name"]} overview')
                dashboard_description = st.text_input("Dashboard description", value="Dataset overview and data-quality profile")
                if st.button("Save dashboard", type="primary"):
                    try:
                        from src.supabase_backend import save_dashboard
                        save_dashboard(
                            dashboard_name.strip(), dashboard_description.strip(),
                            [ds["cloud_id"]],
                            {"view": "executive_overview", "dataset_name": ds["name"]},
                        )
                        st.success("Dashboard saved to your private workspace.")
                    except Exception as dashboard_error:
                        st.error(f"Could not save dashboard: {dashboard_error}")
        if cloud_configured() and cloud_user():
            with st.expander("Manage saved dashboards"):
                try:
                    from src.supabase_backend import list_dashboards, delete_dashboard
                    saved_dashboards = list_dashboards()
                    if saved_dashboards:
                        for item in saved_dashboards:
                            st.write(f'**{item.get("name", "Untitled dashboard")}**')
                            st.caption(item.get("description") or "No description")
                            if st.button("Delete dashboard", key=f'delete_dashboard_{item["id"]}'):
                                delete_dashboard(item["id"])
                                st.success("Dashboard deleted.")
                                st.rerun()
                    else:
                        st.caption("No saved dashboards yet.")
                except Exception as dashboard_error:
                    st.error(f"Could not load saved dashboards: {dashboard_error}")
    else:
        st.markdown(
            """
            <div class="dm-step" style="padding:1.35rem 1.4rem; margin:.65rem 0 1rem;">
              <div class="dm-kicker">GET STARTED</div>
              <h3 style="margin:.2rem 0 .45rem;">Your data workspace starts here</h3>
              <div class="dm-step-copy">Upload a CSV or Excel file to generate a dataset profile and unlock the analysis tools. Your file is processed in this app session unless you explicitly configure the optional private cloud connection.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        step_cols = st.columns(3)
        onboarding = [
            ("01", "Add your data", "Upload a CSV or Excel workbook from the Datasets page."),
            ("02", "Explore and understand", "Review data quality, descriptive statistics, relationships and visual patterns."),
            ("03", "Build and share insight", "Train supported models and export a report or analysis workbook."),
        ]
        for col, (number, title, description) in zip(step_cols, onboarding):
            with col:
                st.markdown(
                    f'<div class="dm-step"><div class="dm-step-number">{number}</div><div class="dm-step-title">{title}</div><div class="dm-step-copy">{description}</div></div>',
                    unsafe_allow_html=True,
                )
        st.caption("Available tools: data cleaning · interactive visualization · machine learning · local AI assistant · PDF, Excel and Markdown exports")

elif page == "Datasets":
    st.title("Dataset Management")
    from src.supabase_backend import configured as cloud_configured, current_user as cloud_user
    if cloud_configured() and cloud_user():
        with st.expander("Restore a saved cloud dataset"):
            try:
                from src.supabase_backend import list_datasets, restore_dataset
                cloud_items = list_datasets()
                if cloud_items:
                    cloud_choice = st.selectbox(
                        "Your private cloud datasets",
                        cloud_items,
                        format_func=lambda item: f'{item.get("name","Dataset")} · {item.get("row_count",0):,} rows',
                        key="restore_cloud_dataset_choice",
                    )
                    if st.button("Restore selected dataset", key="restore_cloud_dataset"):
                        with st.spinner("Restoring your private dataset..."):
                            record, raw = restore_dataset(cloud_choice["id"])
                            restored_file = BytesIO(raw)
                            restored_file.name = record.get("file_name") or record.get("name") or "restored.csv"
                            restored_df = load_dataset(restored_file)
                            restored_key = f'{restored_file.name}:{len(raw)}'
                            st.session_state.datasets[restored_key] = {
                                "name": restored_file.name, "data": restored_df,
                                "file_name": restored_file.name, "cloud_id": record["id"],
                            }
                            st.session_state.active_dataset = restored_key
                            st.success(f'Restored {restored_file.name}: {len(restored_df):,} rows × {len(restored_df.columns):,} columns.')
                            st.rerun()
                else:
                    st.caption("No saved cloud datasets were found for this account.")
            except Exception as restore_error:
                st.error(f"Could not restore cloud datasets: {restore_error}")
    uploaded = st.file_uploader("Upload CSV or Excel", type=["csv","xlsx","xls"])
    if uploaded:
        try:
            df = load_dataset(uploaded)
            for load_warning in df.attrs.get("load_warnings", []):
                st.warning(load_warning)
            conversions = df.attrs.get("type_conversion_report", [])
            if conversions:
                st.success(f"Automatically detected and converted {len(conversions)} date/numeric column(s).")
                with st.expander("Review detected data types"):
                    st.dataframe(pd.DataFrame(conversions), use_container_width=True, hide_index=True)
            dataset_id = f"{uploaded.name}:{uploaded.size}"
            st.session_state.datasets[dataset_id] = {"name": uploaded.name, "data": df, "file_name": uploaded.name}
            st.session_state.active_dataset = dataset_id
            save_dataset_record(uploaded.name, df)
            from src.supabase_backend import configured as cloud_configured, current_user as cloud_user, upload_dataset
            if cloud_configured() and cloud_user():
                try:
                    cloud_record = upload_dataset(uploaded.name, uploaded.getvalue(), df)
                    st.session_state.datasets[dataset_id]["cloud_id"] = cloud_record.get("id")
                    st.success(f"Uploaded and saved privately: {uploaded.name}")
                except Exception as cloud_error:
                    st.error(f"Local load succeeded, but cloud persistence failed: {cloud_error}")
            else:
                st.success(f"Loaded locally: {uploaded.name}: {len(df):,} rows × {len(df.columns):,} columns.")
        except Exception as e:
            st.error(f"Could not read this file: {e}")
    ds = dataset_selector()
    if ds:
        left,right = st.columns([3,1])
        with left:
            st.subheader(ds["name"])
            st.dataframe(ds["data"].head(100), use_container_width=True)
        with right:
            st.metric("Rows", f'{len(ds["data"]):,}')
            st.metric("Columns", f'{len(ds["data"].columns):,}')
            st.download_button("Download source as CSV", ds["data"].to_csv(index=False).encode(),
                               file_name="dataset.csv", mime="text/csv")
        st.subheader("Column profile")
        st.dataframe(profile_dataset(ds["data"])["columns"], use_container_width=True, hide_index=True)
        st.info("Use **Data Cleaning Studio** for preview-first cleaning. The uploaded source remains unchanged.")

elif page == "Data Cleaning Studio":
    st.title("Data Cleaning Studio")
    st.caption("Inspect, transform and validate a working copy. Your uploaded source dataset is never overwritten.")
    ds = dataset_selector()
    if ds:
        source = ds["data"].copy(deep=True)
        profile = profile_dataset(source)["columns"]
        nonempty = source.loc[~source.isna().all(axis=1)]
        duplicate_count = int(nonempty.duplicated().sum())
        metrics = st.columns(4)
        metrics[0].metric("Source rows", f"{len(source):,}")
        metrics[1].metric("Columns", f"{len(source.columns):,}")
        metrics[2].metric("Missing cells", f"{int(source.isna().sum().sum()):,}")
        metrics[3].metric("Duplicate rows", f"{duplicate_count:,}")
        with st.expander("Data quality profile", expanded=True):
            st.dataframe(profile, use_container_width=True, hide_index=True)
        st.markdown("#### Configure cleaning")
        st.caption("Select only justified transformations. Generate a preview, inspect the audit, then create a separate cleaned dataset.")
        with st.form("data_cleaning_studio_form"):
            st.markdown("**1. Duplicate records**")
            duplicate_mode = st.selectbox("Duplicate handling", ["Keep all rows", "Remove exact duplicate rows", "Remove duplicates using selected columns"])
            duplicate_columns = st.multiselect("Columns defining a duplicate", list(source.columns), disabled=duplicate_mode != "Remove duplicates using selected columns")
            st.markdown("**2. Missing values**")
            missing_mode = st.selectbox("Missing-value treatment", ["Keep missing values", "Drop rows with any missing value", "Fill numeric columns with mean", "Fill numeric columns with median", "Fill columns with mode", "Fill selected columns with a constant"])
            missing_columns = st.multiselect("Columns to fill", list(source.columns), disabled=missing_mode not in ["Fill numeric columns with mean", "Fill numeric columns with median", "Fill columns with mode", "Fill selected columns with a constant"])
            fill_value = st.text_input("Constant replacement value", value="Unknown", disabled=missing_mode != "Fill selected columns with a constant")
            st.markdown("**3. Text standardization**")
            trim_text = st.checkbox("Trim leading/trailing whitespace in text columns")
            case_mode = st.selectbox("Text case standardization", ["Keep original case", "Lowercase", "Uppercase", "Title case"])
            st.markdown("**4. Numeric outliers**")
            outlier_mode = st.selectbox("Outlier treatment", ["Keep all values", "Cap selected numeric columns using IQR fences"])
            numeric_columns = list(source.select_dtypes(include="number").columns)
            outlier_columns = st.multiselect("Numeric columns to cap", numeric_columns, disabled=outlier_mode == "Keep all values")
            iqr_multiplier = st.number_input("IQR fence multiplier", min_value=0.5, max_value=5.0, value=1.5, step=0.5, disabled=outlier_mode == "Keep all values")
            submitted = st.form_submit_button("Generate cleaning preview", type="primary")
        if submitted:
            try:
                plan = {
                    "duplicate_mode": duplicate_mode, "duplicate_columns": duplicate_columns,
                    "missing_mode": missing_mode, "missing_columns": missing_columns,
                    "fill_value": fill_value, "trim_text": trim_text, "case_mode": case_mode,
                    "outlier_mode": outlier_mode, "outlier_columns": outlier_columns,
                    "iqr_multiplier": iqr_multiplier,
                }
                cleaned_preview, audit = apply_cleaning_plan(source, plan)
                st.session_state["dms_cleaning_preview"] = {
                    "dataset_key": st.session_state.active_dataset, "source_name": ds["name"],
                    "data": cleaned_preview, "audit": audit,
                }
            except Exception as cleaning_error:
                st.error(f"Could not generate cleaning preview: {cleaning_error}")
        preview = st.session_state.get("dms_cleaning_preview")
        if preview and preview.get("dataset_key") == st.session_state.active_dataset:
            cleaned = preview["data"]
            st.markdown("#### Review before-and-after results")
            before, after = st.columns(2)
            before.metric("Rows before", f"{len(source):,}")
            after.metric("Rows after", f"{len(cleaned):,}", delta=f"{len(cleaned)-len(source):+,}")
            before, after = st.columns(2)
            before.metric("Missing cells before", f"{int(source.isna().sum().sum()):,}")
            after.metric("Missing cells after", f"{int(cleaned.isna().sum().sum()):,}")
            if preview["audit"]:
                st.dataframe(pd.DataFrame(preview["audit"]), use_container_width=True, hide_index=True)
            else:
                st.info("No cleaning operations were selected; the preview matches the source.")
            st.caption("Preview is calculated on a copy. No source data has been changed.")
            st.dataframe(cleaned.head(100), use_container_width=True)
            st.download_button("Download preview as CSV", cleaned.to_csv(index=False).encode("utf-8"), file_name="cleaned_preview.csv", mime="text/csv")
            if st.button("Create separate cleaned dataset", type="primary"):
                base_name = f'{preview["source_name"]} · cleaned'
                new_key = f'{base_name}:{len(cleaned)}:{len(st.session_state.datasets)}'
                st.session_state.datasets[new_key] = {
                    "name": base_name, "data": cleaned.copy(deep=True),
                    "file_name": base_name, "derived_from": preview["source_name"],
                }
                st.session_state.active_dataset = new_key
                st.session_state.pop("dms_cleaning_preview", None)
                st.success("A separate cleaned dataset has been created. Your original upload remains unchanged.")
                st.rerun()

elif page == "Data Analysis":
    st.title("Data Analysis")
    ds = dataset_selector()
    if ds:
        df = ds["data"]
        question = st.text_area("What would you like to know?", placeholder="e.g. Which numeric variables have the strongest correlation?")
        if st.button("Run analysis", type="primary", disabled=not question.strip()):
            with st.spinner("Analyzing the active dataset..."):
                result = run_analysis(df, question)
                save_query(ds["name"], question, result["answer"])
                from src.supabase_backend import configured as cloud_configured, current_user as cloud_user
                if cloud_configured() and cloud_user() and ds.get("cloud_id"):
                    from src.supabase_backend import save_query as save_cloud_query
                    save_cloud_query(ds["cloud_id"], question, result["answer"])
            st.markdown(result["answer"])
            if result.get("table") is not None: st.dataframe(result["table"], use_container_width=True)
            if result.get("chart") is not None: st.plotly_chart(result["chart"], use_container_width=True)

        with st.expander("Chronological sorting utility"):
            st.caption(
                "Create a separate date-sorted copy for time-series workflows. "
                "The active source dataset is never reordered or overwritten."
            )
            date_columns = get_date_columns(df)
            if not date_columns:
                st.info("No date or timestamp column was detected in the active dataset.")
            else:
                preferred_date = date_columns[0]
                selected_date = st.selectbox(
                    "Observation date column",
                    date_columns,
                    index=date_columns.index(preferred_date),
                    key="chron_sort_date_column",
                )
                sort_direction = st.radio(
                    "Sort direction",
                    ["Oldest-to-newest", "Newest-to-oldest"],
                    horizontal=True,
                    key="chron_sort_direction",
                )
                if st.button("Create sorted working copy", type="primary", key="create_chron_sorted_copy"):
                    try:
                        sorted_copy, sort_summary = sort_dataset_chronologically(
                            df,
                            date_col=selected_date,
                            ascending=(sort_direction == "Oldest-to-newest"),
                        )
                        st.session_state["chronological_sort_result"] = {
                            "dataset_name": ds["name"],
                            "date_column": selected_date,
                            "direction": sort_direction,
                            "data": sorted_copy,
                            "summary": sort_summary,
                        }
                    except Exception as sort_error:
                        st.error(f"Could not create sorted copy: {sort_error}")

                sort_result = st.session_state.get("chronological_sort_result")
                if sort_result and sort_result.get("dataset_name") == ds["name"]:
                    st.subheader("Sorted working copy")
                    try:
                        csv_bytes, export_check = export_dataset_csv(sort_result["data"])
                    except Exception as export_error:
                        export_check = {"passed": False, "error": str(export_error)}
                        csv_bytes = None

                    display_summary = sort_result["summary"].copy()
                    export_rows = [
                        {"Metric": "CSV export verification", "Result": "PASSED" if export_check["passed"] else "FAILED"},
                        {"Metric": "CSV rows after re-import", "Result": export_check.get("reimported_rows", "N/A")},
                        {"Metric": "CSV completely empty rows after re-import", "Result": export_check.get("reimported_completely_empty_rows", "N/A")},
                    ]
                    display_summary = pd.concat(
                        [display_summary, pd.DataFrame(export_rows)], ignore_index=True
                    )
                    st.dataframe(display_summary, use_container_width=True, hide_index=True)

                    memory_verification = sort_result["summary"].loc[
                        sort_result["summary"]["Metric"] == "Preservation verification", "Result"
                    ]
                    memory_passed = not memory_verification.empty and memory_verification.iloc[0] == "PASSED"
                    if memory_passed and export_check["passed"]:
                        st.success(
                            "In-memory and CSV export checks passed. Every source row, including "
                            "completely empty rows, was retained and independently re-imported."
                        )
                        st.download_button(
                            "Download sorted dataset (CSV)",
                            csv_bytes,
                            file_name="data_made_simple_chronologically_sorted.csv",
                            mime="text/csv",
                            key="download_chron_sorted_copy",
                        )
                    else:
                        reason = export_check.get("error", "In-memory preservation verification failed.")
                        st.error(
                            "Export verification failed. The download is disabled to prevent "
                            f"unverified data loss. Details: {reason}"
                        )
                    st.dataframe(sort_result["data"].head(20), use_container_width=True)
                    st.caption(
                        "The sorted copy is not automatically activated. Missing and invalid dates "
                        "are preserved at the end; duplicate dates are retained in stable source order."
                    )

        with st.expander("Descriptive statistics"):
            st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

elif page == "Visualization":
    st.title("Data Visualization")
    ds = dataset_selector()
    if ds:
        df = ds["data"]
        cols = list(df.columns)
        chart_type = st.selectbox("Chart type", ["Bar","Line","Scatter","Histogram","Box","Correlation heatmap"])
        if chart_type == "Correlation heatmap":
            numeric = df.select_dtypes("number").columns.tolist()
            if len(numeric) >= 2:
                import plotly.express as px
                st.plotly_chart(px.imshow(df[numeric].corr(), text_auto=".2f", aspect="auto", title="Correlation matrix"), use_container_width=True)
            else: st.warning("At least two numeric columns are required.")
        else:
            x = st.selectbox("X axis", cols, index=0)
            y_options = [c for c in cols if c != x]
            y = st.selectbox("Y axis", y_options) if y_options else None
            if st.button("Generate chart", type="primary"):
                try: st.plotly_chart(make_chart(df, chart_type, x, y), use_container_width=True)
                except Exception as e: st.error(str(e))

elif page == "Machine Learning":
    st.title("Machine Learning & Forecasting")
    ds = dataset_selector()
    if ds:
        df = ds["data"]
        workflow = st.radio("Workflow", ["Regression", "Classification", "Time-series forecast"], horizontal=True)
        if workflow == "Regression":
            numeric = df.select_dtypes("number").columns.tolist()
            if len(numeric) < 2:
                st.warning("At least two numeric columns are required for regression.")
            else:
                target = st.selectbox("Numeric target", numeric, key="reg_target")
                features = st.multiselect("Numeric features", [c for c in numeric if c != target],
                                          default=[c for c in numeric if c != target][:5], key="reg_features")
                model_kind = st.selectbox("Regression model", ["Linear Regression", "Ridge Regression", "Random Forest Regressor"])
                test_size = st.slider("Test set proportion", .1, .4, .2, .05, key="reg_test")
                if st.button("Train regression model", type="primary"):
                    try:
                        st.session_state.model = train_model(df, target, features, model_kind, test_size)
                        st.success("Model trained and evaluated on a holdout test set.")
                    except Exception as e: st.error(str(e))
                outcome = st.session_state.model
                if outcome and outcome.get("kind", "regression") == "regression" and outcome.get("target") == target:
                    cols = st.columns(len(outcome["metrics"]))
                    for col,(metric,val) in zip(cols, outcome["metrics"].items()): col.metric(metric, f"{val:.4f}")
                    st.dataframe(outcome["importance"], use_container_width=True, hide_index=True)
                    values = {}
                    if features:
                        st.subheader("Prediction")
                        input_cols = st.columns(min(3, len(features)))
                        for i,feature in enumerate(features):
                            with input_cols[i % len(input_cols)]:
                                values[feature] = st.number_input(feature, value=float(df[feature].median()), key=f"reg_pred_{feature}")
                        if st.button("Predict target"):
                            st.success(f"Predicted {target}: {predict_one(outcome, values):,.4f}")
        elif workflow == "Classification":
            target_candidates = [c for c in df.columns if 2 <= df[c].nunique(dropna=True) <= 30]
            if not target_candidates:
                st.warning("No suitable categorical or low-cardinality target column was found.")
            else:
                target = st.selectbox("Class target", target_candidates, key="clf_target")
                numeric = df.select_dtypes("number").columns.tolist()
                features = st.multiselect("Numeric features", [c for c in numeric if c != target],
                                          default=[c for c in numeric if c != target][:5], key="clf_features")
                model_kind = st.selectbox("Classifier", ["Random Forest Classifier", "Logistic Regression"])
                test_size = st.slider("Test set proportion", .1, .4, .2, .05, key="clf_test")
                if st.button("Train classifier", type="primary"):
                    try:
                        st.session_state.model = train_classifier(df, target, features, model_kind, test_size)
                        st.success("Classifier trained and evaluated on a stratified holdout test set.")
                    except Exception as e: st.error(str(e))
                outcome = st.session_state.model
                if outcome and outcome.get("kind") == "classification" and outcome.get("target") == target:
                    cols = st.columns(len(outcome["metrics"]))
                    for col,(metric,val) in zip(cols, outcome["metrics"].items()): col.metric(metric, f"{val:.4f}")
                    st.subheader("Confusion matrix")
                    st.dataframe(outcome["confusion"], use_container_width=True)
                    st.subheader("Feature importance")
                    st.dataframe(outcome["importance"], use_container_width=True, hide_index=True)
                    st.caption(f"Classes: {', '.join(map(str, outcome['encoder'].classes_))}")
                    values = {}
                    if features:
                        input_cols = st.columns(min(3, len(features)))
                        for i,feature in enumerate(features):
                            with input_cols[i % len(input_cols)]:
                                values[feature] = st.number_input(feature, value=float(df[feature].median()), key=f"clf_pred_{feature}")
                        if st.button("Predict class"):
                            st.success(f"Predicted class: {predict_one(outcome, values)}")
        else:
            date_candidates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) or
                               pd.to_datetime(df[c], errors="coerce").notna().mean() > .8]
            numeric = df.select_dtypes("number").columns.tolist()
            if not date_candidates or not numeric:
                st.warning("Forecasting requires a date-like column and at least one numeric measure.")
            else:
                date_col = st.selectbox("Date column", date_candidates)
                value_col = st.selectbox("Measure to forecast", numeric)
                periods = st.slider("Forecast periods", 1, 24, 6)
                if st.button("Generate exploratory forecast", type="primary"):
                    try:
                        result = forecast_series(df, date_col, value_col, periods)
                        import plotly.graph_objects as go
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=result["history"][date_col], y=result["history"][value_col], mode="lines+markers", name="Observed"))
                        fig.add_trace(go.Scatter(x=result["fitted"][date_col], y=result["fitted"]["Trend fit"], mode="lines", name="In-sample linear trend"))
                        fig.add_trace(go.Scatter(x=result["forecast"][date_col], y=result["forecast"]["Forecast"], mode="lines+markers", name="Exploratory forecast", line={"dash":"dash"}))
                        st.plotly_chart(fig, use_container_width=True)
                        st.metric("In-sample trend MAE", f'{result["mae_in_sample"]:.4f}')
                        st.dataframe(result["forecast"], use_container_width=True, hide_index=True)
                        st.download_button("Download forecast CSV", result["forecast"].to_csv(index=False).encode(),
                                           file_name="data_made_simple_forecast.csv", mime="text/csv")
                        st.caption("Simple linear-trend baseline, not a validated production forecasting model. Assumes equally spaced observations.")
                    except Exception as e: st.error(str(e))

elif page == "AI Assistant":
    st.title("AI Data Assistant")
    ds = dataset_selector()
    if ds:
        has_ai_key = bool(configured_secret("ABACUSAI_API_KEY"))
        if has_ai_key:
            st.caption("Abacus AI is enabled. The external provider receives a compact dataset profile and sample, not the full uploaded file.")
        else:
            st.info("Local assistant mode is active. Questions are answered with Python and pandas calculations; no API key or external AI service is required.")
        question = st.text_area("Ask a question about your dataset",
                                placeholder="e.g. Which columns have the most missing values?")
        if st.button("Ask assistant", type="primary", disabled=not question.strip()):
            try:
                with st.spinner("Analyzing your dataset..."):
                    answer = ask_abacus(ds["name"], ds["data"], question)
                st.markdown(answer)
                save_query(ds["name"], question, answer)
                from src.supabase_backend import configured as cloud_configured, current_user as cloud_user
                if cloud_configured() and cloud_user() and ds.get("cloud_id"):
                    from src.supabase_backend import save_query as save_cloud_query
                    save_cloud_query(ds["cloud_id"], question, answer)
            except Exception as e:
                st.error(f"Assistant could not complete this request: {e}")

elif page == "Reports & Downloads":
    st.title("Reports & Downloads")
    st.caption("Generate export-ready analysis reports and manage saved copies in your private workspace.")
    ds = dataset_selector()
    if ds:
        report = build_report(ds["name"], ds["data"])
        st.markdown(report)
        st.download_button("Download report (Markdown)", report.encode(), file_name="data_made_simple_report.md")
        c1,c2 = st.columns(2)
        c1.download_button("Download Excel workbook", make_excel_bytes(ds["data"]), file_name="data_made_simple_analysis.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        c2.download_button("Download PDF report", make_pdf_bytes(ds["name"], ds["data"]),
                           file_name="data_made_simple_report.pdf", mime="application/pdf")
        from src.supabase_backend import configured as cloud_configured, current_user as cloud_user
        if cloud_configured() and cloud_user() and ds.get("cloud_id"):
            with st.expander("Save report to your private workspace"):
                report_name = st.text_input("Report name", value=f'{ds["name"]} analysis report')
                report_description = st.text_input("Description", value="Dataset profile and descriptive statistics")
                if st.button("Save report", type="primary"):
                    try:
                        from src.supabase_backend import save_report
                        saved = save_report(report_name.strip(), report_description.strip(), report, ds["cloud_id"])
                        st.success(f"Saved report: {saved.get('name', report_name)}")
                    except Exception as save_error:
                        st.error(f"Could not save report: {save_error}")
    from src.supabase_backend import configured as cloud_configured, current_user as cloud_user
    if cloud_configured() and cloud_user():
        st.subheader("Saved reports")
        try:
            from src.supabase_backend import list_reports, delete_report
            saved_reports = list_reports()
            if saved_reports:
                for item in saved_reports:
                    with st.expander(f'{item.get("name","Untitled report")} · {item.get("status","draft")}'):
                        st.caption(item.get("description") or "No description")
                        st.download_button(
                            "Download saved Markdown",
                            (item.get("content") or "").encode("utf-8"),
                            file_name=f'{item.get("name","report").replace(" ","_")}.md',
                            key=f'download_saved_report_{item["id"]}',
                        )
                        if st.button("Delete saved report", key=f'delete_saved_report_{item["id"]}'):
                            delete_report(item["id"])
                            st.success("Saved report deleted.")
                            st.rerun()
            else:
                st.info("No saved reports yet.")
        except Exception as report_error:
            st.error(f"Could not load saved reports: {report_error}")


elif page == "Administration":
    st.title("Administration")
    from src.supabase_backend import current_role, list_users_admin, update_user_role
    if current_role() != "ADMIN":
        st.error("Administrator access required.")
    else:
        st.caption("Manage registered accounts and workspace roles.")
        try:
            users = list_users_admin()
            if users:
                st.dataframe(users, use_container_width=True, hide_index=True)
                user_ids = [u["id"] for u in users]
                selected_user = st.selectbox("Select account", user_ids,
                    format_func=lambda uid: next((u.get("full_name") or uid for u in users if u["id"] == uid), uid))
                role_options = ["ADMIN", "ANALYST", "VIEWER"]
                current = next((u["role"] for u in users if u["id"] == selected_user), "ANALYST")
                new_role = st.selectbox("New role", role_options, index=role_options.index(current))
                if st.button("Update user role", type="primary"):
                    update_user_role(selected_user, new_role)
                    st.success("Role updated.")
                    st.rerun()
            else:
                st.info("No registered users found.")
        except Exception as e:
            st.error(f"Could not load administration data: {e}")

elif page == "Settings":
    st.title("Settings")
    st.subheader("Appearance")
    st.write("Choose a colour palette for the workspace. The theme applies immediately to the current session.")
    st.write(f"Current theme: **{st.session_state.dm_theme}**. Change it anytime using the Appearance selector in the sidebar.")
    st.caption("Available themes: Light, Dark, Forest, Ocean and Violet.")
    st.subheader("AI provider")
    st.write("Built-in local assistant: Python and pandas calculations; works without an API key.")
    st.write("Optional external provider: Abacus AI Chat Completions API for broader natural-language assistance.")
    st.code("ABACUSAI_API_KEY=your_api_key", language="bash")
    st.subheader("Managed backend")
    st.write("Optional production backend: Supabase Auth + PostgreSQL + private object storage.")
    st.code("SUPABASE_URL = \"https://YOUR_PROJECT.supabase.co\"\nSUPABASE_ANON_KEY = \"YOUR_SUPABASE_ANON_KEY\"", language="toml")
    st.write("Run `supabase/schema.sql` in the Supabase SQL Editor, then add the two values to Streamlit Community Cloud Secrets.")
    st.subheader("Data handling")
    st.write("Without Supabase, uploads are session-local. With Supabase configured and a signed-in account, uploaded originals and dataset metadata are stored in a private user-scoped bucket and database.")
    st.warning("The Supabase integration is optional and has not been validated against a live project. Review authentication, Row Level Security and Storage policies before production use.")
    st.subheader("Application")
    st.write("Data Made Simple · Data analytics workspace")
