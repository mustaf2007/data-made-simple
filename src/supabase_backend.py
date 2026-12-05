import os
import re
import json
import streamlit as st
import pandas as pd
from supabase import create_client, Client

def configured():
    try:
        url = st.secrets.get("SUPABASE_URL", os.getenv("SUPABASE_URL", ""))
        key = st.secrets.get("SUPABASE_ANON_KEY", os.getenv("SUPABASE_ANON_KEY", ""))
    except Exception:
        url, key = os.getenv("SUPABASE_URL", ""), os.getenv("SUPABASE_ANON_KEY", "")
    return bool(url and key)

def _credentials():
    try:
        url = st.secrets.get("SUPABASE_URL", os.getenv("SUPABASE_URL", ""))
        key = st.secrets.get("SUPABASE_ANON_KEY", os.getenv("SUPABASE_ANON_KEY", ""))
    except Exception:
        url, key = os.getenv("SUPABASE_URL", ""), os.getenv("SUPABASE_ANON_KEY", "")
    if not url or not key:
        raise RuntimeError("Supabase is not configured. Set SUPABASE_URL and SUPABASE_ANON_KEY.")
    return url, key

def client():
    url, key = _credentials()
    c = create_client(url, key)
    token = st.session_state.get("supabase_access_token")
    refresh = st.session_state.get("supabase_refresh_token")
    if token and refresh:
        try:
            c.auth.set_session(token, refresh)
        except Exception:
            st.session_state.pop("supabase_access_token", None)
            st.session_state.pop("supabase_refresh_token", None)
            st.session_state.pop("supabase_user", None)
            raise RuntimeError("Your session expired. Please sign in again.")
    return c

def sign_up(email, password, name):
    c = client()
    result = c.auth.sign_up({"email": email, "password": password,
                             "options": {"data": {"full_name": name}}})
    return result

def sign_in(email, password):
    c = client()
    result = c.auth.sign_in_with_password({"email": email, "password": password})
    session = result.session
    user = result.user
    if not session or not user:
        raise RuntimeError("Sign-in did not return an active session. Check email verification settings.")
    st.session_state["supabase_access_token"] = session.access_token
    st.session_state["supabase_refresh_token"] = session.refresh_token
    st.session_state["supabase_user"] = {"id": user.id, "email": user.email}
    profile = c.table("profiles").select("full_name,role").eq("id", user.id).maybe_single().execute()
    st.session_state["supabase_profile"] = profile.data or {"full_name": "", "role": "ANALYST"}
    return user

def sign_out():
    try:
        client().auth.sign_out()
    except Exception:
        pass
    for key in ("supabase_access_token", "supabase_refresh_token", "supabase_user", "supabase_profile"):
        st.session_state.pop(key, None)

def current_user():
    return st.session_state.get("supabase_user")

def current_role():
    profile = st.session_state.get("supabase_profile") or {}
    return profile.get("role", "ANALYST").upper()

def upload_dataset(name, raw_bytes, df):
    c = client()
    user = current_user()
    if not user:
        raise RuntimeError("Sign in before saving datasets.")
    safe_name = re_safe(name)
    path = f'{user["id"]}/{__import__("uuid").uuid4().hex}_{safe_name}'
    bucket = "data-made-simple-datasets"
    c.storage.from_(bucket).upload(path, raw_bytes, {"content-type": "application/octet-stream", "upsert": "false"})
    columns = [{"name": str(col), "type": str(df[col].dtype),
                "missing": int(df[col].isna().sum()), "unique": int(df[col].nunique(dropna=True))}
               for col in df.columns]
    stats = df.describe(include="all").replace({float("nan"): None}).to_dict() if len(df.columns) else {}
    record = {
        "user_id": user["id"], "name": name, "file_name": name,
        "file_type": name.rsplit(".", 1)[-1].lower() if "." in name else "unknown",
        "file_size": len(raw_bytes), "storage_path": path,
        "row_count": len(df), "column_count": len(df.columns),
        "columns": columns, "stats_json": json_safe(stats),
        "sample_data": json_safe(df.head(100).replace({float("nan"): None}).to_dict(orient="records")),
        "status": "ready",
    }
    try:
        response = c.table("datasets").insert(record).execute()
        return response.data[0] if response.data else record
    except Exception:
        c.storage.from_(bucket).remove([path])
        raise

def list_datasets():
    user = current_user()
    if not user: return []
    return client().table("datasets").select(
        "id,name,file_name,file_type,file_size,row_count,column_count,status,created_at"
    ).eq("user_id", user["id"]).order("created_at", desc=True).execute().data or []

def save_query(dataset_id, question, answer):
    user = current_user()
    if not user: return
    client().table("queries").insert({
        "user_id": user["id"], "dataset_id": dataset_id,
        "question_text": question, "answer_text": answer
    }).execute()


def restore_dataset(dataset_id):
    """Restore one private dataset file belonging to the current user."""
    user = current_user()
    if not user:
        raise RuntimeError("Sign in before restoring cloud datasets.")
    record = client().table("datasets").select("*").eq(
        "id", dataset_id
    ).eq("user_id", user["id"]).single().execute().data
    if not record:
        raise RuntimeError("The requested dataset was not found.")
    raw_bytes = client().storage.from_("data-made-simple-datasets").download(
        record["storage_path"]
    )
    return record, raw_bytes


def save_report(name, description, content, dataset_id=None):
    user = current_user()
    if not user:
        raise RuntimeError("Sign in before saving reports.")
    payload = {
        "user_id": user["id"], "name": name, "description": description,
        "content": content, "dataset_id": dataset_id, "status": "generated",
    }
    result = client().table("reports").insert(payload).execute()
    return result.data[0] if result.data else payload


def list_reports():
    user = current_user()
    if not user:
        return []
    return client().table("reports").select(
        "id,name,description,status,dataset_id,created_at,content"
    ).eq("user_id", user["id"]).order("created_at", desc=True).execute().data or []


def delete_report(report_id):
    user = current_user()
    if not user:
        raise RuntimeError("Sign in before deleting reports.")
    return client().table("reports").delete().eq(
        "id", report_id
    ).eq("user_id", user["id"]).execute()


def save_dashboard(name, description, dataset_ids, config):
    user = current_user()
    if not user:
        raise RuntimeError("Sign in before saving dashboards.")
    payload = {
        "user_id": user["id"], "name": name, "description": description,
        "dataset_ids": dataset_ids, "config": json_safe(config),
    }
    result = client().table("dashboards").insert(payload).execute()
    return result.data[0] if result.data else payload


def list_dashboards():
    user = current_user()
    if not user:
        return []
    return client().table("dashboards").select(
        "id,name,description,dataset_ids,config,created_at"
    ).eq("user_id", user["id"]).order("created_at", desc=True).execute().data or []


def delete_dashboard(dashboard_id):
    user = current_user()
    if not user:
        raise RuntimeError("Sign in before deleting dashboards.")
    return client().table("dashboards").delete().eq(
        "id", dashboard_id
    ).eq("user_id", user["id"]).execute()


def list_users_admin():
    if current_role() != "ADMIN":
        raise PermissionError("Administrator role required.")
    return client().table("profiles").select("id,full_name,role,created_at").order("created_at", desc=True).execute().data or []

def update_user_role(user_id, role):
    if current_role() != "ADMIN":
        raise PermissionError("Administrator role required.")
    if role not in ("ADMIN", "ANALYST", "VIEWER"):
        raise ValueError("Invalid role.")
    return client().table("profiles").update({"role": role}).eq("id", user_id).execute()

def re_safe(value):
    import re
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)[:150] or "dataset"

def json_safe(value):
    import json
    return json.loads(json.dumps(value, default=str))
