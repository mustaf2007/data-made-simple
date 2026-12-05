import os, json
import pandas as pd
import requests

def ask_abacus(dataset_name, df, question):
    key = os.getenv("ABACUSAI_API_KEY")
    try:
        import streamlit as st
        key = key or st.secrets.get("ABACUSAI_API_KEY", "")
    except Exception: pass
    if not key: raise RuntimeError("ABACUSAI_API_KEY is not configured.")
    profile = {"columns": [{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns],
               "shape": [int(df.shape[0]), int(df.shape[1])],
               "sample": df.head(8).replace({float("nan"): None}).to_dict(orient="records"),
               "numeric_summary": df.describe().replace({float("nan"): None}).to_dict() if len(df.select_dtypes("number").columns) else {}}
    payload = {"model": "gpt-5.4-mini", "messages": [
        {"role":"system","content":"You are a careful data analyst. Use only the supplied dataset profile and sample. State limitations; do not invent calculations. Recommend exact calculations when sample data is insufficient."},
        {"role":"user","content":f"Dataset: {dataset_name}\nProfile: {json.dumps(profile, default=str)}\nQuestion: {question}"}
    ], "stream": False, "max_tokens": 1800}
    response = requests.post("https://apps.abacus.ai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type":"application/json"},
        json=payload, timeout=60)
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]
