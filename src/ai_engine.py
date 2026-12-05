import os
import json

import pandas as pd
import requests

from src.analytics import run_analysis


def _configured_api_key():
    key = os.getenv("ABACUSAI_API_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st
        return str(st.secrets.get("ABACUSAI_API_KEY", "")).strip()
    except Exception:
        return ""


def _local_answer(dataset_name, df, question, reason=None):
    """Answer supported questions using deterministic local dataframe calculations."""
    q = question.lower().strip()
    prefix = "**Local dataset assistant** — results below are calculated directly from the active dataset."
    if reason:
        prefix += f"\n\n*External AI is unavailable ({reason}); using local analysis instead.*"

    if any(term in q for term in ["column names", "list columns", "list the columns", "what columns", "which columns", "variables"]):
        rows = "\n".join(f"- **{column}** ({df[column].dtype})" for column in df.columns)
        return f"{prefix}\n\n**{dataset_name}: {len(df):,} rows × {len(df.columns):,} columns**\n\n{rows}"

    if any(term in q for term in ["how many rows", "number of rows", "dataset size", "shape", "how large"]):
        return f"{prefix}\n\n**{dataset_name}** contains **{len(df):,} rows** and **{len(df.columns):,} columns**."

    if any(term in q for term in ["data type", "dtypes", "column type", "types of columns"]):
        table = pd.DataFrame({"Column": df.columns.astype(str), "Data type": df.dtypes.astype(str).values,
                              "Non-missing values": df.notna().sum().values})
        return f"{prefix}\n\n{table.to_markdown(index=False)}"

    result = run_analysis(df, question)
    answer = result.get("answer", "I could not calculate an answer for that question.")
    table = result.get("table")
    if table is not None:
        answer += "\n\n" + table.to_markdown()
    chart = result.get("chart")
    if chart is not None:
        answer += "\n\nA chart is available in the Data Analysis workspace."
    return f"{prefix}\n\n{answer}"


def ask_abacus(dataset_name, df, question):
    """Use Abacus AI when configured; otherwise answer supported questions locally."""
    key = _configured_api_key()
    if not key:
        return _local_answer(dataset_name, df, question)

    profile = {
        "columns": [{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns],
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "sample": df.head(8).replace({float("nan"): None}).to_dict(orient="records"),
        "numeric_summary": df.describe().replace({float("nan"): None}).to_dict()
        if len(df.select_dtypes("number").columns) else {},
    }
    payload = {
        "model": "gpt-5.4-mini",
        "messages": [
            {"role": "system", "content": "You are a careful data analyst. Use only the supplied dataset profile and sample. State limitations; do not invent calculations. Recommend exact calculations when sample data is insufficient."},
            {"role": "user", "content": f"Dataset: {dataset_name}\nProfile: {json.dumps(profile, default=str)}\nQuestion: {question}"},
        ],
        "stream": False,
        "max_tokens": 1800,
    }
    try:
        response = requests.post(
            "https://apps.abacus.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]
    except Exception as exc:
        # Keep core assistant functionality available if the optional provider fails.
        return _local_answer(dataset_name, df, question, reason=str(exc))
