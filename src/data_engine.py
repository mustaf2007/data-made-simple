import pandas as pd

def load_dataset(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        try: return pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin-1")
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file format.")

def profile_dataset(df):
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append({
            "Column": str(col), "Data type": str(s.dtype),
            "Missing": int(s.isna().sum()), "Missing %": round(float(s.isna().mean()*100), 2),
            "Unique": int(s.nunique(dropna=True))
        })
    return {"columns": pd.DataFrame(rows)}

def clean_dataset(df, drop_duplicates=False, drop_missing=False):
    result = df.copy()
    if drop_duplicates: result = result.drop_duplicates()
    if drop_missing: result = result.dropna()
    return result
