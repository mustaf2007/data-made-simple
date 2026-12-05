import csv
from io import BytesIO

import pandas as pd


def _csv_delimiter(sample: str) -> str:
    """Infer a common CSV delimiter, defaulting to comma when uncertain."""
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
    except csv.Error:
        return ","


def load_dataset(uploaded_file):
    """Load CSV/Excel uploads with a transparent malformed-CSV recovery path."""
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        raw = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
        last_error = None
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                sample = raw[:65536].decode(encoding)
                delimiter = _csv_delimiter(sample)
                try:
                    return pd.read_csv(BytesIO(raw), encoding=encoding, sep=delimiter)
                except pd.errors.ParserError:
                    try:
                        return pd.read_csv(BytesIO(raw), encoding=encoding,
                                           sep=delimiter, engine="python")
                    except (pd.errors.ParserError, ValueError) as parse_error:
                        last_error = parse_error
                        skipped = []
                        recovered = pd.read_csv(
                            BytesIO(raw), encoding=encoding, sep=delimiter,
                            engine="python",
                            on_bad_lines=lambda row: skipped.append(row) or None,
                        )
                        if skipped:
                            recovered.attrs["load_warnings"] = [
                                f"Recovered the dataset by skipping {len(skipped)} malformed row(s). "
                                "Review the original CSV because some records were not imported."
                            ]
                        return recovered
            except UnicodeDecodeError as decode_error:
                last_error = decode_error
                continue
        raise ValueError(f"Unable to decode or parse this CSV file: {last_error}") from last_error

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
