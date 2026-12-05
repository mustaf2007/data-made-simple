import csv
import re
from io import BytesIO

import pandas as pd


def _csv_delimiter(sample: str) -> str:
    """Infer a common CSV delimiter, defaulting to comma when uncertain."""
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
    except csv.Error:
        return ","


def _parse_localized_number(value):
    """Parse common decimal-comma and thousands-separated numeric strings."""
    if pd.isna(value):
        return float("nan")
    text = str(value).strip().replace("\u00a0", "").replace(" ", "")
    if not text:
        return float("nan")
    # Remove common display-only symbols while retaining sign and separators.
    text = text.replace("%", "").replace("$", "").replace("€", "").replace("£", "")
    text = re.sub(r"^[+]", "", text)
    if not re.fullmatch(r"-?[0-9.,']+", text):
        return None
    text = text.replace("'", "")
    if "," in text and "." in text:
        # The rightmost separator is treated as the decimal mark.
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        tail = text.rsplit(",", 1)[1]
        if len(tail) in (1, 2):
            text = text.replace(",", ".")
        else:
            text = text.replace(",", "")
    elif text.count(".") > 1:
        parts = text.split(".")
        text = "".join(parts[:-1]) + "." + parts[-1]
    try:
        return float(text)
    except ValueError:
        return None


def normalize_dataframe_types(df, threshold=0.85):
    """Infer datetime and numeric text columns without forcing categorical fields."""
    result = df.copy()
    report = []
    for column in result.columns:
        series = result[column]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
            continue
        non_missing = series.dropna()
        if non_missing.empty:
            continue

        name = str(column).strip().lower()
        date_like_name = any(token in name for token in ("date", "time", "timestamp"))
        if date_like_name:
            parsed_dates = pd.to_datetime(series, errors="coerce", dayfirst=False)
            ratio = parsed_dates.notna().sum() / len(non_missing)
            if ratio >= threshold:
                result[column] = parsed_dates
                report.append({"Column": str(column), "From": str(series.dtype),
                               "To": "datetime64[ns]", "Converted": int(parsed_dates.notna().sum())})
                continue

        parsed = series.map(_parse_localized_number)
        valid_ratio = parsed.notna().sum() / len(non_missing)
        # Avoid converting identifiers or low-cardinality category codes.
        if valid_ratio >= threshold:
            result[column] = pd.to_numeric(parsed, errors="coerce")
            report.append({"Column": str(column), "From": str(series.dtype),
                           "To": str(result[column].dtype), "Converted": int(result[column].notna().sum())})
    result.attrs.update(df.attrs)
    result.attrs["type_conversion_report"] = report
    return result


def load_dataset(uploaded_file):
    """Load CSV/Excel uploads and normalize inferable date/numeric columns."""
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        raw = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
        last_error = None
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                sample = raw[:65536].decode(encoding)
                if not sample.strip():
                    raise ValueError("The uploaded CSV is empty.")
                delimiter = _csv_delimiter(sample)
                try:
                    df = pd.read_csv(BytesIO(raw), encoding=encoding, sep=delimiter, skip_blank_lines=False, skipinitialspace=False)
                except pd.errors.ParserError:
                    try:
                        df = pd.read_csv(BytesIO(raw), encoding=encoding, sep=delimiter, engine="python", skip_blank_lines=False, skipinitialspace=False)
                    except (pd.errors.ParserError, ValueError) as parse_error:
                        last_error = parse_error
                        skipped = []
                        df = pd.read_csv(BytesIO(raw), encoding=encoding, sep=delimiter,
                                         engine="python", skip_blank_lines=False, skipinitialspace=False, on_bad_lines=lambda row: skipped.append(row) or None)
                        if skipped:
                            df.attrs["load_warnings"] = [
                                f"Recovered the dataset by skipping {len(skipped)} malformed row(s). Review the original CSV."
                            ]
                return normalize_dataframe_types(df)
            except UnicodeDecodeError as decode_error:
                last_error = decode_error
                continue
        raise ValueError(f"Unable to decode or parse this CSV file: {last_error}") from last_error

    if name.endswith((".xlsx", ".xls")):
        return normalize_dataframe_types(pd.read_excel(uploaded_file))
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
    if drop_duplicates:
        result = result.drop_duplicates()
    if drop_missing:
        result = result.dropna()
    return result
