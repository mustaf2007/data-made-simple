import pandas as pd
import plotly.express as px


def _quality_report(df):
    """Return deterministic data-quality checks without modifying the input."""
    duplicate_rows = int(df.duplicated().sum())
    missing_total = int(df.isna().sum().sum())
    rows = [{
        "Check": "Missing cells",
        "Result": missing_total,
        "Details": f"{missing_total / max(df.size, 1) * 100:.2f}% of all cells",
    }, {
        "Check": "Duplicate rows",
        "Result": duplicate_rows,
        "Details": f"{duplicate_rows / max(len(df), 1) * 100:.2f}% of rows",
    }]

    date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])
                 or any(token in str(c).lower() for token in ("date", "time", "timestamp"))]
    for col in date_cols:
        dates = pd.to_datetime(df[col], errors="coerce")
        invalid = int((df[col].notna() & dates.isna()).sum())
        duplicate_dates = int(dates.dropna().duplicated().sum())
        rows.append({"Check": f"Invalid {col} values", "Result": invalid,
                     "Details": "Non-empty values that could not be parsed as dates"})
        rows.append({"Check": f"Duplicate {col} values", "Result": duplicate_dates,
                     "Details": "Repeated parsed dates; review before treating rows as independent observations"})
        valid_dates = dates.dropna().sort_values()
        if len(valid_dates) > 1:
            gaps = int((valid_dates.diff().dropna() > pd.Timedelta(days=1)).sum())
            rows.append({"Check": f"{col} calendar gaps", "Result": gaps,
                         "Details": "Intervals greater than one calendar day; weekends/holidays may explain them"})

    lower_names = {str(c).lower(): c for c in df.columns}
    price_cols = [c for c in df.columns if any(t in str(c).lower() for t in ("price", "open", "high", "low"))]
    volume_cols = [c for c in df.columns if any(t in str(c).lower() for t in ("volume", "cvol"))]
    for col in price_cols + volume_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        negative = int((values < 0).sum())
        rows.append({"Check": f"Negative values in {col}", "Result": negative,
                     "Details": "Potentially invalid for prices/volume; confirm the column's meaning"})
    high_col = next((c for c in df.columns if str(c).lower() == "high"), None)
    low_col = next((c for c in df.columns if str(c).lower() == "low"), None)
    if high_col is not None and low_col is not None:
        high = pd.to_numeric(df[high_col], errors="coerce")
        low = pd.to_numeric(df[low_col], errors="coerce")
        invalid_range = int((high.notna() & low.notna() & (high < low)).sum())
        rows.append({"Check": "High below Low", "Result": invalid_range,
                     "Details": "Rows where both values exist and High is less than Low"})

    outlier_cols = [c for c in df.select_dtypes("number").columns
                    if any(t in str(c).lower() for t in ("price", "cvol", "volume", "return", "change"))]
    for col in outlier_cols:
        values = df[col].dropna()
        if len(values) < 4:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        rows.append({"Check": f"IQR outliers in {col}", "Result": count,
                     "Details": "Values outside 1.5 × IQR fences; statistical flags, not confirmed errors"})

    return pd.DataFrame(rows)


def run_analysis(df, question):
    q = question.lower()
    numeric = df.select_dtypes("number")

    # Broad quality requests must be routed before individual missing-value requests.
    quality_terms = ["data quality", "quality check", "quality report", "investigate", "suspicious",
                     "outlier", "invalid date", "duplicate date", "high below low", "cleanliness"]
    if any(term in q for term in quality_terms):
        table = _quality_report(df)
        return {
            "answer": ("Data-quality checks completed on the active dataset. These are diagnostic flags, "
                       "not automatic corrections. Date gaps may reflect weekends or market holidays; "
                       "IQR outliers require contextual review. The source dataframe was not modified."),
            "table": table,
            "chart": None,
        }

    if any(w in q for w in ["missing", "null", "na"]):
        table = pd.DataFrame({"Missing": df.isna().sum(), "Missing %": (df.isna().mean()*100).round(2)})
        return {"answer": f"Dataset contains **{int(df.isna().sum().sum()):,} missing cells** across {len(df.columns)} columns.", "table": table, "chart": None}
    if any(w in q for w in ["correlation", "correlate", "related"]):
        if numeric.shape[1] < 2:
            return {"answer": "At least two numeric columns are needed to calculate correlations.", "table": None, "chart": None}
        corr = numeric.corr(numeric_only=True)
        pairs = corr.where(~(corr == 1)).stack().sort_values(key=lambda x: x.abs(), ascending=False)
        top = pairs[~pairs.index.map(lambda p: p[0] > p[1])].head(10)
        table = top.rename("Correlation").reset_index().rename(columns={"level_0":"Variable 1","level_1":"Variable 2"})
        return {"answer": "The strongest pairwise correlations are shown below. Correlation does not establish causation.", "table": table, "chart": None}
    if any(w in q for w in ["average", "mean", "describe", "summary", "statistics"]):
        if numeric.empty:
            return {"answer": "No numeric columns were detected.", "table": None, "chart": None}
        return {"answer": "Descriptive statistics for numeric variables:", "table": numeric.describe().T, "chart": None}
    if any(w in q for w in ["duplicate"]):
        return {"answer": f"The dataset contains **{int(df.duplicated().sum()):,} duplicate rows**.", "table": None, "chart": None}
    return {"answer": "I can calculate missing values, duplicates, descriptive statistics, numeric correlations and data-quality diagnostics (date parsing, duplicate dates, negative prices/volume, High/Low consistency and IQR outlier flags).", "table": None, "chart": None}


def make_chart(df, chart_type, x, y):
    if chart_type == "Histogram":
        return px.histogram(df, x=x, title=f"Distribution of {x}")
    if y is None:
        raise ValueError("Select a Y-axis column.")
    if chart_type == "Bar":
        return px.bar(df, x=x, y=y, title=f"{y} by {x}")
    if chart_type == "Line":
        return px.line(df, x=x, y=y, title=f"{y} over {x}")
    if chart_type == "Scatter":
        return px.scatter(df, x=x, y=y, title=f"{y} vs {x}")
    if chart_type == "Box":
        return px.box(df, x=x, y=y, title=f"{y} by {x}")
    raise ValueError("Unsupported chart type.")
