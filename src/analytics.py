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



def _anomaly_investigation(df, limit=20):
    """Return row-level evidence for common anomalies without changing the source."""
    records = []

    date_col = next((c for c in df.columns if str(c).lower() in {"date", "datetime", "timestamp"}), None)
    price_col = next((c for c in df.columns if str(c).lower() in {"price", "close", "adj close", "adj_close"}), None)
    volume_col = next((c for c in df.columns if "cvol" in str(c).lower() or "volume" in str(c).lower()), None)

    def add(category, idx, column, value, details, severity="Review"):
        date_value = df.at[idx, date_col] if date_col is not None and idx in df.index else None
        records.append({
            "Finding": category,
            "Row index": str(idx),
            "Date": "" if pd.isna(date_value) else str(date_value),
            "Column": str(column),
            "Value": value,
            "Details": details,
            "Severity": severity,
        })

    # Negative volume: report exact source row and value.
    if volume_col is not None:
        volume = pd.to_numeric(df[volume_col], errors="coerce")
        for idx, value in volume[volume < 0].items():
            add("Negative volume", idx, volume_col, value,
                "Negative volume is unusual; verify against the source record.", "High")

    # Exact duplicate groups: include representative rows and note missing dates.
    duplicate_mask = df.duplicated(keep=False)
    duplicate_rows = df.loc[duplicate_mask]
    if not duplicate_rows.empty:
        shown = duplicate_rows.head(limit)
        for idx, row in shown.iterrows():
            missing_date = date_col is not None and pd.isna(row[date_col])
            details = "Exact duplicate row; inspect the full record before removal."
            if missing_date:
                details += " Date is missing, so it is excluded from parsed duplicate-date counts."
            add("Exact duplicate row", idx, "Entire row", "Duplicate",
                details, "High")

    # Numeric extremes: rank by distance from the median, which is more useful
    # than treating every IQR flag as an error.
    candidate_cols = []
    if price_col is not None:
        candidate_cols.append(price_col)
    candidate_cols.extend(
        c for c in df.select_dtypes(include="number").columns
        if c not in candidate_cols and any(t in str(c).lower() for t in ("change", "return"))
    )
    for col in candidate_cols:
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(values) < 4:
            continue
        median = values.median()
        extreme = (values - median).abs().nlargest(limit)
        for idx, distance in extreme.items():
            value = values.loc[idx]
            add("Extreme observation", idx, col, value,
                f"Distance from column median ({median:.6g}) is {distance:.6g}; statistical flag, not a confirmed error.")

    # Independently calculate close-to-close simple returns and compare both
    # percentage-point and fractional interpretations of the supplied field.
    return_col = next((c for c in df.columns if str(c).strip().lower() in {"% return", "return %", "daily return %"}), None)
    if date_col is not None and price_col is not None and return_col is not None:
        work = pd.DataFrame({
            "_date": pd.to_datetime(df[date_col], errors="coerce"),
            "_price": pd.to_numeric(df[price_col], errors="coerce"),
            "_existing": pd.to_numeric(df[return_col], errors="coerce"),
            "_row": df.index,
        }).dropna(subset=["_date", "_price"]).sort_values("_date")
        work = work.drop_duplicates(subset=["_date"], keep="last")
        work["_calculated_pct"] = work["_price"].pct_change() * 100
        compare = work.dropna(subset=["_calculated_pct", "_existing"]).copy()
        if not compare.empty:
            pct_error = (compare["_existing"] - compare["_calculated_pct"]).abs()
            fractional_error = (compare["_existing"] * 100 - compare["_calculated_pct"]).abs()
            use_fractional = fractional_error.median() < pct_error.median()
            compare["_error"] = fractional_error if use_fractional else pct_error
            compare["_existing_pct"] = compare["_existing"] * (100 if use_fractional else 1)
            compare["_scale"] = "existing return interpreted as fraction" if use_fractional else "existing return interpreted as percent"
            mismatches = compare[compare["_error"] > 0.05]
            if mismatches.empty:
                records.append({
                    "Finding": "Return validation", "Row index": "—", "Date": "",
                    "Column": return_col, "Value": "No material mismatch",
                    "Details": f"No differences above 0.05 percentage points across {len(compare)} comparable observations; {compare['_scale'].iloc[0]}.",
                    "Severity": "Informational",
                })
            else:
                worst = mismatches.nlargest(limit, "_error")
                for _, item in worst.iterrows():
                    idx = item["_row"]
                    add("Return discrepancy", idx, return_col, item["_existing"],
                        f"Calculated close-to-close return: {item['_calculated_pct']:.6g}%; "
                        f"existing value interpreted as {item['_scale']}: {item['_existing_pct']:.6g}%; "
                        f"absolute difference: {item['_error']:.6g} percentage points.", "High")

    result = pd.DataFrame(records, columns=[
        "Finding", "Row index", "Date", "Column", "Value", "Details", "Severity"
    ])
    return result


def _is_detailed_investigation_request(question):
    q = question.lower()
    detailed_markers = (
        "detailed investigation", "investigate anomalies", "exact row",
        "most extreme", "negative cvol", "return validation",
        "compare existing", "row-level", "show examples of",
    )
    return any(marker in q for marker in detailed_markers)

def run_analysis(df, question):
    q = question.lower()
    numeric = df.select_dtypes("number")

    # Specific row-level investigations must take priority over aggregate quality summaries.
    if _is_detailed_investigation_request(question):
        table = _anomaly_investigation(df)
        return {
            "answer": ("Detailed anomaly investigation completed using the active dataframe. "
                       "The table provides row-level evidence; extreme observations are statistical flags, "
                       "not confirmed errors. Return comparisons use consecutive valid prices sorted by date. "
                       "The existing return scale is inferred by comparing percentage and fractional interpretations. "
                       "The source dataframe was not modified."),
            "table": table,
            "chart": None,
        }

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
