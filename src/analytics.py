import csv
import io
import re

import pandas as pd
import plotly.express as px


def _date_columns(df):
    """Use consistent date-column discovery across aggregate and row-level checks."""
    date_columns = []
    for col in df.columns:
        name = str(col).strip()
        normalized = re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower()
        # Duration/latency fields are not calendar dates, even when their
        # labels end in "time" (e.g. Processing Time or Runtime).
        duration_label = any(
            term in normalized
            for term in ("processing time", "runtime", "run time", "elapsed time",
                         "duration", "response time", "execution time", "latency")
        )
        has_date_token = re.search(
            r"(?i)(^|[^a-z])(date|datetime|timestamp)([^a-z]|$)", name
        ) is not None or re.search(
            r"(?<=[a-z])(Date|Datetime|Timestamp)(?=$|[^A-Za-z])", name
        ) is not None
        has_time_token = (
            re.search(r"(?i)(^|[^a-z])time([^a-z]|$)", name) is not None
            or re.search(r"(?<=[a-z])Time(?=$|[^A-Za-z])", name) is not None
        )
        if (pd.api.types.is_datetime64_any_dtype(df[col])
                or has_date_token
                or (has_time_token and not duration_label)):
            date_columns.append(col)
    return date_columns


def _primary_date_column(df):
    """Choose the observation date before ingestion or audit timestamps."""
    candidates = _date_columns(df)
    if not candidates:
        return None

    def rank(column):
        name = str(column).strip().lower().replace("_", " ")
        if name == "date":
            return 0
        if name in {"trading date", "trade date", "transaction date", "observation date"}:
            return 1
        if "trade date" in name or "transaction date" in name or "observation date" in name:
            return 2
        if "date" in name:
            return 3
        if name in {"datetime", "timestamp"}:
            return 4
        if "timestamp" in name or "datetime" in name or "time" in name:
            return 5
        return 6

    return min(candidates, key=rank)


def _parse_dates(values):
    """Parse mixed-format date strings without silently losing later formats."""
    try:
        return pd.to_datetime(values, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        # Compatibility fallback for pandas versions without format='mixed'.
        return pd.to_datetime(values, errors="coerce")


def _quality_report(df):
    """Return deterministic data-quality checks without modifying the input."""
    empty_rows = int(df.isna().all(axis=1).sum())
    nonempty = df.loc[~df.isna().all(axis=1)]
    duplicate_rows = int(nonempty.duplicated().sum())
    missing_total = int(df.isna().sum().sum())
    rows = [{
        "Check": "Missing cells",
        "Result": missing_total,
        "Details": f"{missing_total / max(df.size, 1) * 100:.2f}% of all cells",
    }, {
        "Check": "Completely empty rows",
        "Result": empty_rows,
        "Details": "Rows where every field is missing; reported separately and excluded from duplicate counts",
    }, {
        "Check": "Duplicate rows",
        "Result": duplicate_rows,
        "Details": f"{duplicate_rows / max(len(nonempty), 1) * 100:.2f}% of non-empty rows",
    }]

    date_cols = _date_columns(df)
    for col in date_cols:
        dates = _parse_dates(df[col])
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

    price_cols = [c for c in df.columns if any(t in str(c).lower() for t in ("price", "open", "high", "low"))]
    volume_cols = [c for c in df.columns if any(t in str(c).lower() for t in ("volume", "cvol"))]
    for col in price_cols + volume_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        negative = int((values < 0).sum())
        rows.append({"Check": f"Negative values in {col}", "Result": negative,
                     "Details": "Potentially invalid for prices/volume; confirm the column's meaning"})
    high_col = next((c for c in df.columns if str(c).strip().lower() == "high"), None)
    low_col = next((c for c in df.columns if str(c).strip().lower() == "low"), None)
    if high_col is not None and low_col is not None:
        high = pd.to_numeric(df[high_col], errors="coerce")
        low = pd.to_numeric(df[low_col], errors="coerce")
        invalid_range = int((high.notna() & low.notna() & (high < low)).sum())
        rows.append({"Check": "High below Low", "Result": invalid_range,
                     "Details": "Rows where both values exist and High is less than Low"})
        # Compare only unadjusted intraday fields with the raw High/Low range.
        # Adjusted close is on a different price basis and can legitimately sit
        # outside the unadjusted daily range after corporate-action adjustment.
        open_col = next((c for c in df.columns if str(c).strip().lower() == "open"), None)
        close_col = next((c for c in df.columns if str(c).strip().lower() in {"close", "price"}), None)
        for field_name, field_col in (("Open", open_col), ("Close/Price", close_col)):
            if field_col is None:
                continue
            field = pd.to_numeric(df[field_col], errors="coerce")
            outside = high.notna() & low.notna() & field.notna() & ((field > high) | (field < low))
            rows.append({
                "Check": f"{field_name} outside High-Low range",
                "Result": int(outside.sum()),
                "Details": f"Rows where {field_name} is outside the observed raw High/Low interval; adjusted-close fields are intentionally excluded",
            })

    # Raw price levels are non-stationary; avoid one full-history IQR fence.
    outlier_cols = [
        c for c in df.select_dtypes("number").columns
        if any(t in str(c).lower() for t in ("cvol", "volume", "return", "change"))
        and not any(t in str(c).lower() for t in ("cumulative", "cum_", "total return"))
    ]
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
    """Return row-level anomaly evidence without modifying the source dataframe.

    Row numbers are positional (1-based). Original index labels are carried
    separately so named/duplicate indexes and columns named 'index' are safe.
    Fully empty rows are reported separately and excluded from duplicate checks.
    """
    records = []
    work = df.reset_index(drop=True).copy()
    source_indices = list(df.index)

    date_col = _primary_date_column(df)
    # Prefer adjusted close for return validation when available; otherwise use
    # the best available close/price field.
    price_names = {str(c).strip().lower(): c for c in df.columns}
    price_col = next((price_names[name] for name in ("adj close", "adj_close", "adjusted close",
                                                       "adjusted_close", "close", "price")
                      if name in price_names), None)
    volume_col = next((c for c in df.columns if "cvol" in str(c).lower() or "volume" in str(c).lower()), None)
    change_col = next((c for c in df.columns if str(c).strip().lower() == "change"), None)
    return_col = next((c for c in df.columns if str(c).strip().lower() in {"% return", "return %", "daily return %"}), None)

    def add(category, pos, column, value, details, severity="Review"):
        row = work.iloc[pos]
        date_value = row[date_col] if date_col is not None else None
        records.append({
            "Finding": category,
            "Row": int(pos + 1),
            "Source index": str(source_indices[pos]),
            "Date": "" if date_value is None or pd.isna(date_value) else str(date_value),
            "Column": str(column),
            "Value": value,
            "Details": details,
            "Severity": severity,
        })

    empty_mask = df.isna().all(axis=1)
    empty_positions = [i for i, is_empty in enumerate(empty_mask.tolist()) if is_empty]
    if empty_positions:
        for pos in empty_positions[:limit]:
            add("Completely empty row", pos, "Entire row", "All fields missing",
                f"All {len(df.columns)} fields are missing. Total completely empty rows: {len(empty_positions)}. Excluded from exact-duplicate detection.",
                "Review")

    nonempty_positions = [i for i, is_empty in enumerate(empty_mask.tolist()) if not is_empty]
    if nonempty_positions:
        nonempty = df.iloc[nonempty_positions]
        duplicate_local = nonempty.duplicated(keep=False).tolist()
        duplicate_positions = [pos for pos, is_duplicate in zip(nonempty_positions, duplicate_local) if is_duplicate]
        for pos in duplicate_positions[:limit]:
            row = work.iloc[pos]
            record_values = {
                str(c): (None if pd.isna(row[c]) else str(row[c]))
                for c in df.columns
            }
            detail = f"Exact duplicate among non-empty records. Full record: {record_values}"
            if date_col is not None and pd.isna(row[date_col]):
                detail += " Date is missing."
            add("Exact duplicate row", pos, "Entire row", "Duplicate", detail, "High")

    if volume_col is not None:
        volume = pd.to_numeric(work[volume_col], errors="coerce")
        for pos in volume[volume < 0].index.tolist():
            add("Negative volume", pos, volume_col, volume.iloc[pos],
                "Negative volume is unusual; verify the original source record.", "High")

    for col, category in ((change_col, "Extreme daily Change"), (return_col, "Extreme daily Return")):
        if col is None:
            continue
        values = pd.to_numeric(work[col], errors="coerce")
        for direction, subset in (("positive", values[values > 0]), ("negative", values[values < 0])):
            for pos in subset.abs().nlargest(max(1, limit // 2)).index.tolist():
                value = values.iloc[pos]
                add(category, pos, col, value,
                    f"Among the most extreme {direction} observations in this daily series; statistical screening flag, not a confirmed error. Verify against market/source context.",
                    "Review")

    # Compare reported daily returns with independently calculated returns.
    # Non-positive prices cannot produce a conventional simple return, so
    # exclude those intervals rather than presenting infinities as evidence.
    if date_col is not None and price_col is not None and return_col is not None:
        returns = pd.DataFrame({
            "_date": _parse_dates(work[date_col]),
            "_price": pd.to_numeric(work[price_col], errors="coerce"),
            "_existing": pd.to_numeric(work[return_col], errors="coerce"),
            "_pos": range(len(work)),
        }).dropna(subset=["_date"]).sort_values(["_date", "_pos"])
        # Detect duplicate dates before dropping missing prices: a second
        # record on the same date still makes that date ambiguous, even when
        # one of its price values is missing.
        duplicate_date_mask = returns["_date"].duplicated(keep=False)
        duplicate_date_rows_excluded = int(duplicate_date_mask.sum())
        # Preserve an invalid-date marker for each ambiguous date so return
        # calculation cannot bridge across it. All source rows on that date are
        # excluded from comparison; one NaN marker remains in the date sequence.
        returns.loc[duplicate_date_mask, ["_price", "_existing"]] = float("nan")
        returns = returns.drop_duplicates(subset=["_date"], keep="first").copy()
        returns["_calculated_pct"] = returns["_price"].pct_change(fill_method=None) * 100
        returns.loc[returns["_price"].shift(1) <= 0, "_calculated_pct"] = float("nan")
        compare = returns.dropna(subset=["_calculated_pct", "_existing"]).copy()
        exclusion_note = (
            f" Excluded {duplicate_date_rows_excluded} rows on duplicate dates because their return intervals are ambiguous."
            if duplicate_date_rows_excluded else
            " No rows were excluded for duplicate dates."
        )
        if compare.empty:
            records.append({
                "Finding": "Return validation", "Row": None, "Source index": "—", "Date": "",
                "Column": return_col, "Value": "Insufficient comparable observations",
                "Details": f"No comparable return observations remained after date/price validation.{exclusion_note}",
                "Severity": "Informational",
            })
        else:
            pct_error = (compare["_existing"] - compare["_calculated_pct"]).abs()
            fraction_error = (compare["_existing"] * 100 - compare["_calculated_pct"]).abs()
            use_fraction = fraction_error.median() < pct_error.median()
            compare["_existing_pct"] = compare["_existing"] * (100 if use_fraction else 1)
            compare["_error"] = fraction_error if use_fraction else pct_error
            scale = "fraction" if use_fraction else "percent"
            mismatches = compare[compare["_error"] > 0.05].nlargest(limit, "_error")
            if mismatches.empty:
                records.append({
                    "Finding": "Return validation", "Row": None, "Source index": "—", "Date": "",
                    "Column": return_col, "Value": "No material mismatch",
                    "Details": f"No differences above 0.05 percentage points across {len(compare)} comparable rows; scale interpreted as {scale}. Calculated from {price_col}; screening only.{exclusion_note}",
                    "Severity": "Informational",
                })
            else:
                for _, item in mismatches.iterrows():
                    pos = int(item["_pos"])
                    add("Return discrepancy (screening)", pos, return_col, item["_existing"],
                        f"Close-to-close return calculated from {price_col}: {item['_calculated_pct']:.6g}%; existing value interpreted as {scale}: {item['_existing_pct']:.6g}%; difference {item['_error']:.6g} percentage points. Check adjusted-price basis, stock splits and corporate actions before concluding this is an error.",
                        "Investigate")

    return pd.DataFrame(records, columns=[
        "Finding", "Row", "Source index", "Date", "Column", "Value", "Details", "Severity"
    ])



def _date_investigation(df):
    """Return a focused, deterministic investigation of the primary observation date."""
    date_col = _primary_date_column(df)
    if date_col is None:
        return pd.DataFrame([{
            "Metric": "Date column", "Result": "Not detected",
            "Details": "No date or timestamp column was identified."
        }])

    parsed = _parse_dates(df[date_col])
    valid = parsed.dropna()
    ordered = valid.reset_index(drop=True)
    unique_dates = pd.DatetimeIndex(valid.unique()).sort_values()
    duplicate_count = int(valid.duplicated(keep="first").sum())
    gaps = unique_dates.to_series().diff().dropna()
    gap_rows = []
    for end_date, delta in gaps.items():
        days = int(delta / pd.Timedelta(days=1))
        if days > 1:
            start_date = end_date - delta
            weekday_candidates = len(pd.bdate_range(start_date + pd.Timedelta(days=1),
                                                     end_date - pd.Timedelta(days=1)))
            gap_rows.append({
                "Start date": start_date,
                "End date": end_date,
                "Calendar days": days,
                "Weekdays between": weekday_candidates,
                "Interpretation": "Potential non-trading weekdays; exchange holidays are not verified"
            })
    gap_table = pd.DataFrame(gap_rows)
    if not gap_table.empty:
        gap_table = gap_table.sort_values(
            ["Calendar days", "End date"], ascending=[False, True]
        ).head(5).reset_index(drop=True)

    rows = [
        {"Metric": "Selected observation date", "Result": str(date_col),
         "Details": "Selected using observation-date priority rules."},
        {"Metric": "Total rows", "Result": len(df), "Details": "All source rows, including empty rows."},
        {"Metric": "Valid dates", "Result": int(parsed.notna().sum()), "Details": "Values successfully parsed."},
        {"Metric": "Missing dates", "Result": int(df[date_col].isna().sum()), "Details": "Source values were empty."},
        {"Metric": "Invalid dates", "Result": int((df[date_col].notna() & parsed.isna()).sum()),
         "Details": "Non-empty source values that could not be parsed."},
        {"Metric": "Unique valid dates", "Result": len(unique_dates), "Details": "Distinct parsed calendar dates."},
        {"Metric": "Duplicate date rows", "Result": duplicate_count,
         "Details": "Valid date occurrences after the first occurrence."},
        {"Metric": "Earliest date", "Result": str(unique_dates.min().date()) if len(unique_dates) else "N/A",
         "Details": "Earliest valid observation date."},
        {"Metric": "Latest date", "Result": str(unique_dates.max().date()) if len(unique_dates) else "N/A",
         "Details": "Latest valid observation date."},
        {"Metric": "Chronological order", "Result": bool(ordered.is_monotonic_increasing),
         "Details": "Checks valid dates in their original row order; missing dates are ignored."},
        {"Metric": "Calendar gaps greater than one day", "Result": len(gap_rows),
         "Details": "Intervals between distinct dates; weekends and holidays may explain them."},
    ]
    summary = pd.DataFrame(rows)
    if gap_table.empty:
        gap_table = pd.DataFrame(columns=[
            "Start date", "End date", "Calendar days", "Weekdays between", "Interpretation"
        ])
    # Keep all findings in one table because the local assistant renders one result table.
    gap_records = [{
        "Metric": f"Gap {i + 1}",
        "Result": f"{int(row['Calendar days'])} calendar days",
        "Details": (f"{row['Start date'].date()} to {row['End date'].date()}; "
                    f"{int(row['Weekdays between'])} weekdays between; "
                    "exchange holidays are not verified.")
    } for i, row in gap_table.iterrows()]
    return pd.concat([summary, pd.DataFrame(gap_records)], ignore_index=True)



def _chronological_order_investigation(df, limit=10):
    """Inspect date ordering in original row order without changing the source."""
    date_col = _primary_date_column(df)
    if date_col is None:
        return pd.DataFrame([{
            "Metric": "Date column", "Result": "Not detected",
            "Details": "No date or timestamp column was identified."
        }])

    parsed = _parse_dates(df[date_col])
    valid_positions = [i for i, value in enumerate(parsed.tolist())
                       if not pd.isna(value)]
    sequence = pd.DataFrame({
        "Row": [i + 1 for i in valid_positions],
        "Date": [parsed.iloc[i] for i in valid_positions],
    })
    dates = sequence["Date"]
    previous = dates.shift(1)
    # A chronological violation is a later row whose date moves backward.
    ascending_transitions = dates.gt(previous).fillna(False)
    descending_transitions = dates.lt(previous).fillna(False)
    equal_transitions = dates.eq(previous).fillna(False)
    asc_count = int(ascending_transitions.sum())
    desc_count = int(descending_transitions.sum())
    equal_count = int(equal_transitions.sum())

    if len(sequence) <= 1:
        classification = "Insufficient observations"
    elif asc_count and desc_count:
        classification = "Irregular"
    elif asc_count:
        classification = "Oldest-to-newest (ascending)"
    elif desc_count:
        classification = "Newest-to-oldest (descending)"
    elif equal_count:
        classification = "All dates equal"
    else:
        classification = "No transitions to classify"

    empty_rows = int(df.isna().all(axis=1).sum())
    missing_date_rows = int(df[date_col].isna().sum())
    invalid_date_rows = int((df[date_col].notna() & parsed.isna()).sum())
    rows = [
        {"Metric": "Selected observation date", "Result": str(date_col),
         "Details": "Selected using observation-date priority rules."},
        {"Metric": "Ordering classification", "Result": classification,
         "Details": "Classification is based on consecutive valid dates in original row order."},
        {"Metric": "Valid date observations", "Result": len(sequence),
         "Details": "Invalid and missing date values are excluded from transitions."},
        {"Metric": "Ascending-order violations", "Result": asc_count,
         "Details": "A date is earlier than the preceding valid date."},
        {"Metric": "Descending transitions", "Result": desc_count,
         "Details": "A date is later than the preceding valid date."},
        {"Metric": "Equal-date transitions", "Result": equal_count,
         "Details": "Consecutive valid observations have the same date."},
        {"Metric": "Completely empty rows", "Result": empty_rows,
         "Details": "Rows with every field missing; they do not affect valid-date ordering."},
        {"Metric": "Rows with missing observation date", "Result": missing_date_rows,
         "Details": "These rows are ignored when comparing consecutive valid dates."},
        {"Metric": "Rows with invalid observation date", "Result": invalid_date_rows,
         "Details": "Non-empty date values that could not be parsed; excluded from ordering."},
    ]

    def add_date_samples(label, subset, details):
        for i, item in subset.iterrows():
            rows.append({
                "Metric": f"{label} {i + 1}",
                "Result": item["Date"].strftime("%Y-%m-%d"),
                "Details": f"Original row {int(item['Row'])}. {details}",
            })

    add_date_samples("First valid date", sequence.head(limit),
                     "Shown in original row order.")
    add_date_samples("Last valid date", sequence.tail(limit).reset_index(drop=True),
                     "Shown in original row order.")

    violations = sequence.loc[descending_transitions].copy().head(limit)
    for i, item in enumerate(violations.itertuples(index=False), start=1):
        prior_pos = sequence.index[sequence["Row"] == item.Row][0] - 1
        prior = sequence.iloc[prior_pos]
        rows.append({
            "Metric": f"Ordering violation {i}",
            "Result": f"Row {int(item.Row)}: {item.Date.strftime('%Y-%m-%d')}",
            "Details": (f"Earlier than preceding valid date at original row "
                        f"{int(prior['Row'])}: {prior['Date'].strftime('%Y-%m-%d')}."),
        })

    if classification == "Newest-to-oldest (descending)":
        recommendation = ("The sequence is consistently descending. Sorting is not required "
                          "for order alone, but many time-series workflows expect ascending dates; "
                          "sort a working copy oldest-to-newest before those calculations.")
    elif classification == "Oldest-to-newest (ascending)":
        recommendation = "The sequence is already oldest-to-newest; no chronological sorting is needed."
    elif classification == "Irregular":
        recommendation = ("Sort a working copy by the observation date, oldest-to-newest, before "
                          "time-series analysis. Preserve the original dataset unchanged.")
    else:
        recommendation = ("Review the available date observations before time-series analysis; "
                          "there is not enough information to recommend a reliable ordering.")
    rows.append({
        "Metric": "Time-series recommendation",
        "Result": recommendation,
        "Details": "Recommendation does not modify or reorder the active dataframe.",
    })
    return pd.DataFrame(rows)


def get_date_columns(df):
    """Return columns recognized as date/time fields for user-facing controls."""
    return _date_columns(df)


def sort_dataset_chronologically(df, date_col=None, ascending=True):
    """Return a stable sorted copy with explicit row-preservation checks.

    Original values, duplicate observations, missing/invalid dates and source
    index labels are retained. The input dataframe is never modified.
    """
    selected = date_col if date_col is not None else _primary_date_column(df)
    if selected is None or selected not in df.columns:
        raise ValueError("Select a valid observation date column before sorting.")

    source_before = df.copy(deep=True)
    parsed = _parse_dates(df[selected])
    valid_count = int(parsed.notna().sum())
    missing_count = int(df[selected].isna().sum())
    invalid_count = int((df[selected].notna() & parsed.isna()).sum())
    duplicate_count = int(parsed.dropna().duplicated().sum())

    work = df.copy(deep=True)
    date_helper = "__dms_parsed_observation_date__"
    while date_helper in work.columns:
        date_helper += "_"
    position_helper = "__dms_source_position__"
    while position_helper in work.columns or position_helper == date_helper:
        position_helper += "_"
    work[date_helper] = parsed.to_numpy()
    work[position_helper] = range(len(work))
    sorted_work = work.sort_values(
        date_helper,
        ascending=bool(ascending),
        na_position="last",
        kind="mergesort",
    )
    sorted_dates = sorted_work[date_helper]
    sorted_positions = sorted_work[position_helper].tolist()
    sorted_df = (
        sorted_work.drop(columns=[date_helper, position_helper])
        .reset_index(drop=True)
    )

    rows_preserved = (
        len(sorted_df) == len(df)
        and sorted(sorted_positions) == list(range(len(df)))
    )
    valid_dates_sorted = bool(
        sorted_dates.dropna().is_monotonic_increasing
        if ascending else sorted_dates.dropna().is_monotonic_decreasing
    )
    undated_at_end = bool(
        sorted_dates.notna().tolist()
        == ([True] * valid_count + [False] * (missing_count + invalid_count))
    )
    duplicate_order_stable = True
    duplicate_groups = {}
    for source_position, parsed_date in enumerate(parsed.tolist()):
        if not pd.isna(parsed_date):
            duplicate_groups.setdefault(parsed_date, []).append(source_position)
    for positions in duplicate_groups.values():
        if len(positions) > 1:
            observed = [
                source_position for source_position in sorted_positions
                if source_position in set(positions)
            ]
            if observed != positions:
                duplicate_order_stable = False
                break
    source_unchanged = df.equals(source_before)
    verification_passed = all([
        rows_preserved,
        valid_dates_sorted,
        undated_at_end,
        duplicate_order_stable,
        source_unchanged,
    ])

    order_label = (
        "Oldest-to-newest (ascending)" if ascending
        else "Newest-to-oldest (descending)"
    )
    summary = pd.DataFrame([
        {"Metric": "Date column", "Result": str(selected)},
        {"Metric": "Sort order", "Result": order_label},
        {"Metric": "Rows before sorting", "Result": len(df)},
        {"Metric": "Rows after sorting", "Result": len(sorted_df)},
        {"Metric": "Valid date rows", "Result": valid_count},
        {"Metric": "Missing date rows", "Result": missing_count},
        {"Metric": "Invalid date rows", "Result": invalid_count},
        {"Metric": "Duplicate valid dates", "Result": duplicate_count},
        {"Metric": "Rows preserved exactly", "Result": rows_preserved},
        {"Metric": "Valid dates sorted correctly", "Result": valid_dates_sorted},
        {"Metric": "Missing/invalid dates at end", "Result": undated_at_end},
        {"Metric": "Duplicate-date order stable", "Result": duplicate_order_stable},
        {"Metric": "Source dataset unchanged", "Result": source_unchanged},
        {"Metric": "Preservation verification", "Result": "PASSED" if verification_passed else "FAILED"},
    ])
    return sorted_df, summary

def export_dataset_csv(df):
    """Serialize a dataframe and verify the actual CSV record structure.

    The check deliberately uses csv.reader rather than pandas' default CSV
    reader because read_csv(skip_blank_lines=True) silently ignores physical
    blank lines. Completely empty dataframe rows must still occupy a CSV
    record and must never be silently dropped.
    """
    buffer = io.StringIO(newline="")
    df.to_csv(buffer, index=False, lineterminator="\\n", quoting=csv.QUOTE_ALL)
    csv_text = buffer.getvalue()
    records = list(csv.reader(io.StringIO(csv_text, newline="")))

    expected_records = len(df) + 1  # header plus every source row
    expected_columns = len(df.columns)
    if not records:
        raise ValueError("CSV export is empty; expected a header record.")
    if len(records) != expected_records:
        raise ValueError(
            f"CSV export row-count mismatch: expected {len(df)} data rows, "
            f"found {max(0, len(records) - 1)}."
        )
    if records[0] != [str(column) for column in df.columns]:
        raise ValueError("CSV export column headers do not match the source dataframe.")
    if any(len(record) != expected_columns for record in records[1:]):
        raise ValueError("CSV export contains a malformed record with an unexpected column count.")

    exported_empty_rows = sum(
        1 for record in records[1:] if all(value == "" for value in record)
    )
    source_empty_rows = int(df.isna().all(axis=1).sum())
    if exported_empty_rows != source_empty_rows:
        raise ValueError(
            "CSV export did not preserve completely empty rows: "
            f"expected {source_empty_rows}, found {exported_empty_rows}."
        )

    # Independently re-import without skipping blank physical records.
    reimported = pd.read_csv(
        io.StringIO(csv_text),
        skip_blank_lines=False,
        dtype=str,
        keep_default_na=False,
    )
    if reimported.shape != df.shape:
        raise ValueError(
            f"CSV re-import shape mismatch: expected {df.shape}, found {reimported.shape}."
        )
    reimported_empty_rows = int(
        reimported.eq("").all(axis=1).sum()
    )
    if reimported_empty_rows != source_empty_rows:
        raise ValueError(
            "CSV re-import did not preserve completely empty rows: "
            f"expected {source_empty_rows}, found {reimported_empty_rows}."
        )

    verification = {
        "passed": True,
        "source_rows": len(df),
        "exported_rows": len(records) - 1,
        "source_columns": expected_columns,
        "exported_columns": len(records[0]),
        "source_completely_empty_rows": source_empty_rows,
        "exported_completely_empty_rows": exported_empty_rows,
        "reimported_rows": len(reimported),
        "reimported_completely_empty_rows": reimported_empty_rows,
    }
    return csv_text.encode("utf-8"), verification


def _is_date_investigation_request(question):
    q = question.lower()
    # Explicit date-focused prompts only. General quality/anomaly requests
    # often mention dates but must retain their established analysis routes.
    explicit_date_phrases = (
        "date-quality investigation", "date quality investigation",
        "date investigation", "date analysis", "analyze the date column",
        "analyse the date column", "chronological order", "largest date gaps",
        "largest calendar gaps", "trading date gaps", "date gap analysis",
        "analyze dates", "analyse dates", "check dates",
    )
    if any(phrase in q for phrase in explicit_date_phrases):
        return True
    # Support compact date-focused prompts without capturing broad quality
    # or detailed anomaly requests that happen to mention dates.
    return (
        ("date" in q or "dates" in q or "timestamp" in q or "trading date" in q)
        and any(term in q for term in ("chronolog", "gap", "earliest", "latest"))
        and not any(term in q for term in ("data quality", "quality", "anomal", "outlier"))
    )



def _is_chronological_order_request(question):
    q = question.lower()
    explicit = (
        "chronological ordering", "chronological order test",
        "ordering of the date column", "date column ordering",
        "ascending-order violations", "descending transitions",
        "first 10 and last 10 valid dates",
        "classify the original row order",
    )
    return any(term in q for term in explicit)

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

    if _is_chronological_order_request(question):
        table = _chronological_order_investigation(df)
        return {
            "answer": ("Chronological-order investigation completed on the active dataframe. "
                       "Dates are compared in original row order; missing and invalid dates are "
                       "excluded from transitions. Original row positions are preserved and the "
                       "source dataframe was not modified."),
            "table": table,
            "chart": None,
        }

    if _is_date_investigation_request(question):
        table = _date_investigation(df)
        return {
            "answer": ("Date investigation completed on the active dataframe. The largest gaps are calendar intervals, "
                       "not confirmed missing trading sessions. Weekday counts are candidates only; exchange holidays "
                       "have not been checked. Missing dates are ignored for chronological-order assessment. "
                       "The source dataframe was not modified."),
            "table": table,
            "chart": None,
        }

    if _is_detailed_investigation_request(question):
        table = _anomaly_investigation(df)
        return {
            "answer": ("Detailed anomaly investigation completed using the active dataframe. "
                       "The table provides row-level evidence; extreme observations are statistical flags, "
                       "not confirmed errors. Return comparisons prefer adjusted-close data when available, "
                       "otherwise use the available close/price field, sorted by date. "
                       "The existing return scale is inferred by comparing percentage and fractional interpretations. "
                       "The source dataframe was not modified."),
            "table": table,
            "chart": None,
        }

    quality_terms = ["data quality", "quality check", "quality report", "investigate", "suspicious",
                     "outlier", "invalid date", "duplicate date", "high below low", "cleanliness"]
    if any(term in q for term in quality_terms):
        table = _quality_report(df)
        return {
            "answer": ("Data-quality checks completed on the active dataset. These are diagnostic flags, "
                       "not automatic corrections. Date gaps may reflect weekends or market holidays; "
                       "IQR outliers require contextual review. Raw High/Low consistency checks exclude adjusted-close fields. "
                       "The source dataframe was not modified."),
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
        nonempty = df.loc[~df.isna().all(axis=1)]
        duplicate_count = int(nonempty.duplicated().sum())
        return {
            "answer": f"The dataset contains **{duplicate_count:,} duplicate non-empty rows**. Completely empty rows are excluded.",
            "table": None,
            "chart": None,
        }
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
