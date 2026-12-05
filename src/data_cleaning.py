"""Safe, preview-first dataframe cleaning operations."""
import pandas as pd


def apply_cleaning_plan(df, plan):
    """Apply selected cleaning steps to a deep copy and return an audit log."""
    result = df.copy(deep=True)
    audit = []

    def record(operation, before_rows, before_missing, details):
        audit.append({
            "Operation": operation, "Rows before": before_rows,
            "Rows after": len(result), "Missing before": before_missing,
            "Missing after": int(result.isna().sum().sum()), "Details": details,
        })

    mode = plan.get("duplicate_mode", "Keep all rows")
    if mode != "Keep all rows":
        before_rows, before_missing = len(result), int(result.isna().sum().sum())
        if mode == "Remove exact duplicate rows":
            mask = ~result.isna().all(axis=1)
            kept = result.loc[mask].drop_duplicates()
            result = pd.concat([kept, result.loc[~mask]]).sort_index(kind="stable").reset_index(drop=True)
            details = "Removed exact duplicate non-empty records; completely empty rows were retained."
        elif mode == "Remove duplicates using selected columns":
            columns = plan.get("duplicate_columns") or []
            if not columns or any(c not in result.columns for c in columns):
                raise ValueError("Select at least one valid column for duplicate detection.")
            mask = ~result.isna().all(axis=1)
            kept = result.loc[mask].drop_duplicates(subset=columns)
            result = pd.concat([kept, result.loc[~mask]]).sort_index(kind="stable").reset_index(drop=True)
            details = f"Duplicate definition: {columns}. Completely empty rows were retained."
        else:
            raise ValueError("Unsupported duplicate handling option.")
        record("Duplicate handling", before_rows, before_missing, details)

    mode = plan.get("missing_mode", "Keep missing values")
    if mode != "Keep missing values":
        before_rows, before_missing = len(result), int(result.isna().sum().sum())
        if mode == "Drop rows with any missing value":
            result = result.dropna().copy()
            details = "Removed rows containing one or more missing cells."
        else:
            columns = plan.get("missing_columns") or []
            if not columns or any(c not in result.columns for c in columns):
                raise ValueError("Select at least one valid column for missing-value treatment.")
            if mode in ("Fill numeric columns with mean", "Fill numeric columns with median"):
                for c in columns:
                    if not pd.api.types.is_numeric_dtype(result[c]):
                        raise ValueError(f"{c} is not numeric; choose numeric columns only.")
                    value = result[c].mean() if mode.endswith("mean") else result[c].median()
                    if pd.notna(value):
                        result[c] = result[c].fillna(value)
                details = f"Filled selected numeric columns using {mode.lower()}."
            elif mode == "Fill columns with mode":
                for c in columns:
                    values = result[c].mode(dropna=True)
                    if not values.empty:
                        result[c] = result[c].fillna(values.iloc[0])
                details = "Filled selected columns with their most frequent non-missing value."
            elif mode == "Fill selected columns with a constant":
                value = plan.get("fill_value", "Unknown")
                for c in columns:
                    replacement = value
                    if pd.api.types.is_numeric_dtype(result[c]):
                        try:
                            replacement = pd.to_numeric(value, errors="raise")
                        except (TypeError, ValueError) as exc:
                            raise ValueError(f"Constant value must be numeric for column {c}.") from exc
                    result[c] = result[c].fillna(replacement)
                details = f"Filled selected columns with constant {value!r}."
            else:
                raise ValueError("Unsupported missing-value treatment.")
        record("Missing-value treatment", before_rows, before_missing, details)

    case_mode = plan.get("case_mode", "Keep original case")
    if plan.get("trim_text") or case_mode != "Keep original case":
        before_rows, before_missing = len(result), int(result.isna().sum().sum())
        columns = list(result.select_dtypes(include=["object", "string"]).columns)
        for c in columns:
            original = result[c]
            values = original.astype("string")
            if plan.get("trim_text"):
                values = values.str.strip()
            if case_mode == "Lowercase":
                values = values.str.lower()
            elif case_mode == "Uppercase":
                values = values.str.upper()
            elif case_mode == "Title case":
                values = values.str.title()
            result[c] = values.where(original.notna(), pd.NA)
        record("Text standardization", before_rows, before_missing,
               f"Applied selected whitespace/case rules to {len(columns)} text columns.")

    mode = plan.get("outlier_mode", "Keep all values")
    if mode == "Cap selected numeric columns using IQR fences":
        before_rows, before_missing = len(result), int(result.isna().sum().sum())
        columns = plan.get("outlier_columns") or []
        if not columns or any(c not in result.columns or not pd.api.types.is_numeric_dtype(result[c]) for c in columns):
            raise ValueError("Select at least one valid numeric column for IQR capping.")
        multiplier = float(plan.get("iqr_multiplier", 1.5))
        if multiplier <= 0:
            raise ValueError("IQR multiplier must be greater than zero.")
        changed = []
        for c in columns:
            q1, q3 = result[c].quantile([0.25, 0.75])
            iqr = q3 - q1
            if pd.isna(iqr) or iqr == 0:
                continue
            lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
            count = int(((result[c] < lower) | (result[c] > upper)).sum())
            result[c] = result[c].clip(lower=lower, upper=upper)
            changed.append(f"{c}: {count} value(s) capped")
        record("IQR outlier capping", before_rows, before_missing,
               f"Multiplier {multiplier}. " + ("; ".join(changed) if changed else "No non-zero IQR ranges found."))
    elif mode != "Keep all values":
        raise ValueError("Unsupported outlier treatment.")

    return result, audit
