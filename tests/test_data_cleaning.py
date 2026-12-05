import pandas as pd
import pytest

from src.data_cleaning import apply_cleaning_plan


def test_cleaning_returns_copy_and_preserves_source():
    source = pd.DataFrame({"value": [1.0, None, 3.0], "label": [" A ", "B", "C"]})
    cleaned, audit = apply_cleaning_plan(source, {
        "missing_mode": "Fill numeric columns with mean",
        "missing_columns": ["value"], "trim_text": True,
    })
    assert source["value"].isna().sum() == 1
    assert cleaned["value"].isna().sum() == 0
    assert cleaned.loc[0, "label"] == "A"
    assert len(audit) == 2


def test_exact_duplicate_removal_retains_completely_empty_rows():
    source = pd.DataFrame({"a": [1, 1, None], "b": ["x", "x", None]})
    cleaned, _ = apply_cleaning_plan(source, {"duplicate_mode": "Remove exact duplicate rows"})
    assert len(cleaned) == 2
    assert cleaned.isna().all(axis=1).sum() == 1


def test_subset_duplicate_requires_columns():
    source = pd.DataFrame({"a": [1, 1], "b": [2, 3]})
    with pytest.raises(ValueError):
        apply_cleaning_plan(source, {"duplicate_mode": "Remove duplicates using selected columns"})


def test_mode_fill_and_case_standardization():
    source = pd.DataFrame({"category": ["apple", "Apple", None]})
    cleaned, _ = apply_cleaning_plan(source, {
        "missing_mode": "Fill columns with mode", "missing_columns": ["category"],
        "case_mode": "Lowercase",
    })
    assert cleaned["category"].tolist() == ["apple", "apple", "apple"]


def test_constant_fill_validates_numeric_columns():
    source = pd.DataFrame({"value": [1.0, None]})
    with pytest.raises(ValueError):
        apply_cleaning_plan(source, {
            "missing_mode": "Fill selected columns with a constant",
            "missing_columns": ["value"], "fill_value": "Unknown",
        })


def test_iqr_capping_limits_extreme_values_without_changing_source():
    source = pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0, 100.0]})
    cleaned, audit = apply_cleaning_plan(source, {
        "outlier_mode": "Cap selected numeric columns using IQR fences",
        "outlier_columns": ["value"], "iqr_multiplier": 1.5,
    })
    assert cleaned["value"].max() < 100
    assert source["value"].max() == 100
    assert audit[0]["Operation"] == "IQR outlier capping"
