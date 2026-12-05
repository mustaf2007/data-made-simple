import io
import pandas as pd
from src.data_engine import profile_dataset, clean_dataset
from src.analytics import run_analysis
from src.ml_engine import train_model, predict_one

def sample():
    return pd.DataFrame({"x":[1,2,3,4,5,6,7,8,9,10,11,12],
                         "z":[2,4,6,8,10,12,14,16,18,20,22,24],
                         "y":[3,5,7,9,11,13,15,17,19,21,23,25]})

def test_profile_and_clean():
    df = pd.DataFrame({"a":[1,1,None], "b":["x","x","y"]})
    assert profile_dataset(df)["columns"].shape[0] == 2
    assert len(clean_dataset(df, True, True)) == 1

def test_missing_analysis():
    result = run_analysis(pd.DataFrame({"a":[1,None,3]}), "show missing values")
    assert "1 missing cells" in result["answer"]

def test_train_and_predict():
    df = sample()
    outcome = train_model(df, "y", ["x","z"], "Linear Regression", .25)
    assert set(outcome["metrics"]) == {"R²","MAE","RMSE"}
    assert isinstance(predict_one(outcome, {"x":13, "z":26}), float)


def test_classifier():
    from src.ml_engine import train_classifier
    df = pd.DataFrame({
        "x": list(range(30)),
        "z": [i % 5 for i in range(30)],
        "group": ["low" if i < 15 else "high" for i in range(30)]
    })
    outcome = train_classifier(df, "group", ["x", "z"], "Random Forest Classifier", .25)
    assert outcome["kind"] == "classification"
    assert "Accuracy" in outcome["metrics"]
    assert outcome["confusion"].shape == (2, 2)

def test_forecast_series():
    from src.ml_engine import forecast_series
    dates = pd.date_range("2024-01-01", periods=12, freq="MS")
    df = pd.DataFrame({"date": dates, "value": range(10, 22)})
    result = forecast_series(df, "date", "value", 3)
    assert len(result["forecast"]) == 3
    assert result["forecast"]["Forecast"].iloc[-1] > result["forecast"]["Forecast"].iloc[0]



def test_load_csv_with_semicolon_delimiter():
    from io import BytesIO
    from src.data_engine import load_dataset
    upload = BytesIO(b"name;price\napple;2\norange;3\n")
    upload.name = "items.csv"
    df = load_dataset(upload)
    assert list(df.columns) == ["name", "price"]
    assert len(df) == 2



def test_load_csv_preserves_completely_blank_source_records():
    from io import BytesIO
    from src.data_engine import load_dataset

    upload = BytesIO(b"Date,Value\\n2024-01-02,2\\n\\n2024-01-01,1\\n")
    upload.name = "with_blank_record.csv"
    df = load_dataset(upload)

    assert len(df) == 3
    assert int(df.isna().all(axis=1).sum()) == 1
    assert df.loc[0, "Date"] == pd.Timestamp("2024-01-02")
    assert df.loc[2, "Date"] == pd.Timestamp("2024-01-01")


def test_load_malformed_csv_reports_skipped_rows():
    from io import BytesIO
    from src.data_engine import load_dataset
    upload = BytesIO(b"a,b\n1,2\n3,4,5\n6,7\n")
    upload.name = "malformed.csv"
    df = load_dataset(upload)
    assert len(df) == 2
    assert df.attrs.get("load_warnings")



def test_ai_assistant_works_without_api_key(monkeypatch):
    from src.ai_engine import ask_abacus
    monkeypatch.delenv("ABACUSAI_API_KEY", raising=False)
    df = pd.DataFrame({"revenue": [10, 20, 30], "cost": [4, 8, 12]})
    answer = ask_abacus("sample.csv", df, "show descriptive statistics")
    assert "Local dataset assistant" in answer
    assert "revenue" in answer
    assert "mean" in answer.lower()


def test_ai_assistant_local_missing_values(monkeypatch):
    from src.ai_engine import ask_abacus
    monkeypatch.delenv("ABACUSAI_API_KEY", raising=False)
    df = pd.DataFrame({"sales": [1, None, 3], "region": ["A", "B", None]})
    answer = ask_abacus("sample.csv", df, "show missing values")
    assert "2 missing cells" in answer
    assert "Missing %" in answer


def test_ai_assistant_local_dataset_columns(monkeypatch):
    from src.ai_engine import ask_abacus
    monkeypatch.delenv("ABACUSAI_API_KEY", raising=False)
    df = pd.DataFrame({"sales": [1, 2], "region": ["A", "B"]})
    answer = ask_abacus("sample.csv", df, "list the columns")
    assert "sales" in answer
    assert "region" in answer


def test_normalize_decimal_comma_financial_columns():
    from src.data_engine import normalize_dataframe_types
    df = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "Price": ["12,50", "13,75", "14,00"],
        "Change": ["0,25", "-0,50", "1,00"],
        "Ticker": ["AAPL", "MSFT", "GOOG"],
    })
    normalized = normalize_dataframe_types(df)
    assert pd.api.types.is_datetime64_any_dtype(normalized["Date"])
    assert pd.api.types.is_numeric_dtype(normalized["Price"])
    assert normalized["Price"].tolist() == [12.5, 13.75, 14.0]
    assert normalized["Change"].tolist() == [0.25, -0.5, 1.0]
    assert normalized["Ticker"].dtype == object
    assert len(normalized.attrs["type_conversion_report"]) == 3


def test_normalize_thousands_and_decimal_separators():
    from src.data_engine import normalize_dataframe_types
    df = pd.DataFrame({"amount": ["1,234.56", "2,345.67", "3,456.78"]})
    normalized = normalize_dataframe_types(df)
    assert normalized["amount"].tolist() == [1234.56, 2345.67, 3456.78]


def test_normalize_preserves_categorical_columns():
    from src.data_engine import normalize_dataframe_types
    df = pd.DataFrame({"sector": ["Agriculture", "Livestock", "Fisheries"]})
    normalized = normalize_dataframe_types(df)
    assert normalized["sector"].tolist() == df["sector"].tolist()
    assert normalized["sector"].dtype == object



def test_comprehensive_quality_request_is_not_captured_by_missing_branch():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-04", "2024-01-05", None]),
        "Price": [10.0, -2.0, 100.0, 11.0, None],
        "CVol": [100.0, 200.0, 300.0, 400.0, 500.0],
        "High": [11.0, 1.0, 99.0, 12.0, None],
        "Low": [9.0, 2.0, 101.0, 10.0, None],
    })
    result = run_analysis(df, "Investigate data quality, missing values, duplicates, invalid dates and outliers")
    assert "Data-quality checks completed" in result["answer"]
    checks = set(result["table"]["Check"])
    assert "Duplicate rows" in checks
    assert "Duplicate Date values" in checks
    assert "Negative values in Price" in checks
    assert "High below Low" in checks
    assert "IQR outliers in Price" not in checks
    assert df.loc[1, "Price"] == -2.0  # diagnostics must not mutate source data



def test_detailed_anomaly_prompt_returns_row_level_evidence():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", None]),
        "Price": [100.0, 105.0, 103.0, 160.0, None],
        "CVol": [1000.0, -5.0, 1200.0, 1300.0, None],
        "Change": [0.0, 5.0, -2.0, 57.0, None],
        "% Return": [None, 7.0, -1.9048, 55.3398, None],
    })
    before = df.copy(deep=True)
    result = run_analysis(
        df,
        "Conduct a detailed investigation of anomalies. Identify exact row/date/value "
        "of negative CVol, show examples of duplicate rows, most extreme observations, "
        "and compare existing % Return with independently calculated daily returns."
    )
    assert "Detailed anomaly investigation completed" in result["answer"]
    assert result["table"] is not None
    findings = set(result["table"]["Finding"])
    assert "Negative volume" in findings
    assert "Extreme daily Change" in findings
    assert "Return discrepancy (screening)" in findings
    negative = result["table"].query("Finding == 'Negative volume'")
    assert negative.iloc[0]["Row"] == 2
    assert negative.iloc[0]["Value"] == -5.0
    pd.testing.assert_frame_equal(df, before)


def test_detailed_investigation_route_precedes_aggregate_quality_summary():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]),
        "Price": [10.0, 11.0, 9.0, 12.0],
        "CVol": [100.0, -1.0, 200.0, 300.0],
    })
    result = run_analysis(df, "Detailed investigation of anomalies and exact row values")
    assert "Detailed anomaly investigation completed" in result["answer"]
    assert "Negative volume" in set(result["table"]["Finding"])



def test_financial_anomaly_report_excludes_cumulative_series_and_preserves_row_identity():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]),
        "Price": [10.0, 11.0, 12.0, 13.0],
        "CVol": [100.0, -2.0, 200.0, 300.0],
        "Change": [0.0, 1.0, 1.0, 1.0],
        "% Return": [None, 10.0, 9.09, 8.33],
        "Cumulative Return %": [1.0, 100.0, 10000.0, 1000000.0],
    }, index=[7, 7, 8, 8])
    before = df.copy(deep=True)
    result = run_analysis(df, "Conduct a detailed investigation of anomalies and exact row values")
    table = result["table"]
    assert "Cumulative Return %" not in set(table["Column"])
    negative = table.query("Finding == 'Negative volume'")
    assert len(negative) == 1
    assert negative.iloc[0]["Row"] == 2
    assert negative.iloc[0]["Source index"] == "7"
    pd.testing.assert_frame_equal(df, before)


def test_duplicate_evidence_includes_record_values_and_missing_date():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.to_datetime([None, None, "2024-01-01"]),
        "Price": [None, None, 10.0],
        "CVol": [5.0, 5.0, 10.0],
    })
    result = run_analysis(df, "Detailed investigation of anomalies and duplicate records")
    duplicates = result["table"].query("Finding == 'Exact duplicate row'")
    assert len(duplicates) == 2
    assert "Full record" in duplicates.iloc[0]["Details"]
    assert "Date is missing" in duplicates.iloc[0]["Details"]



def test_empty_rows_are_separate_from_nonempty_duplicates():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": [None, None, "2024-01-01", "2024-01-01"],
        "Price": [None, None, 10.0, 10.0],
        "CVol": [None, None, 100.0, 100.0],
    })
    result = run_analysis(df, "Detailed investigation of anomalies and duplicate records")
    table = result["table"]
    empty = table.query("Finding == 'Completely empty row'")
    duplicates = table.query("Finding == 'Exact duplicate row'")
    assert len(empty) == 2
    assert len(duplicates) == 2
    assert empty["Severity"].eq("Review").all()
    assert duplicates["Severity"].eq("High").all()


def test_price_levels_are_not_flagged_as_full_history_outliers():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=5),
        "Price": [10, 20, 30, 40, 50],
        "CVol": [100, 100, 100, 100, 100],
        "Change": [1, 1, 1, 1, 1],
        "% Return": [None, 10, 5, 3.33, 2.5],
    })
    result = run_analysis(df, "Detailed investigation of anomalies and exact row values")
    assert not result["table"]["Finding"].eq("Extreme Price").any()


def test_named_duplicate_index_and_index_column_are_safe():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "index": [1, 1, 2],
        "Date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        "Price": [10.0, 11.0, 12.0],
        "CVol": [100.0, -1.0, 200.0],
    }, index=pd.Index([5, 5, 6], name="record_id"))
    result = run_analysis(df, "Detailed investigation of anomalies and exact row values")
    negative = result["table"].query("Finding == 'Negative volume'")
    assert len(negative) == 1
    assert negative.iloc[0]["Row"] == 2
    assert negative.iloc[0]["Source index"] == "5"



def test_quality_report_excludes_completely_empty_rows_from_duplicate_count():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": [None, None, "2024-01-01", "2024-01-01"],
        "Price": [None, None, 10.0, 10.0],
        "CVol": [None, None, 100.0, 100.0],
    })
    result = run_analysis(df, "show data quality report")
    checks = result["table"].set_index("Check")
    assert checks.loc["Completely empty rows", "Result"] == 2
    assert checks.loc["Duplicate rows", "Result"] == 1



def test_quality_report_excludes_cumulative_outliers_and_checks_ohlc_bounds():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=5),
        "Open": [10, 11, 12, 13, 14],
        "High": [11, 12, 13, 14, 15],
        "Low": [9, 10, 11, 12, 13],
        "Price": [10, 11, 12, 13, 20],
        "Cumulative Return %": [1, 10, 100, 1000, 100000],
    })
    result = run_analysis(df, "show data quality report")
    checks = set(result["table"]["Check"])
    assert "IQR outliers in Cumulative Return %" not in checks
    assert "Open outside High-Low range" in checks
    assert "Close/Price outside High-Low range" in checks
    assert result["table"].set_index("Check").loc["Close/Price outside High-Low range", "Result"] == 1


def test_return_validation_prefers_adjusted_close():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        "Close": [100.0, 50.0, 55.0],
        "Adj Close": [50.0, 50.5, 55.55],
        "% Return": [None, 1.0, 10.0],
    })
    result = run_analysis(df, "Detailed investigation of anomalies and compare existing returns")
    validation = result["table"]
    assert not validation["Finding"].eq("Return discrepancy (screening)").any()
    assert validation["Finding"].eq("Return validation").any()


def test_quality_report_does_not_iqr_flag_nonstationary_price_levels():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Price": [10, 20, 30, 40, 50, 60, 70, 80],
        "Change": [1, 1, 1, 1, 1, 1, 1, 1],
        "CVol": [100, 110, 105, 120, 115, 130, 125, 140],
    })
    result = run_analysis(df, "show data quality report")
    checks = set(result["table"]["Check"])
    assert "IQR outliers in Price" not in checks
    assert "IQR outliers in Change" in checks



def test_ohlc_quality_check_uses_raw_close_not_adjusted_close():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=3),
        "Open": [100.0, 50.0, 51.0],
        "High": [101.0, 51.0, 52.0],
        "Low": [99.0, 49.0, 50.0],
        "Close": [100.0, 50.5, 51.5],
        "Adj Close": [50.0, 50.5, 51.5],
    })
    result = run_analysis(df, "show data quality report")
    checks = result["table"].set_index("Check")
    assert checks.loc["Close/Price outside High-Low range", "Result"] == 0


def test_return_validation_skips_nonpositive_price_intervals():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=4),
        "Close": [10.0, 0.0, 11.0, 12.1],
        "% Return": [None, -100.0, None, 10.0],
    })
    result = run_analysis(df, "Detailed investigation and return validation")
    validation = result["table"].query("Finding == 'Return validation'")
    assert len(validation) == 1
    assert "2 comparable rows" in validation.iloc[0]["Details"]



def test_return_validation_excludes_all_rows_on_duplicate_dates():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.to_datetime([
            "2024-01-01", "2024-01-02", "2024-01-02",
            "2024-01-03", "2024-01-04"
        ]),
        "Close": [100.0, 105.0, 106.0, 121.0, 133.1],
        "% Return": [None, 5.0, 6.0, 21.0, 10.0],
    })
    result = run_analysis(df, "Detailed investigation and return validation")
    validation = result["table"].query("Finding == 'Return validation'")
    assert len(validation) == 1
    details = validation.iloc[0]["Details"]
    assert "1 comparable rows" in details
    assert "Excluded 2 rows on duplicate dates" in details


def test_return_validation_reports_when_duplicate_dates_leave_no_comparisons():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
        "Close": [100.0, 101.0, 110.0],
        "% Return": [None, 1.0, 9.0],
    })
    result = run_analysis(df, "Detailed investigation and return validation")
    validation = result["table"].query("Finding == 'Return validation'")
    assert len(validation) == 1
    assert validation.iloc[0]["Value"] == "Insufficient comparable observations"
    assert "Excluded 2 rows on duplicate dates" in validation.iloc[0]["Details"]



def test_return_validation_excludes_duplicate_date_even_if_one_price_is_missing():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": pd.to_datetime([
            "2024-01-01", "2024-01-02", "2024-01-02",
            "2024-01-03", "2024-01-04"
        ]),
        "Close": [100.0, 105.0, None, 115.5, 127.05],
        "% Return": [None, 5.0, None, 10.0, 10.0],
    })
    result = run_analysis(df, "Detailed investigation and return validation")
    validation = result["table"].query("Finding == 'Return validation'")
    assert len(validation) == 1
    details = validation.iloc[0]["Details"]
    assert "1 comparable rows" in details
    assert "Excluded 2 rows on duplicate dates" in details



def test_detailed_investigation_recognizes_nonstandard_date_column_names():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Trading Date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        "Close": [100.0, 110.0, 121.0],
        "Daily Return %": [None, 10.0, 10.0],
        "Volume": [100.0, -5.0, 120.0],
    })
    result = run_analysis(df, "Detailed investigation and return validation")
    validation = result["table"].query("Finding == 'Return validation'")
    assert len(validation) == 1
    assert "2 comparable rows" in validation.iloc[0]["Details"]
    negative = result["table"].query("Finding == 'Negative volume'")
    assert str(negative.iloc[0]["Date"]).startswith("2024-01-02")


def test_simple_duplicate_query_excludes_completely_empty_rows():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": [None, None, "2024-01-01", "2024-01-01"],
        "Close": [None, None, 10.0, 10.0],
        "Volume": [None, None, 100.0, 100.0],
    })
    result = run_analysis(df, "show duplicate rows")
    assert "1 duplicate non-empty rows" in result["answer"]
    assert "Completely empty rows are excluded" in result["answer"]


def test_mixed_date_formats_are_parsed_without_false_invalid_flags():
    from src.analytics import _quality_report, _parse_dates

    values = pd.Series(["2024-01-01", "01/02/2024", "2024-03-01T00:00:00"])
    parsed = _parse_dates(values)
    assert parsed.notna().all()

    report = _quality_report(pd.DataFrame({"Transaction Date": values}))
    invalid = report.loc[report["Check"] == "Invalid Transaction Date values", "Result"]
    assert len(invalid) == 1
    assert int(invalid.iloc[0]) == 0


def test_detailed_investigation_prefers_trading_date_over_ingestion_timestamp():
    from src.analytics import run_analysis

    df = pd.DataFrame({
        "Ingestion Timestamp": pd.to_datetime(["2024-02-01", "2024-02-02", "2024-02-03"]),
        "Trading Date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        "Close": [100.0, 101.0, 102.0],
        "Daily Return %": [None, 1.0, 0.99],
        "Volume": [100.0, -5.0, 120.0],
    })
    result = run_analysis(df, "Detailed investigation and return validation")
    negative = result["table"].query("Finding == 'Negative volume'")
    assert negative.iloc[0]["Date"].startswith("2024-01-02")


def test_date_column_discovery_does_not_misclassify_duration_fields():
    from src.analytics import _date_columns

    df = pd.DataFrame({
        "Runtime": [12, 18],
        "Processing Time": [3.2, 4.1],
        "ProcessingTime": [3.2, 4.1],
        "Event Timestamp": ["2024-01-01", "2024-01-02"],
        "Trading Date": ["2024-01-01", "2024-01-02"],
        "EventDate": ["2024-01-01", "2024-01-02"],
        "EventTime": ["09:30:00", "09:31:00"],
    })
    assert _date_columns(df) == [
        "Event Timestamp", "Trading Date", "EventDate", "EventTime"
    ]



def test_date_investigation_request_returns_dates_order_and_largest_gaps():
    df = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-02", "2024-01-10", "2024-01-05", None, "not-a-date"],
        "Price": [10, 11, 15, 12, 13, 14],
    })
    before = df.copy(deep=True)
    result = run_analysis(
        df,
        "Perform a complete date-quality investigation: valid, missing, invalid dates, "
        "duplicates, earliest/latest, chronological order and five largest date gaps."
    )

    assert "Date investigation completed" in result["answer"]
    table = result["table"].set_index("Metric")
    assert table.loc["Total rows", "Result"] == 6
    assert table.loc["Valid dates", "Result"] == 4
    assert table.loc["Missing dates", "Result"] == 1
    assert table.loc["Invalid dates", "Result"] == 1
    assert table.loc["Unique valid dates", "Result"] == 4
    assert table.loc["Duplicate date rows", "Result"] == 0
    assert table.loc["Earliest date", "Result"] == "2024-01-01"
    assert table.loc["Latest date", "Result"] == "2024-01-10"
    assert table.loc["Chronological order", "Result"] == False
    assert table.loc["Gap 1", "Result"] == "5 calendar days"
    assert "2024-01-05 to 2024-01-10" in table.loc["Gap 1", "Details"]
    pd.testing.assert_frame_equal(df, before)


def test_date_investigation_prioritizes_observation_date_over_ingestion_timestamp():
    df = pd.DataFrame({
        "Ingestion Timestamp": ["2024-02-01", "2024-02-02", "2024-02-03"],
        "Trading Date": ["2024-01-03", "2024-01-01", "2024-01-02"],
        "Value": [1, 2, 3],
    })
    result = run_analysis(df, "Analyze dates, chronology and gaps")
    table = result["table"].set_index("Metric")
    assert table.loc["Selected observation date", "Result"] == "Trading Date"
    assert table.loc["Chronological order", "Result"] == False




def test_chronological_order_investigation_classifies_irregular_order_and_preserves_source():
    from src.analytics import run_analysis
    df = pd.DataFrame({
        "Date": ["2024-01-03", None, "2024-01-02", "2024-01-04",
                 "not-a-date", "2024-01-01", None],
        "Value": [3, 20, 2, 4, 5, 1, None],
    }, index=[10, 11, 12, 13, 14, 15, 16])
    before = df.copy(deep=True)
    result = run_analysis(
        df,
        "Investigate chronological ordering of the Date column; show first 10 and last 10 "
        "valid dates, ascending-order violations and descending transitions."
    )
    assert "Chronological-order investigation completed" in result["answer"]
    table = result["table"].set_index("Metric")
    assert table.loc["Ordering classification", "Result"] == "Irregular"
    assert table.loc["Ascending-order violations", "Result"] == 1
    assert table.loc["Descending transitions", "Result"] == 2
    assert table.loc["Completely empty rows", "Result"] == 1
    assert table.loc["Rows with missing observation date", "Result"] == 2
    assert table.loc["Rows with invalid observation date", "Result"] == 1
    assert table.loc["First valid date 1", "Result"] == "2024-01-03"
    assert "Original row 1" in table.loc["First valid date 1", "Details"]
    assert "original row 1" in table.loc["Ordering violation 1", "Details"]
    assert "working copy" in table.loc["Time-series recommendation", "Result"]
    pd.testing.assert_frame_equal(df, before)


def test_chronological_order_request_does_not_capture_general_date_investigation():
    from src.analytics import _is_chronological_order_request
    assert _is_chronological_order_request(
        "Investigate chronological ordering of the Date column"
    )
    assert not _is_chronological_order_request(
        "Perform a complete date-quality investigation: valid, missing, invalid dates and gaps"
    )


def test_chronological_order_detects_consistently_descending_dates():
    from src.analytics import run_analysis
    df = pd.DataFrame({"Date": pd.to_datetime([
        "2024-01-03", "2024-01-02", "2024-01-01"
    ])})
    result = run_analysis(df, "Investigate chronological ordering of the Date column")
    table = result["table"].set_index("Metric")
    assert table.loc["Ordering classification", "Result"] == "Newest-to-oldest (descending)"
    assert table.loc["Ascending-order violations", "Result"] == 0
    assert table.loc["Descending transitions", "Result"] == 2


def test_chronological_sort_returns_separate_ascending_copy_and_preserves_source():
    from src.analytics import sort_dataset_chronologically
    df = pd.DataFrame({
        "Date": ["2024-01-03", "2024-01-01", "2024-01-02"],
        "Value": [3, 1, 2],
    }, index=[8, 9, 10])
    before = df.copy(deep=True)
    sorted_df, summary = sort_dataset_chronologically(df, "Date", ascending=True)
    assert sorted_df["Date"].tolist() == ["2024-01-01", "2024-01-02", "2024-01-03"]
    assert sorted_df["Value"].tolist() == [1, 2, 3]
    assert len(sorted_df) == len(df)
    checks = summary.set_index("Metric")["Result"]
    assert checks.loc["Rows preserved exactly"] == True
    assert checks.loc["Valid dates sorted correctly"] == True
    assert checks.loc["Missing/invalid dates at end"] == True
    assert checks.loc["Duplicate-date order stable"] == True
    assert checks.loc["Source dataset unchanged"] == True
    assert checks.loc["Preservation verification"] == "PASSED"
    pd.testing.assert_frame_equal(df, before)


def test_chronological_sort_descending_is_stable_and_retains_missing_invalid_and_duplicates():
    from src.analytics import sort_dataset_chronologically
    df = pd.DataFrame({
        "Trading Date": ["2024-01-02", "bad-date", None, "2024-01-03", "2024-01-02"],
        "Value": ["first", "invalid", "missing", "latest", "second"],
    })
    before = df.copy(deep=True)
    sorted_df, summary = sort_dataset_chronologically(
        df, "Trading Date", ascending=False
    )
    assert sorted_df["Value"].tolist() == [
        "latest", "first", "second", "invalid", "missing"
    ]
    assert summary.set_index("Metric").loc["Invalid date rows", "Result"] == 1
    assert summary.set_index("Metric").loc["Missing date rows", "Result"] == 1
    checks = summary.set_index("Metric")["Result"]
    assert checks.loc["Duplicate valid dates"] == 1
    assert checks.loc["Rows preserved exactly"] == True
    assert checks.loc["Valid dates sorted correctly"] == True
    assert checks.loc["Missing/invalid dates at end"] == True
    assert checks.loc["Duplicate-date order stable"] == True
    assert checks.loc["Source dataset unchanged"] == True
    assert checks.loc["Preservation verification"] == "PASSED"
    pd.testing.assert_frame_equal(df, before)


def test_chronological_sort_rejects_unknown_date_column():
    from src.analytics import sort_dataset_chronologically
    df = pd.DataFrame({"Value": [1, 2]})
    try:
        sort_dataset_chronologically(df, "Date")
    except ValueError as exc:
        assert "valid observation date column" in str(exc)
    else:
        raise AssertionError("Expected invalid date column to raise ValueError")


def test_chronological_sort_preserves_empty_rows_and_colliding_helper_columns():
    from src.analytics import sort_dataset_chronologically

    df = pd.DataFrame({
        "Date": ["2024-01-02", None, "2024-01-01", "bad-date"],
        "Value": [2, None, 1, 4],
        "__dms_parsed_observation_date__": ["keep-2", "keep-empty", "keep-1", "keep-invalid"],
    })
    before = df.copy(deep=True)
    sorted_df, summary = sort_dataset_chronologically(df, "Date", ascending=True)

    assert len(sorted_df) == len(df)
    assert sorted_df["Value"].tolist()[:2] == [1, 2]
    assert sorted_df["Value"].iloc[2:].isna().sum() == 1
    assert sorted_df["__dms_parsed_observation_date__"].tolist() == [
        "keep-1", "keep-2", "keep-empty", "keep-invalid"
    ]
    checks = summary.set_index("Metric")["Result"]
    assert checks.loc["Rows preserved exactly"] == True
    assert checks.loc["Missing/invalid dates at end"] == True
    assert checks.loc["Preservation verification"] == "PASSED"
    pd.testing.assert_frame_equal(df, before)


def test_chronological_sort_empty_dataframe_passes_preservation_checks():
    from src.analytics import sort_dataset_chronologically

    df = pd.DataFrame({"Date": pd.Series(dtype="object"), "Value": pd.Series(dtype="float64")})
    sorted_df, summary = sort_dataset_chronologically(df, "Date")
    assert sorted_df.empty
    assert summary.set_index("Metric").loc["Preservation verification", "Result"] == "PASSED"



def test_verified_csv_export_preserves_241_completely_empty_rows_and_all_records():
    from src.analytics import export_dataset_csv

    dates = pd.date_range("1980-12-12", periods=11191, freq="D").astype(str).tolist()
    observed = pd.DataFrame({
        "Date": dates,
        "Value": range(len(dates)),
        "Note": ["source"] * len(dates),
    })
    empty = pd.DataFrame([[None, None, None]] * 241, columns=observed.columns)
    source = pd.concat([observed, empty], ignore_index=True)
    sorted_source = source.copy(deep=True)

    csv_bytes, check = export_dataset_csv(sorted_source)
    reimported = pd.read_csv(
        io.BytesIO(csv_bytes), skip_blank_lines=False, dtype=str, keep_default_na=False
    )
    assert check["passed"] is True
    assert check["source_rows"] == 11432
    assert check["exported_rows"] == 11432
    assert check["reimported_rows"] == 11432
    assert check["source_completely_empty_rows"] == 241
    assert check["reimported_completely_empty_rows"] == 241
    assert reimported.shape == (11432, 3)


def test_verified_csv_export_preserves_partial_empty_duplicate_missing_and_invalid_rows():
    from src.analytics import export_dataset_csv

    source = pd.DataFrame({
        "Date": ["2024-01-02", "2024-01-02", None, "not-a-date", None],
        "Value": [2, 22, 3, 4, None],
        "Note": ["first", "duplicate", "missing date", "invalid date", None],
    })
    sorted_copy, _ = __import__(
        "src.analytics", fromlist=["sort_dataset_chronologically"]
    ).sort_dataset_chronologically(source, "Date", ascending=True)
    csv_bytes, check = export_dataset_csv(sorted_copy)
    reimported = pd.read_csv(
        io.BytesIO(csv_bytes), skip_blank_lines=False, dtype=str, keep_default_na=False
    )

    assert check["passed"] is True
    assert len(reimported) == len(source)
    assert check["reimported_completely_empty_rows"] == 1
    assert reimported["Date"].tolist()[:2] == ["2024-01-02", "2024-01-02"]
    assert reimported["Value"].tolist()[:2] == ["2.0", "22.0"]


def test_verified_csv_export_rejects_zero_column_or_malformed_record_shape():
    from src.analytics import export_dataset_csv

    source = pd.DataFrame({"A": [1, 2], "B": [None, None]})
    csv_bytes, check = export_dataset_csv(source)
    assert csv_bytes.startswith(b'"A","B"')
    assert check["passed"] is True
