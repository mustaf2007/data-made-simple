import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

def train_model(df, target, features, model_kind, test_size=.2):
    if not features:
        raise ValueError("Choose at least one feature.")
    data = df[features + [target]].copy().replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=[target])
    if len(data) < 10:
        raise ValueError("At least 10 rows with a non-missing target are required.")
    X, y = data[features], data[target]
    if not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Regression target must be numeric.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    estimator = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
    }[model_kind]
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    metrics = {
        "R²": float(r2_score(y_test, pred)),
        "MAE": float(mean_absolute_error(y_test, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
    }
    model = pipe.named_steps["model"]
    values = getattr(model, "feature_importances_", None)
    if values is None:
        values = np.abs(np.asarray(getattr(model, "coef_", np.zeros(len(features)))).ravel())
    importance = pd.DataFrame({
        "Feature": features, "Importance": np.asarray(values).ravel()
    }).sort_values("Importance", ascending=False)
    return {
        "pipeline": pipe, "target": target, "features": features,
        "metrics": metrics, "importance": importance,
        "train_rows": len(X_train), "test_rows": len(X_test),
        "kind": "regression",
    }

def train_classifier(df, target, features, model_kind, test_size=.2):
    if not features:
        raise ValueError("Choose at least one feature.")
    data = df[features + [target]].copy().replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=[target])
    if len(data) < 12:
        raise ValueError("At least 12 rows with a non-missing target are required.")
    y_raw = data[target].astype(str)
    counts = y_raw.value_counts()
    if len(counts) < 2:
        raise ValueError("Classification requires at least two target classes.")
    if counts.min() < 2:
        raise ValueError("Each target class needs at least two examples for stratified evaluation.")
    if len(counts) > 30:
        raise ValueError("This starter workflow supports up to 30 target classes.")
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    X = data[features]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    estimator = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
        ),
    }[model_kind]
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    metrics = {
        "Accuracy": float(accuracy_score(y_test, pred)),
        "Precision (weighted)": float(precision_score(y_test, pred, average="weighted", zero_division=0)),
        "Recall (weighted)": float(recall_score(y_test, pred, average="weighted", zero_division=0)),
        "F1 (weighted)": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
    }
    model = pipe.named_steps["model"]
    values = getattr(model, "feature_importances_", None)
    if values is None:
        coef = np.asarray(getattr(model, "coef_", np.zeros((1, len(features)))))
        values = np.mean(np.abs(coef), axis=0)
    importance = pd.DataFrame({
        "Feature": features, "Importance": np.asarray(values).ravel()
    }).sort_values("Importance", ascending=False)
    cm = confusion_matrix(y_test, pred, labels=np.arange(len(encoder.classes_)))
    cm_df = pd.DataFrame(cm, index=encoder.classes_, columns=encoder.classes_)
    return {
        "pipeline": pipe, "target": target, "features": features,
        "metrics": metrics, "importance": importance, "confusion": cm_df,
        "encoder": encoder, "train_rows": len(X_train), "test_rows": len(X_test),
        "kind": "classification",
    }

def predict_one(outcome, values):
    row = pd.DataFrame([{f: values[f] for f in outcome["features"]}])
    prediction = outcome["pipeline"].predict(row)[0]
    if outcome.get("kind") == "classification":
        return str(outcome["encoder"].inverse_transform([int(prediction)])[0])
    return float(prediction)

def forecast_series(df, date_col, value_col, periods=6):
    """Transparent baseline forecast: fit a linear trend to equally spaced observations."""
    data = df[[date_col, value_col]].copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data[value_col] = pd.to_numeric(data[value_col], errors="coerce")
    data = data.dropna().sort_values(date_col)
    if len(data) < 6:
        raise ValueError("At least six valid dated observations are required.")
    # Aggregate duplicate dates to one observation per date.
    data = data.groupby(date_col, as_index=False)[value_col].mean().sort_values(date_col)
    if len(data) < 6:
        raise ValueError("At least six distinct dates are required.")
    x = np.arange(len(data)).reshape(-1, 1)
    model = LinearRegression().fit(x, data[value_col].to_numpy())
    fitted = model.predict(x)
    future_x = np.arange(len(data), len(data) + periods).reshape(-1, 1)
    predictions = model.predict(future_x)
    delta = data[date_col].diff().dropna().median()
    if pd.isna(delta) or delta <= pd.Timedelta(0):
        raise ValueError("Could not infer a positive time interval from the date column.")
    future_dates = [data[date_col].iloc[-1] + delta * (i + 1) for i in range(periods)]
    forecast = pd.DataFrame({date_col: future_dates, "Forecast": predictions})
    fitted_frame = data.copy()
    fitted_frame["Trend fit"] = fitted
    mae = float(mean_absolute_error(data[value_col], fitted))
    return {"history": data, "fitted": fitted_frame, "forecast": forecast,
            "mae_in_sample": mae, "method": "Linear trend baseline"}
