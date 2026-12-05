import pandas as pd
import plotly.express as px

def run_analysis(df, question):
    q = question.lower()
    numeric = df.select_dtypes("number")
    if any(w in q for w in ["missing", "null", "na"]):
        table = pd.DataFrame({"Missing": df.isna().sum(), "Missing %": (df.isna().mean()*100).round(2)})
        return {"answer": f"Dataset contains **{int(df.isna().sum().sum()):,} missing cells** across {len(df.columns)} columns.", "table": table, "chart": None}
    if any(w in q for w in ["correlation", "correlate", "related"]):
        if numeric.shape[1] < 2: return {"answer": "At least two numeric columns are needed to calculate correlations.", "table": None, "chart": None}
        corr = numeric.corr(numeric_only=True)
        pairs = corr.where(~(corr == 1)).stack().sort_values(key=lambda x: x.abs(), ascending=False)
        top = pairs[~pairs.index.map(lambda p: p[0] > p[1])].head(10)
        table = top.rename("Correlation").reset_index().rename(columns={"level_0":"Variable 1","level_1":"Variable 2"})
        return {"answer": "The strongest pairwise correlations are shown below. Correlation does not establish causation.", "table": table, "chart": None}
    if any(w in q for w in ["average", "mean", "describe", "summary", "statistics"]):
        if numeric.empty: return {"answer": "No numeric columns were detected.", "table": None, "chart": None}
        return {"answer": "Descriptive statistics for numeric variables:", "table": numeric.describe().T, "chart": None}
    if any(w in q for w in ["duplicate"]):
        return {"answer": f"The dataset contains **{int(df.duplicated().sum()):,} duplicate rows**.", "table": None, "chart": None}
    return {"answer": "I can calculate missing values, duplicates, descriptive statistics and numeric correlations. For more specific questions, use the AI Assistant and configure an Abacus AI API key.", "table": None, "chart": None}

def make_chart(df, chart_type, x, y):
    if chart_type == "Histogram": return px.histogram(df, x=x, title=f"Distribution of {x}")
    if y is None: raise ValueError("Select a Y-axis column.")
    if chart_type == "Bar": return px.bar(df, x=x, y=y, title=f"{y} by {x}")
    if chart_type == "Line": return px.line(df, x=x, y=y, title=f"{y} over {x}")
    if chart_type == "Scatter": return px.scatter(df, x=x, y=y, title=f"{y} vs {x}")
    if chart_type == "Box": return px.box(df, x=x, y=y, title=f"{y} by {x}")
    raise ValueError("Unsupported chart type.")
