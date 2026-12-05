import io
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

def build_report(name, df):
    numeric = df.select_dtypes("number")
    lines = [f"# Data Made Simple Report: {name}", "", "## Dataset overview",
             f"- Rows: {len(df):,}", f"- Columns: {len(df.columns):,}",
             f"- Missing cells: {int(df.isna().sum().sum()):,}",
             f"- Duplicate rows: {int(df.duplicated().sum()):,}", "",
             "## Column types"]
    lines += [f"- **{c}**: {df[c].dtype} ({int(df[c].isna().sum())} missing)" for c in df.columns]
    if not numeric.empty:
        lines += ["", "## Descriptive statistics", numeric.describe().round(3).to_markdown()]
    lines += ["", "## Limitations", "This report describes the uploaded dataset. It does not establish causality or verify the source data."]
    return "\n".join(lines)

def make_excel_bytes(df):
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Data", index=False)
        df.describe(include="all").transpose().to_excel(writer, sheet_name="Summary")
        pd.DataFrame({"column": df.columns, "missing": df.isna().sum().values,
                      "unique": df.nunique(dropna=True).values}).to_excel(writer, sheet_name="Quality", index=False)
    return out.getvalue()

def make_pdf_bytes(name, df):
    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [Paragraph(f"Data Made Simple Report: {name}", styles["Title"]), Spacer(1, 12),
             Paragraph(f"Rows: {len(df):,} | Columns: {len(df.columns):,}", styles["BodyText"]),
             Paragraph(f"Missing cells: {int(df.isna().sum().sum()):,} | Duplicate rows: {int(df.duplicated().sum()):,}", styles["BodyText"]),
             Spacer(1, 12), Paragraph("Column profile", styles["Heading2"])]
    data = [["Column","Type","Missing","Unique"]]
    for c in df.columns: data.append([str(c), str(df[c].dtype), str(int(df[c].isna().sum())), str(int(df[c].nunique()))])
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#26364a")),
                               ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.25,colors.grey),
                               ("FONTSIZE",(0,0),(-1,-1),8),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story.append(table)
    doc.build(story)
    return out.getvalue()
