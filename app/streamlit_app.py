import sqlite3
import json
import pandas as pd
import streamlit as st

from driftguard.diagnosis.root_cause import diagnose_day
from driftguard.decisions.rules import recommend_action

DB_PATH = "data/driftguard.db"

st.set_page_config(page_title="DriftGuard", layout="wide")
st.title("DriftGuard — CMAPSS Turbofan Drift Monitor")

@st.cache_data
def load_results():
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM drift_results", con)
    con.close()
    return df

df = load_results()
@st.cache_data
def load_incidents():
    import pandas as pd
    from glob import glob

    files = sorted(glob("data/batches/*.parquet"))
    rows = []
    for f in files:
        b = pd.read_parquet(f, columns=["batch_date", "incident_type"])
        batch_date = str(b["batch_date"].iloc[0])
        incident = str(b["incident_type"].iloc[0]) if "incident_type" in b.columns else "UNKNOWN"
        rows.append({"batch_date": batch_date, "incident_type": incident})
    inc = pd.DataFrame(rows).sort_values("batch_date")
    return inc
def build_markdown_report(selected_date: str, df_all: pd.DataFrame) -> str:
    day = df_all[df_all["batch_date"] == selected_date].copy()

    # Top severe + watch
    sev_order = {"severe": 0, "watch": 1, "none": 2}
    day["sev_rank"] = day["severity"].map(sev_order)
    day = day.sort_values(["sev_rank", "score"], ascending=[True, False])

    top = day[["feature", "metric", "score", "severity"]].head(15)

    diagnosis = diagnose_day(selected_date)
    action = recommend_action(selected_date)
    st.markdown("## Export Report")
    report_md = build_markdown_report(selected_date, df)
    st.download_button(
        label="Download Markdown Report",
        data=report_md,
        file_name=f"driftguard_report_{selected_date}.md",
        mime="text/markdown",
    )


    lines = []
    lines.append(f"# DriftGuard Report — {selected_date}")
    lines.append("")
    lines.append(f"**Diagnosis:** {diagnosis}")
    lines.append("")
    lines.append(f"**Recommended action:** {action}")
    lines.append("")
    lines.append("## Top Drift Signals")
    lines.append("")
    lines.append("| Feature | Metric | Score | Severity |")
    lines.append("|---|---:|---:|---|")
    for _, r in top.iterrows():
        lines.append(f"| {r['feature']} | {r['metric']} | {float(r['score']):.6f} | {r['severity']} |")
    lines.append("")
    lines.append("## Notes")
    lines.append("- Scores come from PSI / KS / Wasserstein for sensors, JS for regimes, and prediction drift for y_pred.")
    lines.append("- ‘Severe’ indicates action is likely required (or investigation, depending on diagnosis).")

    return "\n".join(lines)



dates = sorted(df["batch_date"].unique())
selected_date = st.sidebar.selectbox("Select batch date", dates, index=max(0, len(dates)-1))
st.markdown("## Incident Timeline")
inc = load_incidents()

# add diagnosis + action columns
inc["diagnosis"] = inc["batch_date"].apply(diagnose_day)
inc["action"] = inc["batch_date"].apply(recommend_action)

st.dataframe(inc, width="stretch")


st.sidebar.markdown("---")
st.sidebar.write("Diagnosis:")
st.sidebar.success(diagnose_day(selected_date))
st.sidebar.write("Recommended action:")
st.sidebar.info(recommend_action(selected_date))

# Overview KPIs
col1, col2, col3 = st.columns(3)
severe_count = df[(df["batch_date"]==selected_date) & (df["severity"]=="severe")].shape[0]
watch_count  = df[(df["batch_date"]==selected_date) & (df["severity"]=="watch")].shape[0]
none_count   = df[(df["batch_date"]==selected_date) & (df["severity"]=="none")].shape[0]
col1.metric("Severe", severe_count)
col2.metric("Watch", watch_count)
col3.metric("None", none_count)

st.markdown("## Feature Drift Leaderboard")
day_df = df[df["batch_date"] == selected_date].copy()
day_df = day_df.sort_values(["severity","score"], ascending=[True, False])

# Make severity sortable (severe first)
sev_order = {"severe": 0, "watch": 1, "none": 2}
day_df["sev_rank"] = day_df["severity"].map(sev_order)
day_df = day_df.sort_values(["sev_rank","score"], ascending=[True, False]).drop(columns=["sev_rank"])

st.dataframe(day_df[["feature","metric","score","p_value","severity"]], use_container_width=True)

st.markdown("## Trend View")
trend_feature = st.selectbox("Feature", sorted(df["feature"].unique()))
trend_metric = st.selectbox("Metric", sorted(df["metric"].unique()))
trend = df[(df["feature"]==trend_feature) & (df["metric"]==trend_metric)].copy()
trend = trend.sort_values("batch_date")
st.line_chart(trend.set_index("batch_date")["score"])

st.markdown("## Drill-down: Details JSON")
row = st.selectbox(
    "Select a row for details",
    options=list(range(len(day_df))),
    format_func=lambda i: f'{day_df.iloc[i]["feature"]} / {day_df.iloc[i]["metric"]} / {day_df.iloc[i]["severity"]}'
)
details = day_df.iloc[row]["details_json"]
try:
    st.json(json.loads(details) if details else {})
except Exception:
    st.write(details)

def build_markdown_report(selected_date: str, df_all: pd.DataFrame) -> str:
    day = df_all[df_all["batch_date"] == selected_date].copy()

    # Top severe + watch
    sev_order = {"severe": 0, "watch": 1, "none": 2}
    day["sev_rank"] = day["severity"].map(sev_order)
    day = day.sort_values(["sev_rank", "score"], ascending=[True, False])

    top = day[["feature", "metric", "score", "severity"]].head(15)

    diagnosis = diagnose_day(selected_date)
    action = recommend_action(selected_date)
    

    lines = []
    lines.append(f"# DriftGuard Report — {selected_date}")
    lines.append("")
    lines.append(f"**Diagnosis:** {diagnosis}")
    lines.append("")
    lines.append(f"**Recommended action:** {action}")
    lines.append("")
    lines.append("## Top Drift Signals")
    lines.append("")
    lines.append("| Feature | Metric | Score | Severity |")
    lines.append("|---|---:|---:|---|")
    for _, r in top.iterrows():
        lines.append(f"| {r['feature']} | {r['metric']} | {float(r['score']):.6f} | {r['severity']} |")
    lines.append("")
    lines.append("## Notes")
    lines.append("- Scores come from PSI / KS / Wasserstein for sensors, JS for regimes, and prediction drift for y_pred.")
    lines.append("- ‘Severe’ indicates action is likely required (or investigation, depending on diagnosis).")

    return "\n".join(lines)

