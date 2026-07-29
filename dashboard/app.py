"""
dashboard/app.py
Streamlit comparison dashboard. Run: streamlit run dashboard/app.py
"""

from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import REPORTS_DIR, METRIC_WEIGHTS

st.set_page_config(
    page_title="LLM Eval Framework",
    page_icon="🧪",
    layout="wide",
)

st.title("🧪 LLM Evaluation Framework")
st.markdown("Benchmark dashboard — OpenAI GPT-4o · Mistral 7B · LLaMA 3.3 70B via Groq")

# ── Load data ─────────────────────────────────────────────────────────────────

@st.cache_data
def load_reports():
    raw_files = sorted(REPORTS_DIR.glob("results_*.csv"), reverse=True)
    sum_files = sorted(REPORTS_DIR.glob("summary_*.csv"), reverse=True)
    return raw_files, sum_files


raw_files, sum_files = load_reports()

if not raw_files:
    st.warning("No results found. Run `python run_eval.py` first.")
    st.stop()

# File selector
col1, col2 = st.columns(2)
with col1:
    selected_raw = st.selectbox("Raw results file", [f.name for f in raw_files])
with col2:
    selected_sum = st.selectbox("Summary file", [f.name for f in sum_files])

raw_df = pd.read_csv(REPORTS_DIR / selected_raw)
sum_df = pd.read_csv(REPORTS_DIR / selected_sum)

providers = sum_df["provider"].tolist()
COLORS = px.colors.qualitative.Plotly

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Filters")
    selected_providers = st.multiselect("Providers", providers, default=providers)
    selected_cats = st.multiselect(
        "Task categories",
        raw_df["category"].unique().tolist(),
        default=raw_df["category"].unique().tolist(),
    )
    st.divider()
    st.header("Metric weights")
    weights = {}
    for metric, default in METRIC_WEIGHTS.items():
        weights[metric] = st.slider(metric, 0.0, 1.0, default, 0.05)

filtered_raw = raw_df[
    raw_df["provider"].isin(selected_providers) &
    raw_df["category"].isin(selected_cats)
]

# ── KPI cards ─────────────────────────────────────────────────────────────────

st.subheader("📊 Provider Summary")
kpi_cols = st.columns(len(selected_providers))
for i, prov in enumerate(selected_providers):
    row = sum_df[sum_df["provider"] == prov]
    if row.empty:
        continue
    row = row.iloc[0]
    with kpi_cols[i]:
        st.metric(prov.upper(), f"{row.get('weighted_score', 0):.3f}", "weighted score")
        st.caption(f"Accuracy: {row.get('accuracy_mean', 0):.2%}")
        st.caption(f"Hallucination: {row.get('hallucination_rate_mean', 0):.2%}")
        st.caption(f"Latency/tok: {row.get('latency_ms_per_tok_mean', 0):.1f} ms")
        st.caption(f"Cost/1k: ${row.get('cost_per_1k_output_mean', 0):.5f}")

st.divider()

# ── Radar chart ───────────────────────────────────────────────────────────────

st.subheader("🕸️ Metric Radar")

radar_metrics = ["accuracy_mean", "schema_compliance_mean"]
radar_labels = ["Accuracy", "Schema Compliance", "Faithfulness\n(1-Hallucination)", "Speed\n(inverted)", "Cost\n(inverted)"]

fig_radar = go.Figure()
for prov in selected_providers:
    row = sum_df[sum_df["provider"] == prov]
    if row.empty:
        continue
    r = row.iloc[0]
    values = [
        r.get("accuracy_mean", 0),
        r.get("schema_compliance_mean", 0),
        1 - r.get("hallucination_rate_mean", 0),
        max(0, 1 - r.get("latency_ms_per_tok_mean", 100) / 200),
        max(0, 1 - r.get("cost_per_1k_output_mean", 0.05) / 0.05),
    ]
    fig_radar.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=radar_labels + [radar_labels[0]],
        fill="toself",
        name=prov.upper(),
    ))

fig_radar.update_layout(
    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
    showlegend=True,
    height=450,
)
st.plotly_chart(fig_radar, use_container_width=True)

# ── Per-category breakdown ────────────────────────────────────────────────────

st.subheader("📂 Accuracy by Category")
cat_acc = (
    filtered_raw.groupby(["provider", "category"])["accuracy"]
    .mean()
    .reset_index()
    .rename(columns={"accuracy": "mean_accuracy"})
)
fig_cat = px.bar(
    cat_acc,
    x="category",
    y="mean_accuracy",
    color="provider",
    barmode="group",
    range_y=[0, 1],
    labels={"mean_accuracy": "Mean Accuracy", "category": "Task Category"},
)
st.plotly_chart(fig_cat, use_container_width=True)

# ── Latency vs Cost scatter ───────────────────────────────────────────────────

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("⚡ Latency Distribution")
    fig_lat = px.box(
        filtered_raw[filtered_raw["success"] == True],
        x="provider",
        y="latency_ms_per_tok",
        color="provider",
        labels={"latency_ms_per_tok": "ms / output token"},
    )
    st.plotly_chart(fig_lat, use_container_width=True)

with col_b:
    st.subheader("💰 Cost vs Accuracy")
    scatter_df = sum_df[sum_df["provider"].isin(selected_providers)]
    fig_scatter = px.scatter(
        scatter_df,
        x="cost_per_1k_output_mean",
        y="accuracy_mean",
        color="provider",
        text="provider",
        size_max=20,
        labels={"cost_per_1k_output_mean": "Cost / 1k output tokens (USD)", "accuracy_mean": "Mean Accuracy"},
    )
    fig_scatter.update_traces(textposition="top center", marker=dict(size=16))
    st.plotly_chart(fig_scatter, use_container_width=True)

# ── Hallucination ─────────────────────────────────────────────────────────────

st.subheader("🔍 Hallucination Rate by Provider")
fig_hall = px.bar(
    sum_df[sum_df["provider"].isin(selected_providers)],
    x="provider",
    y="hallucination_rate_mean",
    color="provider",
    range_y=[0, 1],
    labels={"hallucination_rate_mean": "Hallucination Rate"},
)
st.plotly_chart(fig_hall, use_container_width=True)

# ── Raw data table ────────────────────────────────────────────────────────────

with st.expander("📋 Raw results table"):
    st.dataframe(
        filtered_raw[[
            "provider", "category", "prompt_id", "accuracy",
            "hallucination_rate", "latency_ms_per_tok",
            "cost_per_1k_output", "schema_compliance", "success"
        ]],
        use_container_width=True,
    )

# ── Recommendation ────────────────────────────────────────────────────────────

st.divider()
if not sum_df.empty:
    best = sum_df.sort_values("weighted_score", ascending=False).iloc[0]
    st.success(
        f"🏆 **Recommended Provider: {best['provider'].upper()}**  \n"
        f"Weighted score: {best['weighted_score']:.3f} | "
        f"Accuracy: {best['accuracy_mean']:.2%} | "
        f"Hallucination: {best['hallucination_rate_mean']:.2%} | "
        f"Cost/1k: ${best['cost_per_1k_output_mean']:.5f}"
    )

st.caption("LLM Evaluation Framework · github.com/sidharth-1005")
