@'
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="EcoTwin — Urban Carbon Dispersal Dashboard",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e2e8f0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("EcoTwin Navigation")
page = st.sidebar.radio(
    "Select View",
    ["Overview", "Policy Comparison", "Episode Explorer", "EDA Insights"],
)

reports_dir = Path("reports")
summary_path = reports_dir / "evaluation_summary.json"
episodes_path = reports_dir / "episode_metrics.csv"
eda_path = reports_dir / "eda_summary.json"

st.title("EcoTwin: Reinforcement Learning for Urban Carbon Dispersal")
st.caption("Week 2 Interactive Dashboard — Open visitor access (no login required)")

if page == "EDA Insights":
    if not eda_path.exists():
        st.info(
            "EDA summary not found yet. Run `python -m src.eda_summary` "
            "to generate `reports/eda_summary.json`."
        )
        st.stop()

    eda_data = json.loads(eda_path.read_text(encoding="utf-8"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", eda_data.get("rows", 0))
    c2.metric("Zones", eda_data.get("zones", 0))
    c3.metric("Mean Carbon (ppm)", eda_data.get("overall_mean_carbon_ppm", 0))
    c4.metric("Wind-Carbon Corr", eda_data.get("wind_carbon_correlation", 0))

    zone_df = pd.DataFrame(eda_data.get("zone_summary", []))
    if not zone_df.empty:
        st.subheader("Zone-Wise Emission & Carbon Summary")
        fig_zone = px.bar(
            zone_df,
            x="zone_id",
            y="mean_carbon_ppm",
            color="zone_id",
            title="Mean Ambient Carbon by Zone (ppm)",
            template="plotly_white",
        )
        st.plotly_chart(fig_zone, use_container_width=True)
        st.dataframe(zone_df, use_container_width=True)

    peaks_df = pd.DataFrame(eda_data.get("top_3_peak_hours", []))
    if not peaks_df.empty:
        st.subheader("Top 3 Peak Carbon Hours")
        st.dataframe(peaks_df, use_container_width=True)
    st.stop()

if not summary_path.exists() or not episodes_path.exists():
    st.info(
        "Evaluation reports not found yet. Run `python -m src.evaluate --episodes 10` "
        "to generate `reports/evaluation_summary.json` and `reports/episode_metrics.csv`."
    )
    st.stop()

with summary_path.open("r", encoding="utf-8") as f:
    summary_data = json.load(f)

summary_df = pd.DataFrame(summary_data)
episodes_df = pd.read_csv(episodes_path)

if page == "Overview":
    st.subheader("Summary Metrics")
    cols = st.columns(len(summary_df))
    for col, (_, row) in zip(cols, summary_df.iterrows()):
        col.metric(
            label=str(row["policy"]),
            value=f"{row['mean_reward']:.2f}",
            delta=f"Final C: {row['mean_final_carbon']:.2f}",
            delta_color="inverse",
        )
    st.dataframe(summary_df, use_container_width=True)

elif page == "Policy Comparison":
    st.subheader("Mean Reward & Final Carbon by Policy")
    fig_reward = px.bar(
        summary_df,
        x="policy",
        y="mean_reward",
        color="policy",
        title="Mean Episode Reward (Higher is Better)",
        template="plotly_white",
    )
    st.plotly_chart(fig_reward, use_container_width=True)

    fig_carbon = px.bar(
        summary_df,
        x="policy",
        y="mean_final_carbon",
        color="policy",
        title="Mean Final Carbon Concentration (Lower is Better)",
        template="plotly_white",
    )
    st.plotly_chart(fig_carbon, use_container_width=True)

else:
    st.subheader("Episode-Level Trajectory Explorer")
    selected_policies = st.multiselect(
        "Policies",
        options=sorted(episodes_df["policy"].unique()),
        default=sorted(episodes_df["policy"].unique()),
    )
    filtered_df = episodes_df[episodes_df["policy"].isin(selected_policies)]
    fig_line = px.line(
        filtered_df,
        x="episode",
        y="mean_carbon",
        color="policy",
        markers=True,
        title="Mean Carbon Across Episodes",
        template="plotly_white",
    )
    st.plotly_chart(fig_line, use_container_width=True)
    st.dataframe(filtered_df, use_container_width=True)
'@ | Set-Content -Path app\dashboard.py -Encoding UTF8