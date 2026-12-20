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
    ["Overview", "Policy Comparison", "Episode Explorer"],
)

reports_dir = Path("reports")
summary_path = reports_dir / "evaluation_summary.json"
episodes_path = reports_dir / "episode_metrics.csv"

st.title("EcoTwin: Reinforcement Learning for Urban Carbon Dispersal")
st.caption("Week 1 Interactive Dashboard — Open visitor access (no login required)")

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