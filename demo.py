"""Streamlit interactive demo for AutoDoseRL.

Run with:
    streamlit run demo.py
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

st.set_page_config(page_title="AutoDoseRL", page_icon="💉", layout="wide")
DEFAULT_MODEL_CANDIDATES = (
    "checkpoints/final_model.zip",
    "checkpoints/best_model.zip",
)


def load_model(model_path: str):
    """Load a trained PPO model."""
    from stable_baselines3 import PPO
    return PPO.load(model_path)


def get_default_model_path() -> str:
    """Prefer a model artifact that exists in this checkout."""
    for candidate in DEFAULT_MODEL_CANDIDATES:
        if os.path.exists(candidate):
            return candidate
    return DEFAULT_MODEL_CANDIDATES[0]


def run_episode(model, patient_name: str, seed: int = 0):
    """Run a single episode and return traces."""
    from autodoserl.env.wrapper import AutoDoseEnv

    env = AutoDoseEnv(patient_name=patient_name, seed=seed)
    obs, _ = env.reset()

    bg_trace = []
    insulin_trace = []
    iob_trace = []
    time_trace = []

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        bg_trace.append(info["bg"])
        insulin_trace.append(info["insulin"])
        iob_trace.append(info["iob"])
        time_trace.append(info["step"] * 5 / 60)  # hours
        done = terminated or truncated

    return {
        "bg": np.array(bg_trace),
        "insulin": np.array(insulin_trace),
        "iob": np.array(iob_trace),
        "time": np.array(time_trace),
    }


def compute_display_metrics(bg: np.ndarray, insulin: np.ndarray) -> dict:
    """Compute metrics for display."""
    from autodoserl.eval.metrics import compute_metrics
    m = compute_metrics(bg, insulin)
    return m.to_dict()


def create_glucose_plot(traces: dict) -> go.Figure:
    """Create an interactive Plotly glucose trace plot."""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.5, 0.25, 0.25],
        subplot_titles=("Blood Glucose", "Insulin Delivered", "Insulin on Board"),
    )

    time = traces["time"]
    bg = traces["bg"]

    # Target range shading
    fig.add_hrect(y0=70, y1=180, fillcolor="green", opacity=0.08, row=1, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.5, row=1, col=1)
    fig.add_hline(y=180, line_dash="dash", line_color="orange", opacity=0.5, row=1, col=1)
    fig.add_hline(y=54, line_dash="dot", line_color="darkred", opacity=0.5, row=1, col=1)

    # BG trace with color coding
    colors = np.where(bg < 70, "red", np.where(bg > 180, "orange", "#2196F3"))

    fig.add_trace(
        go.Scatter(
            x=time, y=bg,
            mode="lines",
            name="CGM",
            line=dict(color="#2196F3", width=2),
            hovertemplate="Time: %{x:.1f}h<br>BG: %{y:.0f} mg/dL",
        ),
        row=1, col=1,
    )

    # Insulin bars
    fig.add_trace(
        go.Bar(
            x=time, y=traces["insulin"],
            name="Insulin",
            marker_color="#FF9800",
            opacity=0.7,
            hovertemplate="Time: %{x:.1f}h<br>Dose: %{y:.3f}U",
        ),
        row=2, col=1,
    )

    # IOB trace
    fig.add_trace(
        go.Scatter(
            x=time, y=traces["iob"],
            mode="lines",
            name="IOB",
            line=dict(color="#9C27B0", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(156, 39, 176, 0.1)",
            hovertemplate="Time: %{x:.1f}h<br>IOB: %{y:.2f}U",
        ),
        row=3, col=1,
    )

    fig.update_yaxes(title_text="BG (mg/dL)", range=[20, 400], row=1, col=1)
    fig.update_yaxes(title_text="Insulin (U)", row=2, col=1)
    fig.update_yaxes(title_text="IOB (U)", row=3, col=1)
    fig.update_xaxes(title_text="Time (hours)", row=3, col=1)

    fig.update_layout(
        height=700,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=60, b=40),
    )

    return fig


def main():
    st.title("💉 AutoDoseRL")
    st.markdown("### Reinforcement Learning for Personalized Insulin Dosing")
    st.markdown("---")

    # Sidebar
    with st.sidebar:
        st.header("Configuration")

        # Model selection
        model_path = st.text_input(
            "Model path",
            value=get_default_model_path(),
            help="Path to trained PPO model",
        )

        # Patient selection
        patient_groups = {
            "Adults": [f"adult#00{i}" if i < 10 else f"adult#0{i}" for i in range(1, 11)],
            "Adolescents": [f"adolescent#00{i}" if i < 10 else f"adolescent#0{i}" for i in range(1, 11)],
            "Children": [f"child#00{i}" if i < 10 else f"child#0{i}" for i in range(1, 11)],
        }

        group = st.selectbox("Patient group", list(patient_groups.keys()))
        patient = st.selectbox("Patient", patient_groups[group])

        seed = st.number_input("Random seed (meal scenario)", min_value=0, max_value=9999, value=42)

        run_button = st.button("🚀 Run Simulation", type="primary", use_container_width=True)

    # Main content
    if run_button:
        if not os.path.exists(model_path):
            st.error(f"Model not found: {model_path}. Train a model first with `python train.py`.")
            return

        with st.spinner("Running simulation..."):
            model = load_model(model_path)
            traces = run_episode(model, patient, seed=seed)
            metrics = compute_display_metrics(traces["bg"], traces["insulin"])

        # Metrics cards
        st.markdown("### 📊 Results")
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            tir = metrics["tir"]
            st.metric("Time in Range", f"{tir:.1f}%", delta=f"{tir - 70:.1f}% vs target")
        with col2:
            st.metric("Time Below Range", f"{metrics['tbr']:.1f}%")
        with col3:
            st.metric("Time Above Range", f"{metrics['tar']:.1f}%")
        with col4:
            st.metric("Mean BG", f"{metrics['mean_bg']:.0f} mg/dL")
        with col5:
            st.metric("CV", f"{metrics['cv']:.1f}%")

        # Glucose plot
        st.markdown("### 📈 24-Hour Simulation")
        fig = create_glucose_plot(traces)
        st.plotly_chart(fig, use_container_width=True)

        # Additional stats
        with st.expander("Detailed Metrics"):
            left, right = st.columns(2)
            with left:
                st.markdown("**Glycemic Control**")
                st.write(f"- TIR (70-180): {metrics['tir']:.1f}%")
                st.write(f"- TBR (<70): {metrics['tbr']:.1f}%")
                st.write(f"- TBR severe (<54): {metrics['tbr_severe']:.1f}%")
                st.write(f"- TAR (>180): {metrics['tar']:.1f}%")
                st.write(f"- TAR severe (>250): {metrics['tar_severe']:.1f}%")
            with right:
                st.markdown("**Statistics**")
                st.write(f"- Mean BG: {metrics['mean_bg']:.0f} mg/dL")
                st.write(f"- Std BG: {metrics['std_bg']:.0f} mg/dL")
                st.write(f"- Min BG: {metrics['min_bg']:.0f} mg/dL")
                st.write(f"- Max BG: {metrics['max_bg']:.0f} mg/dL")
                st.write(f"- Total insulin: {metrics['total_insulin']:.1f} U")
                st.write(f"- Severe hypo events: {metrics['hypo_events']}")

    else:
        # Landing page
        st.info("👈 Configure the simulation in the sidebar and click **Run Simulation** to start.")

        st.markdown("""
        **AutoDoseRL** trains a deep reinforcement learning agent that learns personalized
        insulin dosing strategies directly from interaction with a patient simulator.

        **How it works:**
        1. The agent observes a rolling window of CGM readings, insulin-on-board, and time of day
        2. It outputs a continuous insulin dose, mapped through a non-linear transform
        3. A safety layer enforces hard constraints (IOB cap, emergency shutoff)
        4. The reward signal uses the Magni risk index, which penalizes hypoglycemia more than hyperglycemia

        **To get started:**
        ```bash
        # Train an agent
        python train.py --patient adult#001 --timesteps 500000

        # Then run this demo
        streamlit run demo.py
        ```
        """)


if __name__ == "__main__":
    main()
