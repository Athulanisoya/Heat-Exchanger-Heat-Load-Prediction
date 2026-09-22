"""Streamlit interface for heat exchanger heat load prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml_pipeline import (
    FEATURE_LABELS,
    MODEL_BUILDERS,
    SCENARIOS,
    calculate_lmtd_from_inputs,
    clamp_value,
    get_manual_input_features,
    get_sample_row,
    get_temperature_features,
    get_ui_temperature_ranges,
    predict_heat_load,
    train_models,
)

st.set_page_config(
    page_title="Heat Exchanger ML",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 1.25rem;
        color: #ffffff;
        text-align: center;
    }
    .metric-card h2 { margin: 0; font-size: 2rem; color: #e94560; }
    .metric-card p { margin: 0.25rem 0 0; opacity: 0.85; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training models on dataset...")
def load_artifacts():
    return train_models()


def render_sidebar(artifacts) -> tuple[str, str, str]:
    st.sidebar.title("Heat Exchanger ML")
    st.sidebar.caption("Predict heat load from thermodynamic sensor data.")

    page = st.sidebar.radio(
        "Navigation",
        ["Predict", "Model Performance", "Dataset Explorer", "About"],
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.markdown("**Model Configuration**")
    scenario = st.sidebar.selectbox(
        "Scenario",
        list(SCENARIOS.keys()),
        format_func=lambda s: s,
        help=SCENARIOS["Signal Reconstruction"]["description"],
    )
    st.sidebar.caption(SCENARIOS[scenario]["description"])

    default_model = SCENARIOS[scenario]["default_model"]
    model_names = list(MODEL_BUILDERS.keys())
    model_name = st.sidebar.selectbox(
        "Algorithm",
        model_names,
        index=model_names.index(default_model),
    )

    trained = artifacts.models[(scenario, model_name)]
    st.sidebar.divider()
    st.sidebar.markdown("**Selected Model Metrics**")
    st.sidebar.metric("R² Score", f"{trained.metrics['R2']:.4f}")
    st.sidebar.metric("RMSE", f"{trained.metrics['RMSE (kW)']:.2f} kW")
    st.sidebar.metric("MAE", f"{trained.metrics['MAE (kW)']:.2f} kW")

    return page, scenario, model_name


def render_number_input(
    artifacts,
    feature: str,
    scenario: str,
    ranges: dict[str, dict[str, float]],
    columns: list,
    column_index: int,
) -> float:
    base_feature = feature.replace("_noisy", "")
    label = FEATURE_LABELS.get(base_feature, feature)
    info = ranges[feature]
    widget_key = f"input_{scenario}_{feature}"

    if widget_key not in st.session_state:
        st.session_state[widget_key] = get_sample_row(artifacts, scenario, seed=42)[
            feature
        ]

    st.session_state[widget_key] = clamp_value(
        float(st.session_state[widget_key]), info["min"], info["max"]
    )

    with columns[column_index % len(columns)]:
        return st.number_input(
            label,
            min_value=info["min"],
            max_value=info["max"],
            step=info["step"],
            format="%.4f" if info["step"] < 1 else "%.2f",
            key=widget_key,
        )


def render_predict_page(artifacts, scenario: str, model_name: str) -> None:
    st.title("Heat Load Prediction")
    st.markdown(
        "Enter sensor readings below to predict the heat load. "
        "**LMTD is calculated automatically** from the hot and cold inlet/outlet temperatures. "
        "Use **Signal Reconstruction** for real-world noisy sensors."
    )

    manual_features = get_manual_input_features(scenario)
    temperature_features = get_temperature_features(scenario)
    other_features = [
        feature for feature in manual_features if feature not in temperature_features
    ]
    ranges = artifacts.feature_ranges[scenario].copy()
    ranges.update(get_ui_temperature_ranges(scenario))

    col_form, col_result = st.columns([1.2, 0.8], gap="large")

    with col_form:
        if st.button("Load random sample from dataset", use_container_width=True):
            sample = get_sample_row(artifacts, scenario)
            for feature, value in sample.items():
                st.session_state[f"input_{scenario}_{feature}"] = value
            st.rerun()

        st.subheader("Temperatures")
        st.caption(
            "Counter-current LMTD: "
            "ΔT₁ = T_h,in − T_c,out,  ΔT₂ = T_h,out − T_c,in,  "
            "LMTD = (ΔT₁ − ΔT₂) / ln(ΔT₁ / ΔT₂)"
        )
        temp_cols = st.columns(2)
        updated_inputs: dict[str, float] = {}
        for idx, feature in enumerate(temperature_features):
            updated_inputs[feature] = render_number_input(
                artifacts, feature, scenario, ranges, temp_cols, idx
            )

        st.subheader("Other Sensor Inputs")
        other_cols = st.columns(2)
        for idx, feature in enumerate(other_features):
            updated_inputs[feature] = render_number_input(
                artifacts, feature, scenario, ranges, other_cols, idx
            )

    with col_result:
        st.subheader("Calculated LMTD")
        try:
            lmtd_details = calculate_lmtd_from_inputs(updated_inputs, scenario)
            st.metric("LMTD", f"{lmtd_details['lmtd']:.4f} K")
            st.caption(
                f"ΔT₁ = {lmtd_details['delta_t1']:.4f} K · "
                f"ΔT₂ = {lmtd_details['delta_t2']:.4f} K"
            )
            lmtd_valid = True
        except ValueError as exc:
            st.error(str(exc))
            lmtd_valid = False

        st.subheader("Prediction Result")
        if lmtd_valid:
            prediction = predict_heat_load(
                artifacts, scenario, model_name, updated_inputs
            )
            st.markdown(
                f"""
                <div class="metric-card">
                    <p>Predicted Heat Load</p>
                    <h2>{prediction:.2f} kW</h2>
                    <p>{scenario} · {model_name}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning("Fix the temperature inputs to compute LMTD and predict heat load.")

        st.markdown("---")
        st.markdown("**Target**")
        target_label = (
            "True (clean) heat load"
            if SCENARIOS[scenario]["target"] == "hx_1_heat_load_kw"
            else "Noisy sensor heat load"
        )
        st.info(target_label)

        if scenario == "Signal Reconstruction":
            st.success(
                "This scenario filters sensor noise to estimate the true physical heat load."
            )


def render_performance_page(artifacts, scenario: str, model_name: str) -> None:
    st.title("Model Performance")
    st.markdown("Benchmark results across all scenarios and algorithms.")

    results = artifacts.results_df.copy()
    st.dataframe(
        results.style.format(
            {"R2": "{:.4f}", "RMSE (kW)": "{:.4f}", "MAE (kW)": "{:.4f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        fig = px.bar(
            results,
            x="Model",
            y="R2",
            color="Scenario",
            barmode="group",
            title="R² Score by Scenario",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(yaxis_range=[0, 1.05], legend_title_text="Scenario")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        scenario_results = results[results["Scenario"] == scenario]
        fig = px.bar(
            scenario_results,
            x="Model",
            y="RMSE (kW)",
            color="Model",
            title=f"RMSE — {scenario}",
            color_discrete_sequence=px.colors.sequential.Oranges_r,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Actual vs Predicted (Test Set)")
    trained = artifacts.models[(scenario, model_name)]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trained.y_test,
            y=trained.y_pred,
            mode="markers",
            marker=dict(color="#e94560", opacity=0.5, size=6),
            name="Predictions",
        )
    )
    min_val = min(trained.y_test.min(), trained.y_pred.min())
    max_val = max(trained.y_test.max(), trained.y_pred.max())
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            line=dict(color="#0f3460", dash="dash"),
            name="Perfect prediction",
        )
    )
    fig.update_layout(
        title=f"{scenario} — {model_name}",
        xaxis_title="Actual Heat Load (kW)",
        yaxis_title="Predicted Heat Load (kW)",
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_explorer_page(artifacts) -> None:
    st.title("Dataset Explorer")
    st.markdown("Explore the preprocessed heat exchanger dataset.")

    data = artifacts.processed_data
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(data):,}")
    c2.metric("Columns", len(data.columns))
    c3.metric("Clean Heat Load Range", f"{data['hx_1_heat_load_kw'].min():.1f}–{data['hx_1_heat_load_kw'].max():.1f} kW")
    c4.metric("Missing Values", int(data.isnull().sum().sum()))

    st.subheader("Sample Data")
    st.dataframe(data.head(20), use_container_width=True, hide_index=True)

    st.subheader("Distributions")
    target_choice = st.selectbox(
        "Target variable",
        ["hx_1_heat_load_kw", "hx_1_heat_load_kw_noisy"],
        format_func=lambda x: "Clean Heat Load" if "noisy" not in x else "Noisy Heat Load",
    )
    fig = px.histogram(
        data,
        x=target_choice,
        nbins=50,
        marginal="box",
        title="Heat Load Distribution",
        color_discrete_sequence=["#e94560"],
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Clean vs Noisy Heat Load")
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(x=data["hx_1_heat_load_kw"], name="Clean", opacity=0.6, marker_color="#0f3460")
    )
    fig.add_trace(
        go.Histogram(x=data["hx_1_heat_load_kw_noisy"], name="Noisy", opacity=0.6, marker_color="#e94560")
    )
    fig.update_layout(barmode="overlay", xaxis_title="Heat Load (kW)", yaxis_title="Count")
    st.plotly_chart(fig, use_container_width=True)


def render_about_page() -> None:
    st.title("About This Project")
    st.markdown(
        """
        ### Problem

        Heat exchangers transfer thermal energy between fluid streams. The heat load
        (**Q**, in kW) follows:

        ```
        Q = U · A · LMTD
        ```

        where **LMTD** is the Logarithmic Mean Temperature Difference:

        ```
        ΔT₁ = T_h,in − T_c,out
        ΔT₂ = T_h,out − T_c,in
        LMTD = (ΔT₁ − ΔT₂) / ln(ΔT₁ / ΔT₂)
        ```

        In the app, LMTD is computed automatically from the four temperature inputs.

        ### Three Modeling Scenarios

        | Scenario | Inputs | Target | Use Case |
        |---|---|---|---|
        | **Clean Data** | Clean sensors | True heat load | Ideal lab conditions |
        | **Noisy Data** | Noisy sensors | Noisy heat load | Raw telemetry |
        | **Signal Reconstruction** | Noisy sensors | True heat load | Industrial deployment |

        ### Key Finding

        Gradient Boosting achieves **R² = 0.91** in the Signal Reconstruction scenario,
        demonstrating that ensemble models can filter sensor noise and recover the
        underlying thermodynamics.

        ### How to Run

        ```bash
        pip install -r requirements.txt
        streamlit run app.py
        ```
        """
    )


def main() -> None:
    artifacts = load_artifacts()
    page, scenario, model_name = render_sidebar(artifacts)

    if page == "Predict":
        render_predict_page(artifacts, scenario, model_name)
    elif page == "Model Performance":
        render_performance_page(artifacts, scenario, model_name)
    elif page == "Dataset Explorer":
        render_explorer_page(artifacts)
    else:
        render_about_page()


if __name__ == "__main__":
    main()