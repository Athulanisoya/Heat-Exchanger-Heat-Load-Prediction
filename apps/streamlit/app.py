"""Streamlit Community Cloud entrypoint; no local model or training dependency."""

from pathlib import Path
import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from apps.streamlit.client import APIClient, BackendError


def setting(name, default=""):
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except FileNotFoundError:
        return os.getenv(name, default)


@st.cache_resource
def get_client(base_url, api_key):
    return APIClient(base_url, api_key)


@st.cache_data(ttl=30, show_spinner=False)
def get_catalog(identity, _client):
    return _client.request("GET", "/api/v1/catalog")


@st.cache_data(ttl=3600, show_spinner=False)
def cached_get(identity, version, path, params=(), _client=None):
    result = _client.request("GET", path, params=dict(params))
    if result["bundle_version"] != version:
        get_catalog.clear()
        raise BackendError("The backend model version changed. Retry to refresh the page.")
    return result


def fetch(client, version, path, **params):
    return cached_get(client.identity, version, path, tuple(sorted(params.items())), _client=client)


def predict_page(client, version, scenario, algorithm):
    sid = scenario["id"]
    st.title("Heat Load Prediction")
    st.write(
        "Enter sensor readings to predict heat load. LMTD is calculated automatically from the four temperatures."
    )
    form, output = st.columns([1.2, 0.8], gap="large")
    with form:
        random_sample = st.button("Load random sample from dataset", use_container_width=True)
        keys = {field["name"]: f"input_{sid}_{field['name']}" for field in scenario["fields"]}
        if random_sample or any(key not in st.session_state for key in keys.values()):
            params = {"scenario": sid}
            if not random_sample:
                params["seed"] = 42
            sample = client.request("GET", "/api/v1/samples", params=params)
            if sample["bundle_version"] != version:
                get_catalog.clear()
                raise BackendError("Model version changed. Retry to refresh.")
            for name, value in sample["inputs"].items():
                st.session_state[keys[name]] = value
            st.session_state[f"sample_warnings_{sid}"] = sample["warnings"]
        values = {}
        for title, fields in [
            ("Temperatures", scenario["fields"][:4]),
            ("Other Sensor Inputs", scenario["fields"][4:]),
        ]:
            st.subheader(title)
            columns = st.columns(2)
            for index, field in enumerate(fields):
                name = field["name"]
                key = keys[name]
                st.session_state[key] = max(
                    field["min"], min(field["max"], float(st.session_state[key]))
                )
                with columns[index % 2]:
                    fixed = field["min"] == field["max"]
                    options = (
                        {} if fixed else {"min_value": field["min"], "max_value": field["max"]}
                    )
                    values[name] = st.number_input(
                        field["label"],
                        key=key,
                        step=field["step"],
                        disabled=fixed,
                        format="%.4f",
                        **options,
                    )
        for warning in st.session_state.get(f"sample_warnings_{sid}", []):
            st.caption(warning)
    with output:
        st.subheader("Calculated LMTD")
        try:
            result = client.request(
                "POST",
                "/api/v1/predictions",
                json={"scenario": sid, "algorithm": algorithm, "inputs": values},
            )
            if result["bundle_version"] != version:
                get_catalog.clear()
                raise BackendError(
                    "Model version changed. Retry to refresh metrics and predictions together."
                )
            st.session_state["last_prediction"] = result
            st.metric("LMTD", f"{result['lmtd_k']:.4f} K")
            st.caption(f"ΔT₁ = {result['delta_t1_k']:.4f} K · ΔT₂ = {result['delta_t2_k']:.4f} K")
            st.subheader("Prediction Result")
            heat_load = result["heat_load_kw"]
            shown = f"{heat_load:.4e}" if abs(heat_load) >= 1_000_000 else f"{heat_load:.2f}"
            st.metric("Predicted Heat Load", f"{shown} kW")
            if abs(heat_load) >= 1_000_000:
                st.caption(f"Full prediction: {heat_load:,.2f} kW")
            for warning in result["warnings"][1:]:
                st.warning(warning)
            st.info("True (clean) heat load" if sid != "noisy" else "Noisy sensor heat load")
            st.caption(f"Request {result['request_id']} · Bundle {version}")
        except BackendError as exc:
            st.error(str(exc))
            previous = st.session_state.get("last_prediction")
            if previous:
                st.warning(
                    f"Stale result — {previous['heat_load_kw']:.2f} kW ({previous['scenario']} / {previous['algorithm']}). This does not describe the current inputs."
                )
            if st.button("Retry prediction"):
                st.rerun()


def performance_page(client, version, scenario, algorithm, metrics):
    st.title("Model Performance")
    st.caption(f"Bundle {version} · Preserved legacy evaluation methodology")
    data = pd.DataFrame(metrics)
    display = data.rename(
        columns={
            "scenario_label": "Scenario",
            "algorithm_label": "Model",
            "r2": "R2",
            "rmse_kw": "RMSE (kW)",
            "mae_kw": "MAE (kW)",
        }
    )
    st.dataframe(
        display[["Scenario", "Model", "R2", "RMSE (kW)", "MAE (kW)"]],
        hide_index=True,
        use_container_width=True,
    )
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.bar(
                display,
                x="Model",
                y="R2",
                color="Scenario",
                barmode="group",
                title="R² Score by Scenario",
            ),
            use_container_width=True,
        )
    with right:
        selected = display[display.scenario == scenario["id"]]
        st.plotly_chart(
            px.bar(
                selected,
                x="Model",
                y="RMSE (kW)",
                color="Model",
                title=f"RMSE — {scenario['label']}",
            ),
            use_container_width=True,
        )
    evaluation = fetch(
        client, version, "/api/v1/models/evaluation", scenario=scenario["id"], algorithm=algorithm
    )
    fig = go.Figure(
        go.Scatter(
            x=evaluation["actual"],
            y=evaluation["predicted"],
            mode="markers",
            marker={"opacity": 0.5, "color": "#e94560"},
            name="Predictions",
        )
    )
    limits = [
        min(evaluation["actual"] + evaluation["predicted"]),
        max(evaluation["actual"] + evaluation["predicted"]),
    ]
    fig.add_trace(go.Scatter(x=limits, y=limits, mode="lines", name="Perfect prediction"))
    fig.update_layout(
        title="Actual vs Predicted (Test Set)",
        xaxis_title="Actual Heat Load (kW)",
        yaxis_title="Predicted Heat Load (kW)",
    )
    st.plotly_chart(fig, use_container_width=True)


def explorer_page(client, version):
    st.title("Dataset Explorer")
    info = fetch(client, version, "/api/v1/dataset/summary")
    st.caption(info["description"])
    columns = st.columns([1, 1, 2, 1])
    columns[0].metric("Rows", f"{info['rows']:,}")
    columns[1].metric("Columns", info["columns"])
    bounds = info["target_ranges"]["hx_1_heat_load_kw"]
    columns[2].metric("Clean Heat Load Range", f"{bounds['min']:.1f}–{bounds['max']:.1f} kW")
    columns[3].metric("Missing Values", info["missing_values"])
    st.subheader("Sample Data")
    st.dataframe(
        pd.DataFrame(fetch(client, version, "/api/v1/dataset/rows")["rows"]),
        hide_index=True,
        use_container_width=True,
    )
    distributions = fetch(client, version, "/api/v1/dataset/distributions")
    st.subheader("Distributions")
    target = st.selectbox(
        "Target variable",
        list(distributions["series"]),
        format_func=lambda t: "Noisy Heat Load" if t.endswith("noisy") else "Clean Heat Load",
    )
    edges = distributions["edges"]
    centers = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
    widths = [b - a for a, b in zip(edges, edges[1:])]
    series = distributions["series"][target]
    fig = go.Figure(go.Bar(x=centers, y=series["counts"], width=widths, marker_color="#e94560"))
    fig.update_layout(
        title="Heat Load Distribution", xaxis_title="Heat Load (kW)", yaxis_title="Count"
    )
    st.plotly_chart(fig, use_container_width=True)
    box = {key: [value] for key, value in series["box"].items()}
    st.plotly_chart(
        go.Figure(go.Box(**box, orientation="h", name="Heat load")), use_container_width=True
    )
    st.subheader("Clean vs Noisy Heat Load")
    overlay = go.Figure()
    for name, item in distributions["series"].items():
        overlay.add_bar(
            x=centers,
            y=item["counts"],
            width=widths,
            opacity=0.6,
            name="Noisy" if name.endswith("noisy") else "Clean",
        )
    overlay.update_layout(barmode="overlay", xaxis_title="Heat Load (kW)", yaxis_title="Count")
    st.plotly_chart(overlay, use_container_width=True)


def about_page(version, metrics):
    st.title("About This Project")
    st.markdown("""Heat exchangers transfer thermal energy between hot and cold streams.

`Q = U · A · LMTD`

For counter-current flow: `ΔT₁ = Th,in − Tc,out`, `ΔT₂ = Th,out − Tc,in`,
and `LMTD = (ΔT₁ − ΔT₂) / ln(ΔT₁ / ΔT₂)`.

| Scenario | Inputs | Target |
|---|---|---|
| Clean Data | Clean sensors | True heat load |
| Noisy Data | Noisy sensors | Noisy heat load |
| Signal Reconstruction | Noisy sensors | True heat load |

### Architecture
Streamlit → HTTPS → FastAPI → versioned scaler/model artifacts.
Training runs offline; neither application trains models at startup.

### Compatibility limitations
This release preserves the original methodology. Imputation uses the whole dataset,
including targets, before splitting, and IQR filtering happens before splitting.
Consequently the benchmark is not a leakage-free estimate of generalization.

The dataset has no cold inlet temperature. Its clean cold outlet is 2011.51 K;
sample loading substitutes a UI-range value and infers a cold inlet temperature.
Training uses the stored LMTD, whereas interactive prediction derives LMTD.
Benchmark scores do not validate these modified interactive inputs or industrial use.
""")
    record = next(
        m
        for m in metrics
        if m["scenario"] == "reconstruction" and m["algorithm"] == "gradient_boosting"
    )
    st.metric("Signal Reconstruction · Gradient Boosting R²", f"{record['r2']:.4f}")
    st.caption(f"Metrics from deployed bundle {version}. R² is not percentage accuracy.")
    st.code(
        "uv sync --all-extras --frozen\nuv run python -m heat_exchanger.training --config configs/training.yaml",
        language="bash",
    )


def main():
    st.set_page_config(page_title="Heat Exchanger ML", page_icon="🔥", layout="wide")
    st.markdown(
        "<style>.block-container {padding-top:4rem} [data-testid='stMetricValue'] {color:#e94560}</style>",
        unsafe_allow_html=True,
    )
    url, key = setting("API_BASE_URL", "http://127.0.0.1:8000"), setting("API_KEY")
    if not key:
        st.error("Set API_KEY and API_BASE_URL in Streamlit secrets or environment variables.")
        st.stop()
    client = get_client(url, key)
    try:
        if st.session_state.get("backend_identity") != client.identity:
            with st.spinner("Backend is starting — this may take up to 90 seconds..."):
                client.wait_until_ready()
            st.session_state["backend_identity"] = client.identity
        catalog = get_catalog(client.identity, client)
        version = catalog["bundle_version"]
        metrics = fetch(client, version, "/api/v1/models/metrics")["records"]
        st.sidebar.title("Heat Exchanger ML")
        page = st.sidebar.radio(
            "Navigation", ["Predict", "Model Performance", "Dataset Explorer", "About"]
        )
        st.sidebar.divider()
        st.sidebar.markdown("**Model Configuration**")
        scenarios = {item["id"]: item for item in catalog["scenarios"]}
        sid = st.sidebar.selectbox(
            "Scenario", list(scenarios), format_func=lambda s: scenarios[s]["label"]
        )
        scenario = scenarios[sid]
        st.sidebar.caption(scenario["description"])
        algorithms = {a["id"]: a["label"] for a in catalog["algorithms"]}
        algorithm = st.sidebar.selectbox(
            "Algorithm",
            list(algorithms),
            index=list(algorithms).index(scenario["default_algorithm"]),
            format_func=algorithms.get,
            key=f"algorithm_{sid}",
        )
        selected = next(m for m in metrics if m["scenario"] == sid and m["algorithm"] == algorithm)
        st.sidebar.metric("R² Score", f"{selected['r2']:.4f}")
        st.sidebar.metric("RMSE", f"{selected['rmse_kw']:.2f} kW")
        st.sidebar.metric("MAE", f"{selected['mae_kw']:.2f} kW")
        st.sidebar.caption(f"Bundle {version}")
        st.caption(catalog["warning"])
        if page == "Predict":
            predict_page(client, version, scenario, algorithm)
        elif page == "Model Performance":
            performance_page(client, version, scenario, algorithm, metrics)
        elif page == "Dataset Explorer":
            explorer_page(client, version)
        else:
            about_page(version, metrics)
    except BackendError as exc:
        st.error(str(exc))
        if "last_prediction" in st.session_state:
            st.warning("Your previous prediction is stale. Reconnect before using a result.")
        if st.button("Retry connection"):
            st.session_state.pop("backend_identity", None)
            get_catalog.clear()
            st.rerun()


if __name__ == "__main__":
    main()
