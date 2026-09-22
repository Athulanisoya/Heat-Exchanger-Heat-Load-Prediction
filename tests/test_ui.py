from pathlib import Path
import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from apps.streamlit import client as client_module

ENTRYPOINT = Path(__file__).resolve().parents[1] / "apps/streamlit/app.py"


@pytest.fixture
def ui(api, monkeypatch):
    original = client_module.APIClient
    state = {"fail_prediction": False}

    def handler(request):
        if state["fail_prediction"] and request.url.path.endswith("predictions"):
            return httpx.Response(503)
        response = api.request(
            request.method, str(request.url), content=request.content, headers=dict(request.headers)
        )
        return httpx.Response(
            response.status_code, content=response.content, headers=dict(response.headers)
        )

    def factory(base_url, api_key):
        return original(base_url, api_key, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(client_module, "APIClient", factory)
    monkeypatch.setenv("API_BASE_URL", "http://testserver")
    monkeypatch.setenv("API_KEY", "test-only-key")
    st.cache_resource.clear()
    st.cache_data.clear()
    app = AppTest.from_file(str(ENTRYPOINT), default_timeout=30).run()
    assert not app.exception
    yield app, state
    st.cache_resource.clear()
    st.cache_data.clear()


def test_all_scenarios_and_algorithms(ui):
    app, _ = ui
    for sid in ["clean", "noisy", "reconstruction"]:
        app.sidebar.selectbox[0].set_value(sid).run()
        assert not app.exception
        for aid in ["linear_regression", "ridge", "random_forest", "gradient_boosting"]:
            app.sidebar.selectbox[1].set_value(aid).run()
            assert not app.exception
            assert not app.error
            assert any(metric.label == "Predicted Heat Load" for metric in app.metric)


def test_four_pages_and_samples(ui):
    app, _ = ui
    fixed = [widget for widget in app.number_input if widget.disabled]
    assert len(fixed) >= 2
    app.button[0].click().run()
    assert not app.exception
    for page in ["Model Performance", "Dataset Explorer", "About", "Predict"]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception
        assert not app.error
    assert any("inferred" in caption.value for caption in app.caption)


def test_stale_result_and_recovery(ui):
    app, state = ui
    before = app.number_input[0].value
    state["fail_prediction"] = True
    app.number_input[0].set_value(before + 0.1).run()
    assert app.error
    assert any("Stale result" in warning.value for warning in app.warning)
    assert app.number_input[0].value == before + 0.1
    state["fail_prediction"] = False
    next(button for button in app.button if button.label == "Retry prediction").click().run()
    assert not app.error
    assert not app.exception


def test_invalid_lmtd_in_ui(ui):
    app, _ = ui
    next(
        widget for widget in app.number_input if widget.label == "Cold Inlet Temperature (K)"
    ).set_value(400.0).run()
    assert app.error
    assert any("positive" in error.value for error in app.error)
