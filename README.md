# Heat Exchanger Heat Load Prediction

FastAPI + Streamlit, with **three scenarios, four algorithms, twelve saved models**.
Training runs offline; the frontend calls HTTP APIs and never trains or loads models.

This release preserves the original ML behavior, including evaluation leakage and
temperature-data inconsistencies. Read [the compatibility contract](docs/architecture.md)
before interpreting predictions. It is a portfolio application, not industrial validation.

## Run locally (Python 3.11)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the repository root:

```powershell
uv sync --frozen --all-extras
uv run python -m heat_exchanger.training --config configs/training.yaml
$env:API_KEY = 'choose-a-private-local-key'
uv run uvicorn apps.api.main:app --host 127.0.0.1 --port 8000 --log-config apps/api/logging.json
```

In a second PowerShell terminal use the same key:

```powershell
$env:API_KEY = 'choose-a-private-local-key'
$env:API_BASE_URL = 'http://127.0.0.1:8000'
uv run streamlit run apps/streamlit/app.py
```

Open Streamlit's printed address. API docs: <http://127.0.0.1:8000/docs>.
Health endpoints are public; `/api/v1` endpoints require `X-API-Key`.
Set environment variables explicitly; `.env.example` is not loaded automatically.

Training refuses to overwrite `artifacts/legacy-v1`. To produce another bundle,
pass `--output artifacts/legacy-v2 --version legacy-v2` and set `ARTIFACT_DIR` to it.

## Four familiar pages

- **Predict:** model/scenario selection, nine inputs, automatic LMTD, samples, heat load.
- **Model Performance:** twelve benchmark records and actual/predicted charts.
- **Dataset Explorer:** processed rows, summary, distributions and box plots.
- **About:** physics, scenarios, deployed metrics and methodological limitations.

## API example

```python
import httpx
import os

with httpx.Client(base_url="http://127.0.0.1:8000",
                  headers={"X-API-Key": os.environ["API_KEY"]}) as client:
    sample = client.get("/api/v1/samples", params={"scenario": "reconstruction", "seed": 42})
    sample.raise_for_status()
    response = client.post("/api/v1/predictions", json={
        "scenario": "reconstruction", "algorithm": "gradient_boosting",
        "inputs": sample.json()["inputs"],
    })
    response.raise_for_status()
    print(response.json())
```

Responses include heat load, LMTD, both temperature differences, target identity,
bundle version, request ID and warnings. Missing artifacts fail readiness.

## Verify

Train the default bundle first, then:

```powershell
uv run ruff check .
uv run pytest -q
uv run python scripts/load_test.py --seconds 120
```

The load test requires a running API and `API_KEY`; add `--pid <backend-process-id>`
to measure local backend RSS. It uses five concurrent clients for two minutes.

Committed fixtures are produced by the untouched code in `tests/reference` using
`scripts/capture_baseline.py`. They record exact dependencies, dataset hash, splits,
metrics, deterministic samples and held-out predictions. Do not regenerate fixtures
just to make a failing test pass. Notebook results are historical reference values.
To deliberately reproduce the reference: `uv run python scripts/capture_baseline.py`.

## Deploy

Use **Streamlit Community Cloud + Render free tier**. Follow the
[deployment and rollback guide](docs/deployment.md). The manual GitHub release workflow
trains, verifies and publishes an immutable artifact archive. Render downloads it
during the image build using a pinned checksum. Streamlit receives the API URL and
server-side key through its secrets editor.

Export frontend-only dependencies after changing the lock:

```powershell
uv export --frozen --extra frontend --no-dev --no-emit-project --no-hashes --no-header --output-file apps/streamlit/requirements.txt
```

Render free instances can sleep. The UI waits up to 90 seconds for readiness,
preserves inputs on failure and labels previous predictions stale. Actual hosted
availability and rollback must be checked in the connected hosting accounts.

## Layout

```text
apps/api/                 API transport, settings, logging
apps/streamlit/           Four-page UI and HTTP client
src/heat_exchanger/       Domain, training, inference, contracts, reporting
configs/                 Offline training configuration
data/raw/                Original CSV, unchanged
notebooks/               Original research notebook
tests/                   Compatibility, API, artifacts, HTTP client and UI
scripts/                 Baseline, packaging, downloading, load testing
docs/                    Architecture, limitations, deployment
.github/workflows/       Verification and explicit artifact release
```

No database, accounts, batch upload, sensor ingestion, or online training is included.
