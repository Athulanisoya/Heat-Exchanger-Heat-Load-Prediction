# Verification record

This document records completed checks only. Hosted checks require access to the
Render and Streamlit deployments and must not be inferred from local test results.

## Source preservation

The original CSV, notebook, `ml_pipeline.py` and `app.py` were copied from Git commit
`76dec22326e815f5d8a77d437f1aca551e512af7`. Their preserved copies match the original
Git bytes. The notebook remains an archive; its original relative CSV path assumes
the CSV is in the execution working directory. It is not a runtime application dependency.

## Completed locally — 22 September 2026

- Python 3.11.9 on Windows, scikit-learn 1.5.2, NumPy 1.26.4, SciPy 1.17.1.
- Independent original baseline: all 12 models, 10,000 processed rows captured.
- Refactored offline training: all 12 model/scaler pairs exported successfully.
- Ruff: passed. Automated tests: **67 passed**, with one upstream AnyIO/Starlette
  deprecation warning in the test client.
- Compatibility: held-out arrays, metrics, deterministic samples, manual predictions,
  feature order and split membership matched the reference within the required tolerances.
- Live browser: prediction and performance pages rendered against the actual HTTP API;
  Dataset Explorer showed the processed rows and summary; all four page flows also
  passed Streamlit AppTest integration checks against FastAPI.
- Release archive: produced locally; archive round-trip, checksums, path validation,
  dependency validation and frontend-only requirements export verified.
- Final five-client / 120-second load test: **35,893 successful requests, 0 failures,
  22.02 ms client-observed warm p95, 405.06 MiB peak backend RSS**. All three Random
  Forests were preloaded, followed by the reconstruction Gradient Boosting model.
  The measured request mix was reconstruction/Gradient Boosting. Cold starts excluded.
- Clean/Linear seed-42 interactive prediction reproduced the original approximately
  1.398-billion-kW extrapolation. It is preserved and now explicitly warned about.

The Docker engine was unavailable during verification. No successful container build,
hosted deployment, hosted cold-start check, or hosted rollback is claimed. Local latency
and memory are not guarantees for Render's hardware. CI is configured for Linux;
its result must be checked when the branch is pushed.

## Reproduction commands

- `uv run ruff check .`
- `uv run python scripts/capture_baseline.py` (deliberate reference capture only)
- `uv run python -m heat_exchanger.training`
- `uv run pytest -q`
- `uv run python scripts/package_bundle.py artifacts/legacy-v1 artifacts/heat-exchanger-models.zip`
- `uv run python scripts/load_test.py --seconds 120 --pid <backend-pid>`

The independent baseline uses the untouched legacy module, not the refactored
trainer. The test suite checks numeric parity at `rtol=1e-8`, `atol=1e-6`, including
all held-out predictions, metrics, sample inputs, manual predictions and split indices.

## Hosting acceptance

After publishing a verified release, check the expected bundle version at Render's
readiness URL, test the hosted frontend's four pages, exercise a cold-start retry,
and roll back to the previous image/bundle pair. Record those separately from local
verification. A Dockerfile and hosting configuration alone do not prove deployment.
