# Deploy and roll back

## 1. Verify and publish an immutable model bundle

Push the implementation to your repository and allow `Verify application` to pass.
In GitHub Actions run **Train and release artifacts** with a new tag such as
`models-v1.0.0`. The workflow trains offline in the locked environment, tests all
twelve models and the frontend, then publishes `heat-exchanger-models.zip` and
`heat-exchanger-models.sha256` to a new release. It fails if the tag already exists.

Use the release asset URL:
`https://github.com/Athulanisoya/Heat-Exchanger-Heat-Load-Prediction/releases/download/models-v1.0.0/heat-exchanger-models.zip`

Copy the 64-character digest from the checksum file. Never point a deployment to
`latest` or replace assets of an existing release.

## 2. Render backend

Create a Render Blueprint from this repository and its `render.yaml`. Select the
free service. Supply `ARTIFACT_URL` and `ARTIFACT_SHA256` from the release. Render
generates `API_KEY`; retrieve it privately for the frontend configuration.

The Docker build downloads the pinned bundle and verifies the archive checksum,
per-file checksums, model inventory, Python minor version and dependency versions.
It never trains. Invalid configuration or missing artifacts must fail the build.
The image runs one Uvicorn worker, binds `$PORT`, and uses `/health/ready`.

Render exposes environment variables to Docker builds as build arguments; the
Dockerfile explicitly declares the two artifact arguments. `API_KEY` is runtime
only and is never copied into the image.

After deployment, confirm `/health/ready` returns 200 and the expected bundle version.
Use `/docs` with the API key to request a seed-42 sample and predict all scenarios.
Free instances can sleep; a successful deployment is not an always-on SLA.

## 3. Streamlit Community Cloud

Create an app from the same repository. Set entrypoint to `apps/streamlit/app.py`,
and Python to **3.11** in advanced settings. The adjacent `requirements.txt` is a
frontend-only export of `uv.lock`; do not point the deployment at a training script.

Set these through Community Cloud's secrets editor:

```toml
API_BASE_URL = "https://your-service.onrender.com"
API_KEY = "the-private-key-from-render"
```

Do not commit secrets or paste them into a bug report. The Streamlit server attaches
the key; it is not sent to the visitor's browser. CORS is unnecessary because the
HTTP calls are server-to-server.

Verify all four pages, scenario/model selections, random samples, and an invalid
temperature combination. Allow the backend to sleep and verify reconnect/retry.
The UI displays a backend-starting state for a bounded 90-second readiness budget.

## 4. Release operations and rollback

Record the deployed Git commit, release URL, digest, and reported bundle version.
Publish new bundles under new tags. Update both artifact environment values together
and trigger a Render rebuild; automatic deploy is disabled to avoid accidental rollout.
Keep the API contract backward-compatible within `/api/v1`.

To roll back, use Render's rollback to the previous successful image/deployment,
then restore its artifact URL and checksum for subsequent builds. If an old image
is unavailable, deploy the previous source commit with its matching lockfile and
artifact pair. Verify readiness and a seed-42 prediction, then refresh Streamlit.
For a frontend regression, redeploy the previous frontend commit with the compatible API.

Never pair an old artifact with a newer incompatible scikit-learn runtime.
Readiness and checksum verification intentionally prevent this.

## Operational checks

Logs contain request ID, route, status, latency, scenario, algorithm, and bundle
version. They omit request bodies and credentials. Investigate sustained 5xx errors,
memory pressure or warm p95 above one second before increasing worker counts.
Use `scripts/load_test.py` for the five-client, two-minute benchmark. Its local
`--pid` option measures backend RSS; hosted process memory must be read in Render.

No accounts, persistent histories, background training, or uploaded models are exposed.
An always-on paid backend or a larger instance is an operational upgrade, not a code rewrite.
