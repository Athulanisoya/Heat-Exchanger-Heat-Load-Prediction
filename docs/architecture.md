# Architecture and compatibility contract

The public UI is Streamlit on Community Cloud. All application data comes from the
FastAPI service on Render via server-side HTTPS requests. The shared package has
no web-framework dependencies in its domain or inference layers.

## Boundaries

- `domain`: original constants, LMTD math, temperature inference and sample handling.
- `training`: original full-dataset preprocessing and all twelve model fits. Invoked only by CLI.
- `inference`: verified artifact reads, a locked four-entry LRU, serialized prediction work.
- `reporting`: metadata, checksums and lightweight dataset summaries.
- `contracts`: typed requests, finite strict numeric inputs, stable identifiers.
- API: authentication, validation, request IDs, transport and sanitized failures.
- Streamlit: page rendering, session inputs, HTTP transport and version-scoped caches.

One worker initially avoids multiplying model memory on a small host. The bounded
cache evicts before adding a fifth model; a load can transiently allocate an extra
model, which is why load-test memory is measured rather than assumed. Random Forest
inference uses one thread; training retains the original `n_jobs=-1` setting.
All replicas must use the same immutable bundle. No mutable database is needed.

## Stable API

All `/api/v1` routes require `X-API-Key`. `/health/live` and `/health/ready` are public.
Interactive docs are at `/docs`, with the OpenAPI document at `/openapi.json`.
Scenario IDs: `clean`, `noisy`, `reconstruction`. Algorithm IDs:
`linear_regression`, `ridge`, `random_forest`, `gradient_boosting`.

The prediction body is `{scenario, algorithm, inputs}`. Inputs are the nine fields
listed by the catalog, always without `_noisy` suffixes, in K, Pa and kg/s. The server
maps names to the scenario's original feature order and computes LMTD. There is no
target input and no client-supplied LMTD. Invalid or non-finite numbers, extra fields,
out-of-range inputs, and nonpositive temperature differences return 422.

Dataset rows are paginated (20 by default, at most 100). Histogram bins and box
statistics are computed from the full processed dataset and returned as summaries.
The frontend version-checks every cached payload against the catalog. A model
rollout cannot silently combine new predictions with old benchmark metrics.

## Preserved limitations

This is a software-architecture remake, not a new scientific validation:

1. Imputation is fitted to the whole dataset including targets before splitting.
2. Target-based IQR filtering also precedes splitting. Reconstruction filters on the noisy target.
3. Missing targets are imputed. The test set is not an untouched real-world sample.
4. Cold inlet temperature is absent. Samples infer it with the original 4000-point search.
5. Clean cold outlet is 2011.51 K. The UI substitutes 303.29 K for out-of-range sample values.
6. Temperature clamping happens after inference, as in the original application.
7. Training uses stored LMTD; the UI/API derives LMTD from manual temperatures.
8. Clean LMTD and heat-load columns share values; perfect clean scores are not evidence
   of broad industrial generalization. R² is not classification accuracy.
9. The captured legacy Clean Data / Linear Regression seed-42 UI sample produces
   approximately 1.398 billion kW in the locked environment, despite dataset targets
   around 61–141 kW. This behavior is preserved, not corrected. Predictions outside
   the observed target range now carry an explicit extrapolation warning.

Changing any of these requires a new methodology version and new baseline; do not
silently 'fix' them in this compatibility release.

## Provenance

Reference source: commit `76dec22326e815f5d8a77d437f1aca551e512af7`.
The original notebook and CSV are preserved unchanged. Reference Python copies are
test-only. The new baseline records exact dependencies, dataset checksum, split
indices, all model metrics, deterministic samples, and held-out prediction arrays.
Model bundles record source commit and whether the checkout was dirty. Only release
CI from a clean commit should produce published bundles.

The frozen fixtures were captured on Windows. Linux BLAS/compiler differences can
change imputation rounding and tied tree splits even with identical package versions.
The suite therefore independently trains the hash-verified original in a temporary
directory on every runner and compares the refactor with that same-platform reference
at the unchanged strict tolerances. Windows additionally checks its frozen snapshot.
No frozen outputs are overwritten by tests, and no cross-platform bitwise claim is made.
