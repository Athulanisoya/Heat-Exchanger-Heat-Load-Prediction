import numpy as np
from heat_exchanger.domain.catalog import CLEAN_TARGET, NOISY_TARGET


def summary(service):
    data = service.data
    return {
        "rows": len(data),
        "columns": len(data.columns),
        "missing_values": int(data.isna().sum().sum()),
        "target_ranges": {
            t: {"min": float(data[t].min()), "max": float(data[t].max())}
            for t in [CLEAN_TARGET, NOISY_TARGET]
        },
        "dataset_sha256": service.manifest["dataset_sha256"],
        "bundle_version": service.version,
        "description": "Preprocessed, unfiltered dataset; legacy full-dataset imputation",
    }


def distributions(service):
    data = service.data
    targets = [CLEAN_TARGET, NOISY_TARGET]
    edges = np.linspace(
        min(data[t].min() for t in targets), max(data[t].max() for t in targets), 51
    )
    series = {}
    for target in targets:
        values = data[target].to_numpy()
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        iqr = q3 - q1
        lower = float(values[values >= q1 - 1.5 * iqr].min())
        upper = float(values[values <= q3 + 1.5 * iqr].max())
        series[target] = {
            "counts": np.histogram(values, bins=edges)[0].tolist(),
            "box": {
                "q1": float(q1),
                "median": float(median),
                "q3": float(q3),
                "lowerfence": lower,
                "upperfence": upper,
            },
            "outliers": values[(values < lower) | (values > upper)].tolist(),
        }
    return {"edges": edges.tolist(), "series": series, "bundle_version": service.version}
