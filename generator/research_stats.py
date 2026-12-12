"""Paired uncertainty estimates; the sampling unit is a template, not an image."""
import numpy as np


def mean_ci(values, seed=42, samples=10000, scale=1.0):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("A finite nonempty vector is required")
    rng = np.random.default_rng(seed)
    # Bounded batches avoid allocating samples x dataset_size for large inputs.
    means = []
    for offset in range(0, samples, 500):
        indexes = rng.integers(0, len(values), size=(min(500, samples - offset), len(values)))
        means.extend(values[indexes].mean(axis=1).tolist())
    low, high = np.quantile(means, [0.025, 0.975])
    return {"mean": float(values.mean() * scale), "ci95": [float(low * scale), float(high * scale)],
            "units": len(values), "bootstrap_samples": samples, "seed": seed}


def clustered_delta(rows, seed=42):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["template_id"], []).append(float(row["D"]) - float(row["C"]))
    result = mean_ci([sum(values) / len(values) for values in grouped.values()], seed=seed, scale=100)
    result["sampling_unit"] = "template_id; all seed repeats kept in the same cluster"
    return result
