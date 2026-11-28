# Metoda odniesienia służąca wyłącznie do porównania wyników z siecią; nie jest wejściem do sieci.
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=256)
def _reference_basis(freq, n_samples, sampling_rate, harmonics):
    t = np.arange(n_samples) / sampling_rate
    columns = []
    for harmonic in range(1, harmonics + 1):
        columns.extend(
            (
                np.sin(2 * np.pi * harmonic * freq * t),
                np.cos(2 * np.pi * harmonic * freq * t),
            )
        )
    reference = np.column_stack(columns)
    reference -= reference.mean(axis=0, keepdims=True)
    return np.linalg.qr(reference, mode="reduced")[0]


def _frequency_values(freqs):
    if hasattr(freqs, "values"):
        return [freqs[key] for key in sorted(freqs)]
    return list(freqs)


def cca_scores(signals, freqs, fs, n_harmonics=3):
    """Return the largest canonical correlation per trial and target."""
    frequencies = _frequency_values(freqs)
    transposed = np.asarray(signals).transpose(0, 2, 1)
    transposed = transposed - transposed.mean(axis=1, keepdims=True)
    signal_basis = np.linalg.qr(transposed, mode="reduced")[0]
    scores = np.empty((np.asarray(signals).shape[0], len(frequencies)), dtype=float)

    for target, freq in enumerate(frequencies):
        reference_basis = _reference_basis(
            float(freq), np.asarray(signals).shape[-1], float(fs), int(n_harmonics)
        )
        cross_basis = np.einsum(
            "ntc,tk->nck", signal_basis, reference_basis, optimize=True
        )
        scores[:, target] = np.linalg.svd(
            cross_basis, compute_uv=False
        )[:, 0]
    return np.clip(scores, 0.0, 1.0)


def cca_predict(signals, freqs, fs, n_harmonics=3):
    """Return the highest-scoring target index for each trial."""
    return np.argmax(cca_scores(signals, freqs, fs, n_harmonics), axis=1)
