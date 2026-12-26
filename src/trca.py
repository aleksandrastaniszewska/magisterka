# Metody odniesienia TRCA i eTRCA, z kalibracją na blokach danej osoby. Służą tylko do porównania z siecią.
import numpy as np
from scipy.linalg import eigh


N_TARGETS = 12


def make_templates(calibration_signals, calibration_labels):
    """Average calibration trials into one channel-by-time template per target."""
    return np.stack(
        [np.asarray(calibration_signals)[np.asarray(calibration_labels) == target].mean(axis=0)
         for target in range(N_TARGETS)]
    )


def trca_filters(calibration_signals, calibration_labels):
    """Compute each target's leading generalized TRCA eigenvector."""
    calibration_signals = np.asarray(calibration_signals)
    calibration_labels = np.asarray(calibration_labels)
    filters = np.empty((calibration_signals.shape[1], N_TARGETS), dtype=float)
    for target in range(N_TARGETS):
        trials = calibration_signals[calibration_labels == target]
        centered = trials - trials.mean(axis=-1, keepdims=True)
        within_trial = np.einsum("ict,idt->cd", centered, centered)
        summed_trials = centered.sum(axis=0)
        between_trial = summed_trials @ summed_trials.T - within_trial
        between_trial = (between_trial + between_trial.T) / 2
        eigenvalues, eigenvectors = eigh(between_trial, within_trial)
        filters[:, target] = eigenvectors[:, np.argmax(eigenvalues)]
    return filters


def _pearson_correlation(first, second):
    return float(np.corrcoef(np.asarray(first).ravel(), np.asarray(second).ravel())[0, 1])


def etrca_predict_many(trials, templates, filters):
    """To samo co etrca_predict, ale dla wielu prób naraz."""
    def normalize(values):
        values = values.reshape(len(values), -1)
        values = values - values.mean(axis=1, keepdims=True)
        return values / np.linalg.norm(values, axis=1, keepdims=True)

    projected = normalize(np.einsum("cf,nct->nft", filters, trials, optimize=True))
    references = normalize(np.einsum("cf,kct->kft", filters, templates, optimize=True))
    return np.argmax(projected @ references.T, axis=1)


def trca_predict_many(trials, templates, filters):
    """To samo co trca_predict (osobny filtr dla każdego celu), ale dla wielu prób naraz."""
    projected = np.einsum("ck,nct->nkt", filters, trials, optimize=True)
    references = np.einsum("ck,kct->kt", filters, templates, optimize=True)
    projected = projected - projected.mean(axis=-1, keepdims=True)
    references = references - references.mean(axis=-1, keepdims=True)
    scores = np.einsum("nkt,kt->nk", projected, references, optimize=True)
    scores /= np.linalg.norm(projected, axis=-1) * np.linalg.norm(references, axis=-1)
    return np.argmax(scores, axis=1)


def trca_predict(trial, templates, filters):
    """Predict a target from target-specific spatially filtered correlations."""
    trial = np.asarray(trial)
    correlations = np.empty(N_TARGETS, dtype=float)
    for target in range(N_TARGETS):
        weight = filters[:, target]
        correlations[target] = _pearson_correlation(
            weight @ trial, weight @ templates[target]
        )
    return int(np.argmax(correlations))


def etrca_predict(trial, templates, filters):
    """Predict using the flattened responses of all TRCA spatial filters."""
    trial = np.asarray(trial)
    correlations = np.empty(N_TARGETS, dtype=float)
    for target in range(N_TARGETS):
        correlations[target] = _pearson_correlation(
            filters.T @ trial, filters.T @ templates[target]
        )
    return int(np.argmax(correlations))
