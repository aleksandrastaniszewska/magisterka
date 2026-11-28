# Ewaluacja metod odniesienia CCA, FBCCA, TRCA i eTRCA.
from pathlib import Path

import numpy as np
import pandas as pd

from .cca import cca_scores
from .config import current_dir, fs, n_harmonics, target_freq
from .fbcca import DEFAULT_FBCCA_BANDS, fbcca_scores_from_bands, filter_bank
from .trca import etrca_predict, make_templates, trca_filters, trca_predict


CALIBRATION_BLOCKS = (2, 4, 6, 9)


def _itr(accuracy, window):
    n_targets = len(target_freq)
    if accuracy <= 1 / n_targets:
        return 0.0
    if accuracy <= 0 or accuracy >= 1:
        bits_per_selection = 0.0 if accuracy <= 0 else np.log2(n_targets)
    else:
        bits_per_selection = (
            np.log2(n_targets)
            + accuracy * np.log2(accuracy)
            + (1 - accuracy) * np.log2((1 - accuracy) / (n_targets - 1))
        )
    return float(60 / (window + 0.5) * bits_per_selection)


def _append_result(rows, subject, headband, window, method, n_calib, truth, prediction):
    accuracy = float(np.mean(truth == prediction))
    rows.append({
        "subject": subject,
        "headband": "sucha" if headband == 0 else "mokra",
        "window": window,
        "method": method,
        "n_calib": n_calib,
        "accuracy": accuracy,
        "itr": _itr(accuracy, window),
    })


def _evaluate_subject(signals, labels, subjects, headbands, blocks, subject_id, windows, methods):
    rows = []
    for headband_id in (0, 1):
        selected = (subjects == subject_id) & (headbands == headband_id)
        subject_signals = signals[selected]
        subject_labels = labels[selected]
        subject_blocks = blocks[selected]

        fbcca_bands = filter_bank(subject_signals, fs, n_bands=DEFAULT_FBCCA_BANDS) if "FBCCA" in methods else None
        for window in windows:
            n_samples = int(window * fs)
            fbcca_predictions = None
            cca_predictions = None
            if "CCA" in methods:
                cca_predictions = np.argmax(
                    cca_scores(subject_signals[..., :n_samples], target_freq, fs, n_harmonics),
                    axis=1,
                )
                _append_result(rows, subject_id, headband_id, window, "CCA", 0, subject_labels, cca_predictions)
            if "FBCCA" in methods:
                fbcca_predictions = np.argmax(
                    fbcca_scores_from_bands(
                        fbcca_bands, target_freq, fs, n_harmonics, n_samples=n_samples
                    ),
                    axis=1,
                )
                _append_result(rows, subject_id, headband_id, window, "FBCCA", 0, subject_labels, fbcca_predictions)

            for n_calib in CALIBRATION_BLOCKS:
                calibration = subject_blocks < n_calib
                testing = subject_blocks >= n_calib
                test_labels = subject_labels[testing]
                if "CCA" in methods:
                    _append_result(
                        rows, subject_id, headband_id, window, "CCA", n_calib,
                        test_labels, cca_predictions[testing],
                    )
                if "FBCCA" in methods:
                    _append_result(
                        rows, subject_id, headband_id, window, "FBCCA", n_calib,
                        test_labels, fbcca_predictions[testing],
                    )
                if "TRCA" in methods or "eTRCA" in methods:
                    calibration_signals = subject_signals[calibration, ..., :n_samples]
                    test_signals = subject_signals[testing, ..., :n_samples]
                    templates = make_templates(calibration_signals, subject_labels[calibration])
                    filters = trca_filters(calibration_signals, subject_labels[calibration])
                    if "TRCA" in methods:
                        predictions = np.asarray([
                            trca_predict(trial, templates, filters) for trial in test_signals
                        ])
                        _append_result(
                            rows, subject_id, headband_id, window, "TRCA", n_calib,
                            test_labels, predictions,
                        )
                    if "eTRCA" in methods:
                        predictions = np.asarray([
                            etrca_predict(trial, templates, filters) for trial in test_signals
                        ])
                        _append_result(
                            rows, subject_id, headband_id, window, "eTRCA", n_calib,
                            test_labels, predictions,
                        )
    return rows


def evaluate_baselines(
    dataset_path,
    windows=(0.25, 0.5, 1.0, 1.5, 2.0),
    subjects=None,
    methods=("CCA", "FBCCA", "TRCA", "eTRCA"),
):
    """Evaluate selected reference methods and merge them into the CSV."""
    supported_methods = ("CCA", "FBCCA", "TRCA", "eTRCA")
    methods = tuple(method for method in supported_methods if method in methods)

    with np.load(dataset_path) as dataset:
        X = dataset["X"]
        y = dataset["y"]
        subject = dataset["subject"]
        headband = dataset["headband"]
        block = dataset["block"]

    selected_subjects = sorted(np.unique(subject).tolist())
    if subjects is not None:
        selected_subjects = [s for s in selected_subjects if s in set(subjects)]

    rows = []
    for index, subject_id in enumerate(selected_subjects, start=1):
        print(f"Postep: [{index}/{len(selected_subjects)}] {subject_id}", flush=True)
        rows.extend(
            _evaluate_subject(
                X, y, subject, headband, block, subject_id, windows, methods
            )
        )

    results_path = Path(current_dir) / "results" / "baselines.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    if results_path.is_file():
        old = pd.read_csv(results_path)
        merged = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    else:
        merged = pd.DataFrame(rows)
    merged = merged.drop_duplicates(
        subset=["subject", "headband", "window", "method", "n_calib"],
        keep="last",
    )
    merged.to_csv(results_path, index=False)
    print(f"Zapisano wyniki: {results_path}")
    return rows
