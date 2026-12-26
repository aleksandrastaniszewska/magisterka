# Ewaluacja metod odniesienia CCA, FBCCA, TRCA i eTRCA.
from pathlib import Path

import numpy as np
import pandas as pd

from .cca import cca_scores
from .config import ONSET, WINDOWS, current_dir, fs, n_harmonics, target_freq
from .fbcca import fbcca_window_scores
from .preprocessing import filter_window, load_raw_subject
from .trca import etrca_predict_many, make_templates, trca_filters, trca_predict_many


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


def block_splits(blocks, n_calib):
    """Walidacja krzyżowa po blokach: kalibracja to n_calib kolejnych bloków, przesuwanych
    cyklicznie po wszystkich pozycjach; test na pozostałych. Zwraca pary masek."""
    n_blocks = int(blocks.max()) + 1
    for start in range(n_blocks):
        calibration = np.isin(blocks, (start + np.arange(n_calib)) % n_blocks)
        yield calibration, ~calibration


def expected_results(methods, windows):
    """Wszystkie kombinacje (opaska, okno, metoda, bloki kalibracji), które powinny być w CSV."""
    return {
        (headband, float(window), method, n_calib)
        for headband in ("sucha", "mokra")
        for window in windows
        for method in methods
        for n_calib in (CALIBRATION_BLOCKS if method in ("TRCA", "eTRCA") else (0, *CALIBRATION_BLOCKS))
    }


def find_missing_subjects(df, subjects, methods, windows):
    """Osoby, którym w wynikach brakuje choć jednej kombinacji."""
    expected = expected_results(methods, windows)
    columns = ["headband", "window", "method", "n_calib"]
    done = {subject: set(group[columns].itertuples(index=False, name=None))
            for subject, group in df.groupby("subject")}
    return [subject for subject in subjects if not expected <= done.get(subject, set())]


def evaluate_subject(subject_id, windows, methods):
    rows = []
    raw = load_raw_subject(subject_id)
    for headband_id in (0, 1):
        selected = raw["headband"] == headband_id
        raw_signals = raw["X"][selected]
        subject_labels = raw["y"][selected]
        subject_blocks = raw["block"][selected]

        for window in windows:
            epochs = filter_window(raw_signals, window)
            subject_signals = epochs[..., ONSET:]
            fbcca_predictions = None
            cca_predictions = None
            if "CCA" in methods:
                cca_predictions = np.argmax(
                    cca_scores(subject_signals, target_freq, fs, n_harmonics), axis=1
                )
                _append_result(rows, subject_id, headband_id, window, "CCA", 0, subject_labels, cca_predictions)
            if "FBCCA" in methods:
                fbcca_predictions = np.argmax(
                    fbcca_window_scores(epochs, ONSET, target_freq, fs, n_harmonics), axis=1
                )
                _append_result(rows, subject_id, headband_id, window, "FBCCA", 0, subject_labels, fbcca_predictions)

            for n_calib in CALIBRATION_BLOCKS:
                # CCA i FBCCA nie mają kalibracji, a po rotacji każda próba jest testowa
                # tyle samo razy, więc wynik jest taki sam jak na wszystkich blokach.
                if "CCA" in methods:
                    _append_result(rows, subject_id, headband_id, window, "CCA", n_calib,
                                   subject_labels, cca_predictions)
                if "FBCCA" in methods:
                    _append_result(rows, subject_id, headband_id, window, "FBCCA", n_calib,
                                   subject_labels, fbcca_predictions)
                calibrated = [m for m in ("TRCA", "eTRCA") if m in methods]
                if not calibrated:
                    continue
                truths = []
                predictions = {method: [] for method in calibrated}
                for calibration, testing in block_splits(subject_blocks, n_calib):
                    templates = make_templates(subject_signals[calibration], subject_labels[calibration])
                    filters = trca_filters(subject_signals[calibration], subject_labels[calibration])
                    truths.append(subject_labels[testing])
                    for method in calibrated:
                        predict = trca_predict_many if method == "TRCA" else etrca_predict_many
                        predictions[method].append(predict(subject_signals[testing], templates, filters))
                truth = np.concatenate(truths)
                for method in calibrated:
                    _append_result(rows, subject_id, headband_id, window, method, n_calib,
                                   truth, np.concatenate(predictions[method]))
    return rows


def evaluate_baselines(
    subjects,
    windows=WINDOWS,
    methods=("CCA", "FBCCA", "TRCA", "eTRCA"),
):
    """Evaluate selected reference methods and merge them into the CSV."""
    supported_methods = ("CCA", "FBCCA", "TRCA", "eTRCA")
    methods = tuple(method for method in supported_methods if method in methods)

    rows = []
    for index, subject_id in enumerate(subjects, start=1):
        print(f"Postep: [{index}/{len(subjects)}] {subject_id}", flush=True)
        rows.extend(evaluate_subject(subject_id, windows, methods))
    save_results(rows)
    return rows


def save_results(rows):
    """Dopisuje wyniki do CSV; nowe wiersze zastępują stare o tym samym kluczu."""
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
