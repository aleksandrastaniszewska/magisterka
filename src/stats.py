# Statystyki porownawcze metod odniesienia.
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .config import current_dir


METHODS = ("CCA", "FBCCA", "TRCA", "eTRCA")
WINDOWS = (0.25, 0.5, 1.0, 1.5, 2.0)
HEADBANDS = ("mokra", "sucha")
COMPARISONS = (
    ("FBCCA vs CCA", "FBCCA", "CCA", 0, 0),
    ("eTRCA vs TRCA", "eTRCA", "TRCA", 9, 9),
)


def _holm(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    for rank, index in enumerate(order):
        corrected = values[index] * (len(values) - rank)
        running = max(running, corrected)
        adjusted[index] = min(running, 1.0)
    return adjusted


def calculate_statistics(rows=None, csv_path=None, output_path=None):
    """Wykonuje 20 testow Wilcoxona i korekte Holma."""
    if rows is None:
        df = pd.read_csv(csv_path) if csv_path is not None else pd.read_csv(
            Path(current_dir) / "results" / "baselines.csv"
        )
    else:
        df = pd.DataFrame(rows)

    tests = []
    for label, method_a, method_b, calib_a, calib_b in COMPARISONS:
        for window in WINDOWS:
            for headband in HEADBANDS:
                first = df[
                    (df.method == method_a)
                    & (df.headband == headband)
                    & (df.window == window)
                    & (df.n_calib == calib_a)
                ].pivot_table(index="subject", values="accuracy")
                second = df[
                    (df.method == method_b)
                    & (df.headband == headband)
                    & (df.window == window)
                    & (df.n_calib == calib_b)
                ].pivot_table(index="subject", values="accuracy")
                paired = first.join(second, lsuffix="_a", rsuffix="_b").dropna()
                differences = paired["accuracy_a"].to_numpy() - paired["accuracy_b"].to_numpy()
                p_value = 1.0 if np.all(differences == 0) else float(
                    wilcoxon(differences, alternative="two-sided").pvalue
                )
                tests.append({
                    "comparison": label,
                    "window": window,
                    "headband": headband,
                    "mean_difference": float(np.mean(differences)),
                    "p": p_value,
                })

    adjusted = _holm([test["p"] for test in tests])
    for test, adjusted_p in zip(tests, adjusted):
        test["p_adjusted"] = float(adjusted_p)
        test["significant"] = bool(adjusted_p < 0.05)

    path = Path(output_path) if output_path is not None else Path(current_dir) / "results" / "stats_baselines.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tests).to_csv(path, index=False)
    return tests, path
