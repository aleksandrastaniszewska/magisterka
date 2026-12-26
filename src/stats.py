# Statystyki porownawcze metod odniesienia.
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .config import WINDOWS, current_dir


HEADBANDS = ("mokra", "sucha")
# (etykieta, (metoda, opaska, n_calib), (metoda, opaska, n_calib)); opaska None = obie osobno.
COMPARISONS = (
    ("FBCCA vs CCA", ("FBCCA", None, 0), ("CCA", None, 0)),
    ("eTRCA vs TRCA", ("eTRCA", None, 4), ("TRCA", None, 4)),
    ("eTRCA vs FBCCA", ("eTRCA", None, 4), ("FBCCA", None, 0)),
    *((f"mokra vs sucha ({m})", (m, "mokra", k), (m, "sucha", k))
      for m, k in (("CCA", 0), ("FBCCA", 0), ("TRCA", 4), ("eTRCA", 4))),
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
    """Testy Wilcoxona dla par osób i korekta Holma po wszystkich testach razem."""
    if rows is None:
        df = pd.read_csv(csv_path or Path(current_dir) / "results" / "baselines.csv")
    else:
        df = pd.DataFrame(rows)

    def per_subject(method, headband, window, n_calib):
        chosen = df[(df.method == method) & (df.headband == headband)
                    & (df.window == window) & (df.n_calib == n_calib)]
        return chosen.set_index("subject")["accuracy"]

    tests = []
    for label, (method_a, band_a, calib_a), (method_b, band_b, calib_b) in COMPARISONS:
        for window in WINDOWS:
            for headband in ([None] if band_a else HEADBANDS):
                paired = pd.concat(
                    [per_subject(method_a, band_a or headband, window, calib_a),
                     per_subject(method_b, band_b or headband, window, calib_b)],
                    axis=1, join="inner",
                )
                differences = (paired.iloc[:, 0] - paired.iloc[:, 1]).to_numpy()
                p_value = 1.0 if np.all(differences == 0) else float(
                    wilcoxon(differences, alternative="two-sided").pvalue
                )
                tests.append({
                    "comparison": label,
                    "window": window,
                    "headband": headband or "obie",
                    "n": len(differences),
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
