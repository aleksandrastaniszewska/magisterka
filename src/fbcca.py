# FBCCA (Filter Bank CCA) - metoda odniesienia bez kalibracji.
# Pomysl: liczymy zwykle CCA kilka razy, na roznych pasmach czestotliwosci,
# i sumujemy wyniki z wagami. Dzieki temu lepiej widac harmoniczne.
import numpy as np
from scipy.signal import cheby1, filtfilt

from .cca import cca_scores

DEFAULT_FBCCA_BANDS = 3


def filter_bank(signals, fs, n_bands=DEFAULT_FBCCA_BANDS):
    """Krok 1: robi kilka wersji sygnalu, kazda w innym pasmie."""
    lower_edges = [6, 14, 22, 30, 38][:n_bands]
    bands = []
    for lower_edge in lower_edges:
        numerator, denominator = cheby1(4, 1.0, (lower_edge, 50), btype="bandpass", fs=fs)
        bands.append(filtfilt(numerator, denominator, signals, axis=-1))
    return np.stack(bands)


def fbcca_scores_from_bands(bands, freqs, fs, n_harmonics=3, n_samples=None):
    """Krok 2: w kazdym pasmie liczy CCA i sumuje wyniki z wagami."""
    if n_samples is not None:
        bands = bands[..., :n_samples]

    result = 0
    for band_index, band in enumerate(bands, start=1):
        weight = band_index ** -1.25 + 0.25
        correlations = cca_scores(band, freqs, fs, n_harmonics)
        result = result + weight * correlations ** 2
    return result


def fbcca_scores(signals, freqs, fs, n_harmonics=3, n_bands=DEFAULT_FBCCA_BANDS, n_samples=None):
    """Krok 1 + krok 2 razem."""
    bands = filter_bank(signals, fs, n_bands)
    return fbcca_scores_from_bands(bands, freqs, fs, n_harmonics, n_samples)


def fbcca_window_scores(epochs, onset, freqs, fs, n_harmonics=3):
    """Krok 1 + krok 2 dla prób uciętych na końcu okna (filter_window); okno zaczyna się od onset."""
    bands = filter_bank(epochs, fs)[..., onset:]
    return fbcca_scores_from_bands(bands, freqs, fs, n_harmonics)


def fbcca_predict(signals, freqs, fs, n_harmonics=3):
    """Krok 3: wybiera cel z najwyzszym wynikiem."""
    return np.argmax(fbcca_scores(signals, freqs, fs, n_harmonics), axis=1)
