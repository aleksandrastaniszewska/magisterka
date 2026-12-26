import os

import numpy as np
import scipy.io as sio
from scipy.signal import butter, detrend, filtfilt, iirnotch, lfilter

from .config import ONSET, current_dir, fs, path_filtered, path_raw


# Zbiera ścieżki do plików MAT z podanego katalogu i dopisuje je do listy.
def read_file(path, mat_files):
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith(".mat"):
                mat_files.append(os.path.join(root, file))

# Zapisuje przefiltrowane dane EEG w pliku MAT o tej samej nazwie.
def save_filtered_file(file, eeg):
    output_dir = os.path.join(current_dir, "filtered_data")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, os.path.basename(file))

    sio.savemat(output_path, {"data": eeg})

    print(f"Saved: {output_path}")
                
# Detrend, pasmo 6-50 Hz i filtr 50 Hz; czas musi być na podanej osi.
def filter_signal(eeg, axis=-1):
    eeg = detrend(eeg, axis=axis)
    band_numerator, band_denominator = butter(4, [6 / (fs / 2), 50 / (fs / 2)], btype="bandpass")
    eeg = filtfilt(band_numerator, band_denominator, eeg, axis=axis)
    notch_numerator, notch_denominator = iirnotch(50, 30, fs=fs)
    return filtfilt(notch_numerator, notch_denominator, eeg, axis=axis)


# Filtruje wszystkie próby z podanych plików MAT, wycina okno SSVEP i zapisuje wyniki.
# Filtr widzi całą próbę, więc te dane służą do widm, a nie do oceny krótkich okien.
def filter(mat_files):
    for file in mat_files:
        mat = sio.loadmat(file)
        if 'data' in mat:
            filtered_eeg = filter_signal(mat['data'], axis=1)[:, ONSET:ONSET + 500, :, :, :]
            save_filtered_file(file, filtered_eeg)


# Wczytuje surowe próby osoby: X (próby, kanały, 710 próbek) oraz y, headband i block.
def load_raw_subject(subject):
    data = sio.loadmat(os.path.join(path_raw, f"{subject}.mat"))["data"].astype(float)
    n_channels, n_samples, n_headbands, n_blocks, n_targets = data.shape
    X = data.transpose(2, 3, 4, 0, 1).reshape(-1, n_channels, n_samples)
    headband, block, y = (index.ravel() for index in np.indices((n_headbands, n_blocks, n_targets)))
    return {"X": X, "y": y, "headband": headband, "block": block}


# Filtr przyczynowy (tylko przeszłe próbki), te same pasma co wyżej. Wynik dla okna nie zależy
# od późniejszego sygnału i ten sam filtr można stosować w trybie online.
# Zwraca odcinek od początku próby do końca okna; samo okno to [..., ONSET:].
def filter_window(raw_trials, window):
    epochs = raw_trials[..., :ONSET + int(round(window * fs))]
    epochs = epochs - epochs[..., :ONSET].mean(axis=-1, keepdims=True)  # poziom sprzed bodźca
    band_numerator, band_denominator = butter(4, [6 / (fs / 2), 50 / (fs / 2)], btype="bandpass")
    notch_numerator, notch_denominator = iirnotch(50, 30, fs=fs)
    return lfilter(notch_numerator, notch_denominator,
                   lfilter(band_numerator, band_denominator, epochs, axis=-1), axis=-1)
