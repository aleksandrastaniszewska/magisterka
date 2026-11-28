import os
import shutil

import scipy.io as sio
from scipy.signal import butter, detrend, filtfilt, iirnotch

from .config import current_dir, fs, path_filtered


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
                
# Filtruje wszystkie próby z podanych plików MAT, wycina okno SSVEP i zapisuje wyniki.
def filter(mat_files):
    if os.path.exists(path_filtered):
        shutil.rmtree(path_filtered)
    for file in mat_files:
        mat = sio.loadmat(file)
        if 'data' in mat:
            eeg = mat['data']
            start, end = 160, 660
            eeg_full = detrend(eeg, axis=1)
            band_numerator, band_denominator = butter(4, [6 / (fs / 2), 50 / (fs / 2)], btype="bandpass")
            bandpass_full = filtfilt(band_numerator, band_denominator, eeg_full, axis=1)
            notch_numerator, notch_denominator = iirnotch(50, 30, fs=fs)
            filtered_full = filtfilt(notch_numerator, notch_denominator, bandpass_full, axis=1)
            filtered_eeg = filtered_full[:, start:end, :, :, :]
            save_filtered_file(file, filtered_eeg)
