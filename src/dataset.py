# Odpowiada za przygotowanie i ładowanie zbiorów danych.
import os

import numpy as np
import scipy.io as sio

from .config import path_filtered


def build_dataset(mat_files):
    signals = []
    labels = []
    subjects = []
    headbands = []
    blocks = []

    for file in mat_files:
        mat = sio.loadmat(file)
        if "data" not in mat:
            continue

        data = mat["data"]
        _, _, n_headbands, n_blocks, n_targets = data.shape
        subject_id = os.path.basename(file)[:-4]

        for headband in range(n_headbands):
            for block in range(n_blocks):
                for target in range(n_targets):
                    signals.append(data[:, :, headband, block, target])
                    labels.append(target)
                    subjects.append(subject_id)
                    headbands.append(headband)
                    blocks.append(block)

    signal_array = np.stack(signals)
    label_array = np.asarray(labels)
    subject = np.asarray(subjects)
    headband = np.asarray(headbands)
    block = np.asarray(blocks)

    os.makedirs(path_filtered, exist_ok=True)
    np.savez(
        os.path.join(path_filtered, "dataset.npz"),
        X=signal_array,
        y=label_array,
        subject=subject,
        headband=headband,
        block=block,
    )

    return signal_array, label_array, subject, headband, block
