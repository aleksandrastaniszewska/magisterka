# Trening i ocena sieci. Uruchom np.: python -m src.train --window 1.0
#
# Protokół (osobno dla każdej opaski i długości okna):
#   - osoby dzielimy na 5 grup; testowana grupa nie bierze udziału w uczeniu,
#   - z pozostałych osób 10 służy do walidacji (wybór liczby epok),
#   - dwie sieci: SSVEPNet (w wynikach "DNN") i EEGNet; obie dostają te same osoby i grupy,
#   - "DNN": sieć uczona tylko na innych osobach, test na wszystkich 120 próbach osoby,
#   - "DNN-FT": ta sama sieć dostrojona na 4 blokach osoby; rotacje bloków jak dla eTRCA.
import argparse
import copy
import itertools
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import cheby1, lfilter
from torch import nn

from .config import ONSET, current_dir, fs, path_raw
from .evaluate import _itr, block_splits
from .model import MODELS
from .preprocessing import filter_window, load_raw_subject

RESULTS_PATH = Path(current_dir) / "results" / "network.csv"
MODELS_DIR = Path(current_dir) / "models"
N_FOLDS = 5
N_VALIDATION = 10
N_CALIB = 4
FINE_TUNE_EPOCHS = (10, 20, 40, 80)
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
BATCH_SIZE = 256
PATIENCE = 15  # ile epok bez poprawy na walidacji kończy uczenie


def prepare_subject(subject, window):
    """Zwraca {opaska: (X, y, block)}; X ma kształt (120, 3, 8, próbki)."""
    raw = load_raw_subject(subject)
    epochs = filter_window(raw["X"], window)
    bands = []
    for lower_edge in (6, 14, 22):  # filtry przyczynowe, jak w filter_window
        numerator, denominator = cheby1(4, 1.0, (lower_edge, 50), btype="bandpass", fs=fs)
        bands.append(lfilter(numerator, denominator, epochs, axis=-1)[..., ONSET:])
    X = np.stack(bands, axis=1)
    X = (X - X.mean(axis=(2, 3), keepdims=True)) / X.std(axis=(2, 3), keepdims=True)
    result = {}
    for headband_id, name in ((1, "mokra"), (0, "sucha")):
        chosen = raw["headband"] == headband_id
        result[name] = (X[chosen].astype(np.float32), raw["y"][chosen], raw["block"][chosen])
    return result


def _tensors(data, subjects, headband, device):
    X = np.concatenate([data[s][headband][0] for s in subjects])
    y = np.concatenate([data[s][headband][1] for s in subjects])
    return torch.from_numpy(X).to(device), torch.from_numpy(y).long().to(device)


def _run_epoch(model, optimizer, X, y, batch_size, generator):
    model.train()
    order = torch.randperm(len(y), generator=generator).to(y.device)
    for batch in order.split(batch_size):
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(X[batch]), y[batch]).backward()
        optimizer.step()


@torch.no_grad()
def _predict(model, X):
    model.eval()
    return torch.cat([model(part).argmax(dim=1) for part in X.split(1024)]).cpu().numpy()


def train_global(network, data, train_ids, validation_ids, headband, device, max_epochs, generator):
    """Uczy sieć na wielu osobach; zostawia wagi z najlepszej epoki na walidacji."""
    X, y = _tensors(data, train_ids, headband, device)
    X_val, y_val = _tensors(data, validation_ids, headband, device)
    model = network(X.shape[-1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_accuracy, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, max_epochs + 1):
        _run_epoch(model, optimizer, X, y, BATCH_SIZE, generator)
        accuracy = float((_predict(model, X_val) == y_val.cpu().numpy()).mean())
        if accuracy > best_accuracy:
            best_accuracy, best_state, best_epoch = accuracy, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    print(f"  walidacja {best_accuracy:.3f}, epoka {best_epoch}", flush=True)
    return model, {"validation_accuracy": best_accuracy, "best_epoch": best_epoch}


def make_folds(subjects):
    """Stały podział osób na grupy testowe."""
    shuffled = np.random.default_rng(0).permutation(sorted(subjects))
    return [sorted(part.tolist()) for part in np.array_split(shuffled, N_FOLDS)]


def model_path(name, headband, window, fold):
    return MODELS_DIR / f"{MODELS[name][2]}_{headband}_{window:g}s_grupa{fold + 1}.pt"


def training_settings(name, data, train_ids, validation_ids, headband, max_epochs):
    """Wszystko, od czego zależą wagi. Inne ustawienia oznaczają, że zapisana sieć jest nieaktualna."""
    X = data[train_ids[0]][headband][0]
    return {
        "architektura": str(MODELS[name][0](X.shape[-1])),
        "suma_kontrolna_danych": round(float(np.abs(X).mean()), 4),  # wykrywa zmianę filtrowania
        "osoby_uczace": list(train_ids), "osoby_walidacyjne": list(validation_ids),
        "max_epok": max_epochs, "cierpliwosc": PATIENCE, "batch": BATCH_SIZE,
        "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
    }


def load_or_train(name, data, train_ids, validation_ids, headband, window, fold, device, max_epochs, generator):
    """Wczytuje sieć z models/, jeśli powstała przy tych samych ustawieniach; inaczej uczy i zapisuje."""
    network = MODELS[name][0]
    path = model_path(name, headband, window, fold)
    settings = training_settings(name, data, train_ids, validation_ids, headband, max_epochs)
    if path.is_file():
        saved = torch.load(path, map_location=device, weights_only=True)
        if saved.get("settings") == settings:
            model = network(data[train_ids[0]][headband][0].shape[-1]).to(device)
            model.load_state_dict(saved["state"])
            info = saved["info"]
            print(f"  wczytano sieć {path.name} (walidacja {info['validation_accuracy']:.3f}, "
                  f"epoka {info['best_epoch']}, z {info['date']})", flush=True)
            return model
        # nie kasujemy: poprzednia sieć zostaje pod inną nazwą
        backup = path.with_name(f"{path.name}.stara-{datetime.now():%Y%m%d-%H%M%S-%f}")
        path.rename(backup)
        print(f"  zapisana sieć ma inne ustawienia, uczę od nowa (poprzednia: {backup.name})", flush=True)
    model, info = train_global(network, data, train_ids, validation_ids, headband, device,
                               max_epochs, generator)
    info["date"] = f"{datetime.now():%Y-%m-%d %H:%M}"
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "settings": settings, "info": info}, path)
    print(f"  zapisano sieć: {path.name}", flush=True)
    return model


def add_info(path, **values):
    """Dopisuje informacje do metryczki zapisanej sieci."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    saved["info"].update(values)
    torch.save(saved, path)


def fine_tune(model, X, y, calibration, testing, checkpoints, generator):
    """Dostraja kopię sieci; zwraca przewidywania testowe po każdej liczbie epok z checkpoints."""
    tuned = copy.deepcopy(model)
    optimizer = torch.optim.Adam(tuned.parameters(), lr=3e-4, weight_decay=1e-3)
    calibration = torch.from_numpy(calibration).to(X.device)
    testing = torch.from_numpy(testing).to(X.device)
    outputs = {}
    for epoch in range(1, max(checkpoints) + 1):
        _run_epoch(tuned, optimizer, X[calibration], y[calibration], 48, generator)
        if epoch in checkpoints:
            outputs[epoch] = _predict(tuned, X[testing])
    return outputs


def choose_fine_tune_epochs(model, data, validation_ids, headband, device, generator):
    scores = {epochs: [] for epochs in FINE_TUNE_EPOCHS}
    for subject in validation_ids:
        X, y = _tensors(data, [subject], headband, device)
        calibration, testing = next(block_splits(data[subject][headband][2], N_CALIB))
        outputs = fine_tune(model, X, y, calibration, testing, FINE_TUNE_EPOCHS, generator)
        for epochs, predicted in outputs.items():
            scores[epochs].append((predicted == data[subject][headband][1][testing]).mean())
    return max(FINE_TUNE_EPOCHS, key=lambda epochs: np.mean(scores[epochs]))


def _row(subject, headband, window, method, n_calib, fold, truth, predicted):
    accuracy = float(np.mean(truth == predicted))
    return {"subject": subject, "headband": headband, "window": window, "method": method,
            "n_calib": n_calib, "accuracy": accuracy, "itr": _itr(accuracy, window), "fold": fold}


def save(rows, path):
    result = pd.DataFrame(rows)
    if path.is_file():
        result = pd.concat([pd.read_csv(path), result])
    keys = ["subject", "headband", "window", "method", "n_calib"]
    result.drop_duplicates(keys, keep="last").to_csv(path, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Trening i ocena sieci SSVEP")
    parser.add_argument("--window", type=float, default=1.0)
    parser.add_argument("--headbands", nargs="+", default=["mokra", "sucha"], choices=["mokra", "sucha"])
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    args = parser.parse_args(argv)

    subjects = sorted(p.stem for p in Path(path_raw).glob("S[0-9][0-9][0-9].mat"))
    data = {s: prepare_subject(s, args.window) for s in subjects}
    folds = make_folds(subjects)

    for name, headband, fold in itertools.product(args.models, args.headbands, args.folds):
        method = MODELS[name][1]
        torch.manual_seed(1000 + fold)
        generator = torch.Generator().manual_seed(2000 + fold)
        test_ids = folds[fold]
        others = [s for s in subjects if s not in test_ids]
        validation_ids = np.random.default_rng(fold).choice(others, N_VALIDATION, replace=False).tolist()
        train_ids = [s for s in others if s not in validation_ids]
        print(f"{method}, {headband}, okno {args.window} s, grupa {fold + 1}/{N_FOLDS}", flush=True)
        model = load_or_train(name, data, train_ids, validation_ids, headband, args.window, fold,
                              args.device, args.max_epochs, generator)
        # osobne ziarno: dostrajanie działa tak samo po treningu i po wczytaniu sieci
        torch.manual_seed(3000 + fold)
        generator = torch.Generator().manual_seed(4000 + fold)
        epochs = choose_fine_tune_epochs(model, data, validation_ids, headband, args.device, generator)
        add_info(model_path(name, headband, args.window, fold), fine_tune_epochs=epochs)
        rows = []
        for subject in test_ids:
            X, y = _tensors(data, [subject], headband, args.device)
            labels, blocks = data[subject][headband][1:]
            rows.append(_row(subject, headband, args.window, method, 0, fold, labels, _predict(model, X)))
            truths, predictions = [], []
            for calibration, testing in block_splits(blocks, N_CALIB):
                outputs = fine_tune(model, X, y, calibration, testing, (epochs,), generator)
                truths.append(labels[testing])
                predictions.append(outputs[epochs])
            rows.append(_row(subject, headband, args.window, f"{method}-FT", N_CALIB, fold,
                             np.concatenate(truths), np.concatenate(predictions)))
        save(rows, args.output)
        table = pd.DataFrame(rows).groupby("method").accuracy.mean()
        print(f"  epoki dostrajania {epochs}; test: {table.round(3).to_dict()}", flush=True)


if __name__ == "__main__":
    main()
