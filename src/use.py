# Użycie zapisanej sieci: zgadywanie celów dla bloku wybranej osoby.
import re

import torch

from .model import MODELS
from .train import MODELS_DIR, make_folds, prepare_subject


def saved_models():
    """Lista zapisanych sieci z models/: słowniki z nazwą, opaską, oknem, grupą i ścieżką."""
    names = {prefix: name for name, (_, _, prefix) in MODELS.items()}
    found = []
    for path in sorted(MODELS_DIR.glob("*.pt")):
        match = re.fullmatch(r"(\w+?)_(mokra|sucha)_([\d.]+)s_grupa(\d+)", path.stem)
        if match and match[1] in names:
            found.append({"name": names[match[1]], "headband": match[2], "window": float(match[3]),
                          "fold": int(match[4]) - 1, "path": path})
    return found


def describe(model_info):
    """Krótki opis z metryczki sieci."""
    info = torch.load(model_info["path"], map_location="cpu", weights_only=True).get("info")
    if not info:
        return "brak metryczki"
    return f"walidacja {info['validation_accuracy']:.0%}, epoka {info['best_epoch']}, z {info['date']}"


def unseen_subjects(subjects, fold):
    """Osoby, na których sieć z danej grupy się nie uczyła (ani nie była walidowana)."""
    return make_folds(subjects)[fold]


@torch.no_grad()
def predict_block(model_info, subject, block):
    """Zwraca (prawdziwe cele, zgadnięte cele, pewność) dla 12 prób jednego bloku."""
    X, y, blocks = prepare_subject(subject, model_info["window"])[model_info["headband"]]
    network = MODELS[model_info["name"]][0](X.shape[-1])
    saved = torch.load(model_info["path"], map_location="cpu", weights_only=True)
    network.load_state_dict(saved.get("state", saved))  # starsze pliki to same wagi
    network.eval()
    chosen = blocks == block
    probabilities = network(torch.from_numpy(X[chosen])).softmax(dim=1)
    confidence, predicted = probabilities.max(dim=1)
    return y[chosen], predicted.numpy(), confidence.numpy()
