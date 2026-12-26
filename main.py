# Uruchom: python main.py  (program zapyta, co chcesz zrobić)
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src import plots
from src.config import path_raw, path_filtered, target_freq
from src.dataset import build_dataset
from src.evaluate import CALIBRATION_BLOCKS, evaluate_baselines, find_missing_subjects
from src.preprocessing import filter as filter_eeg
from src.stats import calculate_statistics

DATASET_PATH = Path(path_filtered) / "dataset.npz"


def ask_choice(question, options, default):
    """Jedna opcja z listy; Enter = domyślna."""
    print(f"\n{question}")
    for number, description in options.items():
        print(f"  {number}. {description}")
    while True:
        answer = input(f"Wybór [{default}]: ").strip() or str(default)
        if answer in map(str, options):
            return answer
        print("Wpisz jeden z numerów z listy.")


def ask_multiple(question, available, name="wszystkie", allow_all=True):
    """Kilka wartości z listy po przecinku albo Enter = wszystkie."""
    print(f"\n{question}")
    hint = f"  Dostępne: {', '.join(map(str, available))}  (Enter = {name})" if allow_all else f"  Dostępne: {', '.join(map(str, available))}"
    print(hint)
    while True:
        answer = input("Wybór: ").strip().replace(" ", "")
        if allow_all and (not answer or answer.lower() == "all"):
            return tuple(available)
        if not allow_all and not answer:
            print("Wybierz dokładnie jedną wartość.")
            continue
        entries = answer.split(",")
        mapping = {}
        for value in available:
            mapping[str(value).lower()] = value
            if isinstance(value, float):
                mapping[f"{value:g}".lower()] = value
        selected = [mapping.get(entry.lower()) for entry in entries]
        if None not in selected:
            return tuple(value for value in available if value in selected)
        print("Nie rozpoznaję, podaj wartości z listy po przecinku.")


def ask_single(question, available):
    """Dokładnie jedna wartość z listy (np. ID osoby)."""
    print(f"\n{question}")
    print(f"  Dostępne: {available[0]} ... {available[-1]} ({len(available)} wartości)")
    while True:
        answer = input("Wybór: ").strip().upper()
        if answer in available:
            return answer
        print("Nie ma takiej wartości, spróbuj jeszcze raz.")


def choose_methods():
    return ask_multiple("Które metody?", list(plots.METHODS), "wszystkie")


def choose_windows():
    return ask_multiple("Które okna [s]?", list(plots.WINDOWS), "wszystkie")


def ensure_dataset():
    """dataset.npz budujemy tylko raz; jeśli istnieje, nic nie liczymy ponownie."""
    if DATASET_PATH.is_file():
        return DATASET_PATH
    print("Brak dataset.npz, buduję z plików .mat (to trwa, ale tylko raz)...")
    raw = sorted(Path(path_raw).glob("S[0-9][0-9][0-9].mat"))
    filtered = Path(path_filtered)
    if raw:
        filter_eeg([p for p in raw if not (filtered / p.name).is_file()])
    files = [filtered / p.name for p in raw] or sorted(filtered.glob("S*.mat"))
    if not files:
        raise FileNotFoundError("Brak plików EEG Sxxx.mat")
    build_dataset(files)
    return DATASET_PATH


def list_subjects():
    subjects = sorted(p.stem for p in Path(path_raw).glob("S[0-9][0-9][0-9].mat"))
    if not subjects:
        raise FileNotFoundError(f"Brak surowych plików EEG Sxxx.mat w {path_raw}")
    return subjects


def run_evaluation():
    methods = choose_methods()
    windows = choose_windows()
    all_subjects = list_subjects()
    if ask_choice("Dla kogo liczyć?", {1: "wszystkie osoby", 2: "wybrane osoby (podam ID)"}, 1) == "1":
        subjects = all_subjects
    else:
        subjects = list(ask_multiple("ID osób:", all_subjects, "wszystkie"))

    if plots.CSV_PATH.is_file():
        df = plots.load_results()
        to_compute = find_missing_subjects(df, subjects, methods, windows)
    else:
        to_compute = subjects
    if not to_compute:
        print("Wszystkie wybrane wyniki już są w CSV, pomijam liczenie.")
        return
    print(f"Liczę: {len(to_compute)} z {len(subjects)} wybranych osób.")
    evaluate_baselines(to_compute, windows=windows, methods=methods)
    if find_missing_subjects(plots.load_results(), all_subjects, plots.METHODS, plots.WINDOWS):
        print("Statystyki pominięte: brakuje części wyników (policz wszystkie osoby, metody i okna).")
    else:
        print(f"Zapisano statystyki: {calculate_statistics()[1]}")


def plot_network_results(baselines):
    """Wykresy sieci z pełnego treningu albo z próby, po jednym na każde policzone okno."""
    sources = {"1": plots.CSV_PATH.parent / "network.csv", "2": plots.CSV_PATH.parent / "network_proba.csv"}
    existing = [key for key, path in sources.items() if path.is_file()]
    if not existing:
        print("Brak wyników sieci. Najpierw uruchom trenowanie (opcja 4) i poczekaj na linię 'test:'.")
        return []
    source = existing[0]
    if len(existing) == 2:
        source = ask_choice("Które wyniki?", {1: "pełny trening", 2: "próba"}, 1)
    network = pd.read_csv(sources[source])
    paths = [plots.plot_network(network, baselines, window) for window in sorted(network.window.unique())]
    return [path for path in paths if path]


def run_network():
    """Wybrana zapisana sieć zgaduje cele z jednego bloku osoby, na której się nie uczyła."""
    from src import use  # import tutaj, żeby reszta menu działała bez torch
    models = use.saved_models()
    if not models:
        print("Brak zapisanych sieci w models/. Najpierw uruchom trenowanie (opcja 4).")
        return
    options = {i: f"{m['name']}, opaska {m['headband']}, okno {m['window']:g} s, grupa {m['fold'] + 1} ({use.describe(m)})"
               for i, m in enumerate(models, start=1)}
    model = models[int(ask_choice("Która sieć?", options, 1)) - 1]
    candidates = use.unseen_subjects(list_subjects(), model["fold"])
    print("\nDostępne są tylko osoby, na których ta sieć się nie uczyła:")
    print("  " + ", ".join(candidates))
    subject = ask_single("ID osoby:", candidates)
    block = int(ask_choice("Który blok?", {b: f"blok {b}" for b in range(1, 11)}, 1)) - 1
    truth, predicted, confidence = use.predict_block(model, subject, block)
    print(f"\nOsoba {subject}, blok {block + 1} (sieć ogólna, bez dostrajania do tej osoby)")
    print(f"{'patrzył(a) na':>15} {'sieć zgadła':>15} {'pewność':>9}")
    for t, p, c in zip(truth, predicted, confidence):
        mark = "OK" if t == p else "błąd"
        print(f"{target_freq[t]:>12g} Hz {target_freq[p]:>12g} Hz {c:>8.0%}  {mark}")
    print(f"Trafione: {int((truth == predicted).sum())} z {len(truth)}")


def run_plots():
    """Pyta o zakres, metody i okna, rysuje wybrane wykresy i wypisuje zapisane pliki."""
    if not plots.CSV_PATH.is_file():
        print("Brak results/baselines.csv. Najpierw wybierz opcję przeliczania.")
        return
    df = plots.load_results()
    subjects_in_csv = sorted(df.subject.unique().tolist())

    if ask_choice("Usunąć stare wykresy z results/figures przed rysowaniem?",
                  {1: "tak", 2: "nie"}, 2) == "1":
        print(f"Usunięto starych wykresów: {plots.clear_figures()}")

    scope = ask_choice("Wykresy dla kogo?", {
        1: "wszystkie osoby (wykresy zbiorcze)",
        2: "pojedyncze osoby (podam ID)",
        3: "najlepsze i najgorsze osoby obok siebie (z celami i widmami FFT)",
        4: "osoby z największą różnicą między metodami obok siebie",
        5: "widmo FFT osoby dla wybranego celu",
        7: "trafność każdej osoby dla całej puli oraz podział bloków",
        6: "trafność każdego celu (po wszystkich osobach)",
        8: "sieci neuronowe obok FBCCA i eTRCA",
    }, 1)
    saved_paths = []

    if scope == "8":
        saved_paths += plot_network_results(df)
    elif scope == "5":
        subject = ask_single("ID osoby:", subjects_in_csv)
        target = int(ask_choice("Który cel?", {t: f"cel {t} ({target_freq[t]} Hz)" for t in range(12)}, 0))
        saved_paths.append(plots.plot_target_spectrum(subject, target, ensure_dataset()))
    elif scope == "6":
        methods = ask_multiple("Które metody (bez kalibracji)?", ["CCA", "FBCCA"])
        window = float(ask_choice("Które okno [s]?", {w: f"{w} s" for w in plots.WINDOWS}, 1.0))
        target_df = plots.load_target_accuracy(window, methods)
        if target_df is None:
            print("Liczę trafność celów dla wszystkich osób (jednorazowo, wynik zapisze się w CSV)...")
            target_df = plots.compute_target_accuracy(list_subjects(), window, methods)
        else:
            print("Używam policzonych wcześniej wyników z results/target_accuracy.csv.")
        saved_paths.append(plots.plot_target_accuracy(target_df, methods, window))
    else:
        methods_in_csv = [m for m in plots.METHODS if m in set(df.method)]
        methods = ask_multiple("Które metody na wykresach?", methods_in_csv)
        windows = ask_multiple("Które okna [s]?", sorted(df.window.unique().tolist()))
        k = int(ask_choice("Ile bloków kalibracji porównać?",
                           {b: f"{b} bloków" for b in CALIBRATION_BLOCKS}, 4))
        reference_window = 1.0 if 1.0 in windows else windows[-1]

        df = df[df.window.isin(windows)]
        if scope == "7":
            saved_paths.append(plots.plot_block_split(k))
            for window in windows:
                saved_paths.append(plots.plot_subject_pool(df, methods, window, k))
        elif scope == "1":
            kinds = ask_multiple("Które wykresy?", ["accuracy", "itr", "calibration", "distribution"])
            if "accuracy" in kinds:
                saved_paths.append(plots.plot_window_curve(df, "accuracy", methods, k))
            if "itr" in kinds:
                saved_paths.append(plots.plot_window_curve(df, "itr", methods, k))
            if "calibration" in kinds:
                saved_paths.append(plots.plot_calibration(df, methods, reference_window))
            if "distribution" in kinds:
                saved_paths.append(plots.plot_distribution(df, methods, reference_window, k))
        elif scope == "2":
            for subject in ask_multiple("ID osób:", subjects_in_csv):
                saved_paths.append(plots.plot_subject(df, subject, methods, windows, k))
        elif scope == "3":
            n = int(ask_choice("Ile osób w każdej grupie?", {3: "3", 4: "4", 5: "5"}, 3))
            groups, base = plots.find_extremes(df, reference_window, k, n)
            all_ids = [subject for ids in groups.values() for subject in ids]
            print("Wczytuję próby wybranych osób z dataset.npz...")
            trials = plots.load_subject_trials(ensure_dataset(), all_ids)
            targets = {
                subject: plots.find_best_worst_targets(subject, reference_window)
                for subject in all_ids
            }
            titles = {"best": "Najlepsze osoby", "worst": "Najgorsze osoby"}
            spectra_titles = {"best": "Widma najlepszych osób", "worst": "Widma najgorszych osób"}
            subtitle = f"ranking wg {base} (okno {reference_window} s), kalibracja: {k} bloków"
            spectra_subtitle = (f"cele wybrane wg FBCCA (okno {reference_window} s, obie opaski razem); "
                                "amplituda uśredniona z bloków i 8 kanałów")
            for group, ids in groups.items():
                print(f"  {titles[group]}: {', '.join(ids)}")
                for subject in ids:
                    print(
                        f"    {subject}: najlepszy cel {targets[subject]['best']} "
                        f"(trafność {targets[subject]['accuracy'][targets[subject]['best']]:.0%}), "
                        f"najgorszy cel {targets[subject]['worst']} "
                        f"(trafność {targets[subject]['accuracy'][targets[subject]['worst']]:.0%})"
                    )
                saved_paths.append(plots.plot_subject_group(
                    df, ids, methods, windows, k, f"{group}_subjects",
                    titles[group], subtitle, targets))
                saved_paths.append(plots.plot_group_spectra(
                    trials, ids, targets, f"{group}_spectra",
                    spectra_titles[group], spectra_subtitle))
        else:
            if len(methods) < 2:
                print("Do porównania potrzebne są co najmniej 2 metody.")
                return
            n = int(ask_choice("Ile osób pokazać?", {3: "3", 4: "4", 5: "5", 6: "6", 8: "8"}, 6))
            saved_paths.append(plots.plot_largest_differences(df, methods, reference_window, k, n))

    print("\nZapisane wykresy:")
    for path in saved_paths:
        print(f"  {path}")


def run_training():
    """Pyta o zakres i uruchamia trening sieci (src/train.py)."""
    window = ask_choice("Które okno [s]?", {w: f"{w} s" for w in plots.WINDOWS}, 1.0)
    network = ask_choice("Którą sieć?", {1: "obie", 2: "SSVEPNet", 3: "EEGNet"}, 1)
    scope = ask_choice("Ile trenować?", {
        1: "krótka próba: opaska mokra, 1 grupa z 5 (sprawdza, czy wszystko działa)",
        2: "całość: obie opaski, 5 grup (długo)",
    }, 1)
    arguments = ["--window", window, "--models",
                 *{"1": ["ssvepnet", "eegnet"], "2": ["ssvepnet"], "3": ["eegnet"]}[network]]
    if scope == "1":
        arguments += ["--headbands", "mokra", "--folds", "0", "--output", "results/network_proba.csv"]
    if sys.platform == "darwin":  # Mac nie zaśnie, dopóki trwa trening
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    from src import train  # import tutaj, żeby reszta menu działała bez torch
    train.main(arguments)


def main():
    has_results = plots.CSV_PATH.is_file()
    options = {1: "przeliczyć dane (metody odniesienia -> results/baselines.csv)",
             2: "narysować wykresy z istniejących wyników",
             3: "przeliczyć, a potem narysować wykresy",
               4: "trenować sieć neuronową",
               5: "użyć wytrenowanej sieci"}
    choice = ask_choice("Co chcesz zrobić?", options, 2 if has_results else 3)
    if choice in ("1", "3"):
        run_evaluation()
    if choice in ("2", "3"):
        run_plots()
    if choice == "4":
        run_training()
    if choice == "5":
        run_network()


if __name__ == "__main__":
    main()
