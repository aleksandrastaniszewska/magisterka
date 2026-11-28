# Uruchom: python main.py  (program zapyta, co chcesz zrobić)
from pathlib import Path

import numpy as np

from src import plots
from src.config import mat_files_filtered, path_filtered, target_freq
from src.dataset import build_dataset
from src.evaluate import CALIBRATION_BLOCKS, evaluate_baselines
from src.preprocessing import read_file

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
    read_file(path_filtered, mat_files_filtered)
    build_dataset(mat_files_filtered)
    return DATASET_PATH


def list_subjects():
    ensure_dataset()
    with np.load(DATASET_PATH) as d:
        return sorted(np.unique(d["subject"]).tolist())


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
        already_done = df.groupby("subject").apply(
            lambda group: set(methods) <= set(group.method) and set(windows) <= set(group.window),
            include_groups=False,
        )
        to_compute = [subject for subject in subjects if not already_done.get(subject, False)]
    else:
        to_compute = subjects
    if not to_compute:
        print("Wszystkie wybrane wyniki już są w CSV, pomijam liczenie.")
        return
    print(f"Liczę: {len(to_compute)} z {len(subjects)} wybranych osób.")
    evaluate_baselines(str(DATASET_PATH), windows=windows, subjects=to_compute, methods=methods)


def run_plots():
    """Pyta o zakres, metody i okna, rysuje wybrane wykresy i wypisuje zapisane pliki."""
    if not plots.CSV_PATH.is_file():
        print("Brak results/baselines.csv. Najpierw wybierz opcję przeliczania.")
        return
    df = plots.load_results()
    subjects_in_csv = sorted(df.subject.unique().tolist())

    if ask_choice("Usunąć stare wykresy z results/figures przed rysowaniem?",
                  {1: "tak", 2: "nie"}, 1) == "1":
        print(f"Usunięto starych wykresów: {plots.clear_figures()}")

    scope = ask_choice("Wykresy dla kogo?", {
        1: "wszystkie osoby (wykresy zbiorcze)",
        2: "pojedyncze osoby (podam ID)",
        3: "najlepsze i najgorsze osoby obok siebie (z celami i widmami FFT)",
        4: "osoby z największą różnicą między metodami obok siebie",
        5: "widmo FFT osoby dla wybranego celu",
        6: "trafność każdego celu (po wszystkich osobach)",
    }, 1)
    saved_paths = []

    if scope == "5":
        subject = ask_single("ID osoby:", subjects_in_csv)
        target = int(ask_choice("Który cel?", {t: f"cel {t} ({target_freq[t]} Hz)" for t in range(12)}, 0))
        saved_paths.append(plots.plot_target_spectrum(subject, target, ensure_dataset()))
    elif scope == "6":
        methods = ask_multiple("Które metody (bez kalibracji)?", ["CCA", "FBCCA"])
        window = float(ask_choice("Które okno [s]?", {w: f"{w} s" for w in plots.WINDOWS}, 1.0))
        target_df = plots.load_target_accuracy(window, methods)
        if target_df is None:
            print("Liczę trafność celów dla wszystkich osób (jednorazowo, wynik zapisze się w CSV)...")
            target_df = plots.compute_target_accuracy(ensure_dataset(), window, methods)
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

        if scope == "1":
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
                subject: plots.find_best_worst_targets(trials, subject, reference_window)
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


def main():
    has_results = plots.CSV_PATH.is_file()
    options = {1: "przeliczyć dane (metody odniesienia -> results/baselines.csv)",
             2: "narysować wykresy z istniejących wyników",
             3: "przeliczyć, a potem narysować wykresy"}
    choice = ask_choice("Co chcesz zrobić?", options, 2 if has_results else 3)
    if choice in ("1", "3"):
        run_evaluation()
    if choice in ("2", "3"):
        run_plots()


if __name__ == "__main__":
    main()
