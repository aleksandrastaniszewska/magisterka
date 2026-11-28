# ==============================================================================
# WYKRESY WYNIKÓW METOD ODNIESIENIA
# Czyta results/baselines.csv (pandas) i zapisuje PNG do results/figures/.
# Kolumny CSV: subject, headband (sucha/mokra), window, method, n_calib, accuracy, itr.
# ==============================================================================
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # rysujemy tylko do plików, bez okien (szybciej, mniej pamięci)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from scipy.stats import spearmanr

from .cca import cca_scores
from .config import current_dir, target_freq
from .config import fs as FS
from .config import n_harmonics as N_HARMONICS
from .fbcca import fbcca_scores

# ==============================================================================
# 1. USTAWIENIA I STYL
# ==============================================================================
CSV_PATH = Path(current_dir) / "results" / "baselines.csv"
FIGURES_DIR = Path(current_dir) / "results" / "figures"
TARGET_CSV_PATH = Path(current_dir) / "results" / "target_accuracy.csv"

METHODS = ("CCA", "FBCCA", "TRCA", "eTRCA")
WINDOWS = (0.25, 0.5, 1.0, 1.5, 2.0)
HEADBANDS = ("mokra", "sucha")
CHANCE = 1 / 12  # poziom losowy dla 12 celów

# Odcienie niebieskie = metody bez kalibracji, zielone = z kalibracją.
# Jasny i ciemny odcień w każdej parze, więc metody da się odróżnić także w czerni i bieli.
COLORS = {"CCA": "#A6CEE3", "FBCCA": "#1F78B4", "TRCA": "#B2DF8A", "eTRCA": "#33A02C"}
MARKERS = {"CCA": "o", "FBCCA": "s", "TRCA": "^", "eTRCA": "D"}
LABELS = {"CCA": "CCA (bez kalibracji)", "FBCCA": "FBCCA (bez kalibracji)",
          "TRCA": "TRCA (z kalibracją)", "eTRCA": "eTRCA (z kalibracją)"}
YLABELS = {"accuracy": "Trafność", "itr": "ITR [bit/min]"}
CHANCE_LABEL = "poziom losowy (8,3%)"
HEADBAND_COLORS = {"mokra": "#6A3D9A", "sucha": "#E08214"}  # widma: inne kolory niż metody

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10, "axes.labelcolor": "#222222", "axes.edgecolor": "#555555",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": "#E4E4E4", "grid.linewidth": 0.8,
    "xtick.color": "#444444", "ytick.color": "#444444",
    "legend.frameon": False, "legend.fontsize": 9,
    "savefig.dpi": 200,
})

# ==============================================================================
# 2. FUNKCJE POMOCNICZE
# ==============================================================================
def load_results():
    """Wczytuje wyniki metod odniesienia z CSV."""
    return pd.read_csv(CSV_PATH)

def clear_figures():
    """Usuwa stare wykresy (PNG) z katalogu wykresów, zwraca liczbę usuniętych plików."""
    if not FIGURES_DIR.is_dir():
        return 0
    old_files = list(FIGURES_DIR.glob("*.png"))
    for path in old_files:
        path.unlink()
    return len(old_files)

def _legend_handles(methods, kind):
    """Elementy legendy: metody (słupki albo linie) i poziom losowy."""
    if kind == "bar":
        handles = [Patch(facecolor=COLORS[m], label=LABELS[m]) for m in methods]
    else:
        handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=LABELS[m]) for m in methods]
    handles.append(Line2D([], [], color="#777777", ls="--", lw=1, label=CHANCE_LABEL))
    return handles

def _title(fig, title, subtitle=None):
    """Tytuł i podtytuł przy lewej krawędzi; odstępy liczone w calach, więc nie nachodzą na siebie."""
    height = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / height, title, ha="left", va="top", fontsize=13, fontweight="bold")
    if subtitle:
        fig.text(0.01, 1 - 0.50 / height, subtitle, ha="left", va="top", fontsize=9.5, color="#555555")

def _finish(fig, name, title, methods, kind="bar", subtitle=None, chance=True):
    """Tytuł, wspólna legenda pod wykresem i zapis do PNG (zwalnia pamięć)."""
    _title(fig, title, subtitle)
    handles = _legend_handles(methods, kind)
    if not chance:
        handles = handles[:-1]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles))
    fig.tight_layout(rect=(0, 0.07, 1, 1 - 0.9 / fig.get_figheight()))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path



def _headband_panels(ylabel):
    """Dwa panele obok siebie: opaska mokra i sucha."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, headband in zip(axes, HEADBANDS):
        ax.set_title(f"Opaska {headband}")
    axes[0].set_ylabel(ylabel)
    return fig, axes

def _style_accuracy_axis(ax, metric="accuracy"):
    """Oś Y w procentach (dla trafności) i linia poziomu losowego."""
    if metric == "accuracy":
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.axhline(CHANCE, color="#777777", ls="--", lw=1, zorder=4)

def _draw_bars(ax, values, categories, methods):
    """Słupki pogrupowane: dla każdej kategorii jeden słupek na metodę. values[metoda] = lista."""
    width = 0.8 / len(methods)
    x = np.arange(len(categories))
    for i, method in enumerate(methods):
        offset = (i - (len(methods) - 1) / 2) * width
        ax.bar(x + offset, values[method], width * 0.92, color=COLORS[method],
               edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    _style_accuracy_axis(ax)

def _subject_values(df, subject, headband, methods, windows, k):
    """Trafność jednej osoby na jednej opasce: values[metoda] = lista po oknach."""
    d = df[(df.subject == subject) & (df.headband == headband) & (df.n_calib == k)]
    return {m: [d[(d.method == m) & (d.window == w)]["accuracy"].mean() for w in windows]
            for m in methods}

# ==============================================================================
# 3. WYKRESY ZBIORCZE (WSZYSTKIE OSOBY)
# ==============================================================================
def plot_window_curve(df, metric, methods, k):
    """Średnia (± błąd standardowy) trafności albo ITR w zależności od długości okna."""
    fig, axes = _headband_panels(YLABELS[metric])
    for ax, headband in zip(axes, HEADBANDS):
        for method in methods:
            d = df[(df.headband == headband) & (df.method == method) & (df.n_calib == k)]
            g = d.groupby("window")[metric].agg(["mean", "sem"])
            ax.plot(g.index, g["mean"], color=COLORS[method], marker=MARKERS[method], lw=2, zorder=3)
            ax.fill_between(g.index, g["mean"] - g["sem"], g["mean"] + g["sem"],
                            color=COLORS[method], alpha=0.18, lw=0)
        _style_accuracy_axis(ax, metric)
        ax.set_xlabel("Długość okna [s]")
    title = f"{YLABELS[metric]} w zależności od długości okna"
    return _finish(fig, f"window_{metric}", title, methods, "line",
                   f"średnia po osobach ± błąd standardowy; kalibracja: {k} bloków",
                   chance=(metric == "accuracy"))

def plot_calibration(df, methods, window):
    """Trafność w zależności od liczby bloków kalibracji."""
    fig, axes = _headband_panels(YLABELS["accuracy"])
    for ax, headband in zip(axes, HEADBANDS):
        for method in methods:
            d = df[(df.headband == headband) & (df.method == method)
                   & (df.window == window) & (df.n_calib > 0)]
            g = d.groupby("n_calib")["accuracy"].agg(["mean", "sem"])
            ax.plot(g.index, g["mean"], color=COLORS[method], marker=MARKERS[method], lw=2, zorder=3)
            ax.fill_between(g.index, g["mean"] - g["sem"], g["mean"] + g["sem"],
                            color=COLORS[method], alpha=0.18, lw=0)
        _style_accuracy_axis(ax)
        ax.set_xticks(sorted(df[df.n_calib > 0].n_calib.unique()))
        ax.set_xlabel("Liczba bloków kalibracji")
    return _finish(fig, "calibration", "Trafność w zależności od liczby bloków kalibracji",
                   methods, "line", f"średnia po osobach ± błąd standardowy; okno {window} s")

def plot_distribution(df, methods, window, k):
    """Rozkład trafności między osobami: pudełka i pojedyncze osoby jako punkty."""
    fig, axes = _headband_panels(YLABELS["accuracy"])
    rng = np.random.default_rng(0)  # stałe losowanie, żeby punkty były w tych samych miejscach
    for ax, headband in zip(axes, HEADBANDS):
        data = [df[(df.headband == headband) & (df.method == m) & (df.window == window)
                   & (df.n_calib == k)]["accuracy"].to_numpy() for m in methods]
        boxes = ax.boxplot(data, positions=range(len(methods)), widths=0.55, patch_artist=True,
                           showfliers=False, medianprops=dict(color="#222222", lw=1.8))
        for patch, method in zip(boxes["boxes"], methods):
            patch.set(facecolor=COLORS[method], alpha=0.55, edgecolor="#444444")
        for i, values in enumerate(data):
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(values)), values, s=9,
                       color="#333333", alpha=0.35, zorder=4)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods)
        _style_accuracy_axis(ax)
    return _finish(fig, "distribution", "Rozkład trafności między osobami", methods, "bar",
                   f"okno {window} s, kalibracja: {k} bloków; każdy punkt to jedna osoba")

# ==============================================================================
# 4. WYKRESY DLA OSÓB
# ==============================================================================
def plot_subject(df, subject, methods, windows, k, prefix=""):
    """Słupki: trafność jednej osoby dla każdego okna i metody, osobno dla każdej opaski."""
    fig, axes = _headband_panels(YLABELS["accuracy"])
    for ax, headband in zip(axes, HEADBANDS):
        _draw_bars(ax, _subject_values(df, subject, headband, methods, windows, k), windows, methods)
        ax.set_xlabel("Długość okna [s]")
    return _finish(fig, f"{prefix}{subject}_bars", f"Osoba {subject}", methods, "bar",
                   f"kalibracja: {k} bloków")

def find_extremes(df, window, k, n=3):
    """n najlepszych i n najgorszych osób wg trafności metody bez kalibracji (FBCCA)."""
    d = df[(df.window == window) & (df.n_calib == k)]
    pivot = d.pivot_table(index="subject", columns="method", values="accuracy", aggfunc="mean")
    base = "FBCCA" if "FBCCA" in pivot else pivot.columns[0]
    groups = {"best": pivot[base].nlargest(n).index.tolist(),
              "worst": pivot[base].nsmallest(n).index.tolist()}
    return groups, base

def _target_text(target, accuracy=None):
    """Opis celu do podpisów: numer (od 0), częstotliwość i opcjonalnie trafność."""
    text = f"cel {target} ({target_freq[target]} Hz)".replace(".", ",")
    return text if accuracy is None else f"{text}, trafność {accuracy:.0%}"


def plot_subject_group(df, subjects, methods, windows, k, name, title, subtitle, targets=None):
    """Kilka osób obok siebie: w kolumnach osoby, w wierszach opaski, na osi X okna.

    targets (opcjonalnie): wynik find_best_worst_targets dla każdej osoby; dopisuje pod nazwą
    osoby jej najlepszy i najgorszy cel.
    """
    fig, axes = plt.subplots(2, len(subjects), figsize=(max(11, 3.7 * len(subjects)), 7.4),
                             sharex=True, sharey=True, squeeze=False)
    for col, subject in enumerate(subjects):
        axes[0, col].set_title(subject, pad=30 if targets else 6)
        if targets:
            info = (f"najlepszy: {_target_text(targets[subject]['best'])}\n"
                    f"najgorszy: {_target_text(targets[subject]['worst'])}")
            axes[0, col].text(0, 1.02, info, transform=axes[0, col].transAxes, fontsize=8.5,
                              color="#444444", va="bottom")
        for row, headband in enumerate(HEADBANDS):
            _draw_bars(axes[row, col], _subject_values(df, subject, headband, methods, windows, k),
                       windows, methods)
    for row, headband in enumerate(HEADBANDS):
        axes[row, 0].set_ylabel(f"Opaska {headband}\nTrafność")
    for ax in axes[-1]:
        ax.set_xlabel("Długość okna [s]")
    return _finish(fig, name, title, methods, "bar", subtitle)

def plot_largest_differences(df, methods, window, k, n=6):
    """Obok siebie osoby z największą rozpiętością trafności między metodami (max - min)."""
    d = df[(df.window == window) & (df.n_calib == k) & (df.method.isin(methods))]
    pivot = d.pivot_table(index="subject", columns="method", values="accuracy", aggfunc="mean")
    spread = (pivot.max(axis=1) - pivot.min(axis=1)).nlargest(n)  # najlepsza minus najgorsza metoda
    fig, axes = plt.subplots(1, len(spread), figsize=(max(11, 2.9 * len(spread)), 4.8),
                             sharey=True, squeeze=False)
    for ax, (subject, gap) in zip(axes[0], spread.items()):
        values = {m: [d[(d.subject == subject) & (d.headband == h) & (d.method == m)]["accuracy"].mean()
                      for h in HEADBANDS] for m in methods}
        _draw_bars(ax, values, HEADBANDS, methods)
        ax.set_title(f"{subject}  (różnica {gap:.0%})")
    axes[0, 0].set_ylabel(YLABELS["accuracy"])
    return _finish(fig, "largest_differences", "Osoby z największą różnicą między metodami",
                   methods, "bar", f"okno {window} s, kalibracja: {k} bloków; różnica = najlepsza minus najgorsza metoda")

# ==============================================================================
# 5. WIDMO FFT DLA CELU
# ==============================================================================
def plot_target_spectrum(subject, target, dataset_path, fs=FS):
    """Widmo FFT jednej osoby dla jednego celu: amplitudy z bloków uśrednione, osobno dla opasek."""
    with np.load(dataset_path) as data:
        chosen = (data["subject"] == subject) & (data["y"] == target)
        X, headband = data["X"][chosen], data["headband"][chosen]  # (bloki, kanały, próbki)
    stim = target_freq[target]
    n_fft = 2000  # dopełnienie zerami: gęstsza siatka (0,125 Hz), pik leży bliżej częstotliwości bodźca
    freqs = np.fft.rfftfreq(n_fft, 1 / fs)
    keep = (freqs >= 8) & (freqs <= 31)  # pokazujemy okolice bodźców i 2. harmonicznych
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (headband_id, name) in zip(axes, ((1, "mokra"), (0, "sucha"))):
        # FFT osobno dla każdej próby i kanału, dopiero potem uśredniamy amplitudy
        # (uśrednienie samych sygnałów skasowałoby odpowiedź, bo fazy bloków są różne)
        amplitude = np.abs(np.fft.rfft(X[headband == headband_id], n=n_fft, axis=-1)).mean(axis=(0, 1))
        ax.plot(freqs[keep], amplitude[keep], color="#1F78B4", lw=1.6)
        ax.axvline(stim, color="#C0392B", ls="--", lw=1.2)
        ax.axvline(2 * stim, color="#E69F00", ls=":", lw=1.4)
        ax.set_title(f"Opaska {name}")
        ax.set_xlabel("Częstotliwość [Hz]")
        ax.set_ylabel("Amplituda")
    handles = [Line2D([], [], color="#C0392B", ls="--", label=f"bodziec {stim} Hz"),
               Line2D([], [], color="#E69F00", ls=":", label=f"2. harmoniczna {2 * stim} Hz")]
    _title(fig, f"Widmo FFT: {subject}, cel {target}",
           f"średnia amplituda z {len(X) // 2} bloków i 8 kanałów")
    fig.legend(handles=handles, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1 - 0.9 / fig.get_figheight()))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{subject}_target{target}_spectrum.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ==============================================================================
# 6. NAJLEPSZY I NAJGORSZY CEL OSOBY ORAZ WIDMA GRUP OSÓB
# ==============================================================================
def load_subject_trials(dataset_path, subjects):
    """Wczytuje z dataset.npz tylko próby wskazanych osób (cały zbiór jest od razu zwalniany)."""
    with np.load(dataset_path) as data:
        selected = np.isin(data["subject"], subjects)
        return {key: data[key][selected] for key in ("X", "y", "subject", "headband")}


def find_best_worst_targets(trials, subject, window, fs=FS):
    """Najlepszy i najgorszy cel osoby wg FBCCA (obie opaski razem, 20 prób na cel).

    Cele porządkujemy po trafności, a remisy rozstrzygamy marginesem:
    średni wynik właściwego celu minus najlepszy wynik pozostałych celów.
    """
    chosen = trials["subject"] == subject
    X, y = trials["X"][chosen], trials["y"][chosen]
    scores = fbcca_scores(X, target_freq, fs, N_HARMONICS, n_samples=int(round(window * fs)))
    rows = np.arange(len(y))
    correct = scores.argmax(axis=1) == y
    own = scores[rows, y]
    others = scores.copy()
    others[rows, y] = -np.inf
    margin_per_trial = own - others.max(axis=1)
    accuracy = np.array([correct[y == t].mean() for t in range(len(target_freq))])
    margin = np.array([margin_per_trial[y == t].mean() for t in range(len(target_freq))])
    order = np.lexsort((margin, accuracy))
    return {"best": int(order[-1]), "worst": int(order[0]), "accuracy": accuracy}


def plot_group_spectra(trials, subjects, targets, name, title, subtitle, fs=FS):
    """Widma FFT obok siebie: kolumny to osoby, wiersze to najlepszy i najgorszy cel osoby.

    W każdym polu obie opaski na jednym wykresie; amplituda jest podzielona przez medianę z pasma,
    więc 1 to poziom tła, a pik widać jako wartość wyraźnie powyżej 1.
    """
    n_fft = 2000
    freqs = np.fft.rfftfreq(n_fft, 1 / fs)
    keep = (freqs >= 8) & (freqs <= 31)
    rows = (("best", "Najlepszy cel"), ("worst", "Najgorszy cel"))
    fig, axes = plt.subplots(2, len(subjects), figsize=(max(11, 3.7 * len(subjects)), 7),
                             sharex=True, squeeze=False)
    for col, subject in enumerate(subjects):
        axes[0, col].set_title(subject, pad=22)
        for row, (key, row_label) in enumerate(rows):
            ax, target = axes[row, col], targets[subject][key]
            stim = target_freq[target]
            for headband_id, headband in ((1, "mokra"), (0, "sucha")):
                chosen = ((trials["subject"] == subject) & (trials["y"] == target)
                          & (trials["headband"] == headband_id))
                amplitude = np.abs(np.fft.rfft(trials["X"][chosen], n=n_fft, axis=-1)).mean(axis=(0, 1))
                ax.plot(freqs[keep], amplitude[keep] / np.median(amplitude[keep]),
                        color=HEADBAND_COLORS[headband], lw=1.5)
            ax.axvline(stim, color="#444444", ls="--", lw=1.1)
            ax.axvline(2 * stim, color="#888888", ls=":", lw=1.3)
            ax.text(0, 1.02, _target_text(target, targets[subject]["accuracy"][target]),
                    transform=ax.transAxes, fontsize=8.5, va="bottom", color="#444444")
            if col == 0:
                ax.set_ylabel(f"{row_label}\namplituda względna")
            if row == 1:
                ax.set_xlabel("Częstotliwość [Hz]")
    handles = [Line2D([], [], color=HEADBAND_COLORS["mokra"], label="opaska mokra"),
               Line2D([], [], color=HEADBAND_COLORS["sucha"], label="opaska sucha"),
               Line2D([], [], color="#444444", ls="--", label="częstotliwość bodźca"),
               Line2D([], [], color="#888888", ls=":", label="2. harmoniczna")]
    _title(fig, title, subtitle)
    fig.legend(handles=handles, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.07, 1, 1 - 0.9 / fig.get_figheight()))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ==============================================================================
# 7. TRAFNOŚĆ KAŻDEGO CELU (WSZYSTKIE OSOBY)
# ==============================================================================
def compute_target_accuracy(dataset_path, window, methods, fs=FS):
    """Trafność każdego celu dla każdej osoby i opaski (metody bez kalibracji: CCA, FBCCA).

    Wynik dopisuje do results/target_accuracy.csv, więc kolejne rysowanie nie liczy niczego od nowa.
    """
    n_samples = int(round(window * fs))
    with np.load(dataset_path) as data:
        X, y, subject, headband = data["X"], data["y"], data["subject"], data["headband"]
    subjects = sorted(np.unique(subject).tolist())
    rows = []
    for index, subject_id in enumerate(subjects, start=1):
        print(f"Postęp: [{index}/{len(subjects)}] {subject_id}", flush=True)
        for headband_id, headband_name in ((1, "mokra"), (0, "sucha")):
            chosen = (subject == subject_id) & (headband == headband_id)
            trials, labels = X[chosen], y[chosen]
            for method in methods:
                if method == "CCA":
                    scores = cca_scores(trials[..., :n_samples], target_freq, fs, N_HARMONICS)
                else:
                    scores = fbcca_scores(trials, target_freq, fs, N_HARMONICS, n_samples=n_samples)
                correct = scores.argmax(axis=1) == labels
                for target in range(len(target_freq)):
                    rows.append({"subject": subject_id, "headband": headband_name, "window": window,
                                 "method": method, "target": target,
                                 "accuracy": float(correct[labels == target].mean())})
    result = pd.DataFrame(rows)
    if TARGET_CSV_PATH.is_file():
        result = pd.concat([pd.read_csv(TARGET_CSV_PATH), result])
    result = result.drop_duplicates(["subject", "headband", "window", "method", "target"], keep="last")
    TARGET_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(TARGET_CSV_PATH, index=False)
    return result


def load_target_accuracy(window, methods):
    """Wczytuje policzone wcześniej trafności celów; None, jeśli brakuje okna lub metody."""
    if not TARGET_CSV_PATH.is_file():
        return None
    df = pd.read_csv(TARGET_CSV_PATH)
    available = set(df[df.window == window].method)
    return df if set(methods) <= available else None


def plot_target_accuracy(df, methods, window):
    """Trafność każdego celu (średnia po osobach ± błąd standardowy), cele od najniższej częstotliwości."""
    order = sorted(target_freq, key=target_freq.get)
    freqs = [target_freq[t] for t in order]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    width = 0.8 / len(methods)
    for ax, headband in zip(axes, HEADBANDS):
        correlations = []
        for i, method in enumerate(methods):
            d = df[(df.window == window) & (df.headband == headband) & (df.method == method)]
            per_subject = d.pivot_table(index="subject", columns="target", values="accuracy")[order]
            mean, sem = per_subject.mean(), per_subject.sem()
            offset = (i - (len(methods) - 1) / 2) * width
            ax.bar(np.arange(len(order)) + offset, mean, width * 0.92, yerr=sem, capsize=2,
                   color=COLORS[method], edgecolor="white", ecolor="#555555",
                   error_kw={"lw": 0.8}, zorder=3)
            rho, p_value = spearmanr(freqs, mean)
            p_text = "p < 0,001" if p_value < 0.001 else f"p = {p_value:.3f}".replace(".", ",")
            correlations.append(f"{method} {rho:+.2f} ({p_text})".replace(".", ","))
            print(f"{headband}, {method}: Spearman rho = {rho:+.2f}, p = {p_value:.3f}")
        ax.set_title(f"Opaska {headband}", pad=18)
        ax.text(0, 1.02, "korelacja Spearmana z częstotliwością: " + "; ".join(correlations),
                transform=ax.transAxes, fontsize=8, color="#444444", va="bottom")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f"{target_freq[t]:g}\n(cel {t})".replace(".", ",") for t in order], fontsize=7.5)
        ax.set_xlabel("Częstotliwość bodźca [Hz]")
        _style_accuracy_axis(ax)
    axes[0].set_ylabel(YLABELS["accuracy"])
    return _finish(fig, "target_accuracy", "Trafność w zależności od celu (częstotliwości bodźca)",
                   methods, "bar", f"średnia po wszystkich osobach ± błąd standardowy; okno {window} s")
