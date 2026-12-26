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
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter
from scipy.stats import spearmanr

from .cca import cca_scores
from .config import ONSET, WINDOWS, current_dir, target_freq
from .config import fs as FS
from .config import n_harmonics as N_HARMONICS
from .fbcca import fbcca_window_scores
from .preprocessing import filter_window, load_raw_subject

# ==============================================================================
# 1. USTAWIENIA I STYL
# ==============================================================================
CSV_PATH = Path(current_dir) / "results" / "baselines.csv"
FIGURES_DIR = Path(current_dir) / "results" / "figures"
TARGET_CSV_PATH = Path(current_dir) / "results" / "target_accuracy.csv"

METHODS = ("CCA", "FBCCA", "TRCA", "eTRCA")
HEADBANDS = ("mokra", "sucha")
CHANCE = 1 / 12  # poziom losowy dla 12 celów

# Odcienie niebieskie = metody bez kalibracji, zielone = z kalibracją.
# Jasny i ciemny odcień w każdej parze, więc metody da się odróżnić także w czerni i bieli.
COLORS = {"CCA": "#519CED", "FBCCA": "#0F4A96", "TRCA": "#4DB05B", "eTRCA": "#00591A"}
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
    df = pd.read_csv(CSV_PATH)
    return df[df.window.isin(WINDOWS)].copy()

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

def _number(value):
    """Liczba z przecinkiem dziesiętnym, np. 0.5 -> 0,5."""
    return f"{value:g}".replace(".", ",")

def _blocks(k):
    """Poprawna odmiana: 4 bloki, 6 bloków."""
    return f"{k} {'bloki' if k in (2, 3, 4) else 'bloków'}"

def _title(fig, title, subtitle=None):
    """Tytuł i podtytuł przy lewej krawędzi; odstępy liczone w calach, więc nie nachodzą na siebie."""
    height = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / height, title, ha="left", va="top", fontsize=13, fontweight="bold")
    if subtitle:
        fig.text(0.01, 1 - 0.42 / height, subtitle, ha="left", va="top", fontsize=9.5, color="#555555")

def _finish(fig, name, title, methods, kind="bar", subtitle=None, chance=True):
    """Tytuł, wspólna legenda pod wykresem i zapis do PNG (zwalnia pamięć)."""
    _title(fig, title, subtitle)
    handles = _legend_handles(methods, kind)
    if not chance:
        handles = handles[:-1]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles))
    fig.tight_layout(rect=(0, 0.07, 1, 1 - 0.7 / fig.get_figheight()))
    return _save_summary(fig, name)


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
        ax.set_ylim(0, 1.03)  # zapas, żeby punkty przy 100% nie były ucięte
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.axhline(CHANCE, color="#777777", ls="--", lw=1, zorder=4)

def _draw_lines(ax, df, x_column, metric, methods):
    """Średnia ± błąd standardowy dla każdej metody, z podpisem metody i wartości na końcu linii."""
    ends = {}
    for method in methods:
        g = df[df.method == method].groupby(x_column)[metric].agg(["mean", "sem"])
        if g.empty:
            continue
        ax.fill_between(g.index, g["mean"] - g["sem"], g["mean"] + g["sem"],
                        color=COLORS[method], alpha=0.12, lw=0)
        ax.plot(g.index, g["mean"], color=COLORS[method], marker=MARKERS[method], lw=2,
                ms=6.5, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        ends[method] = (g.index[-1], g["mean"].iloc[-1])
    ticks = sorted(df[x_column].unique())
    ax.set_xticks(ticks, [_number(t) for t in ticks])
    _style_accuracy_axis(ax, metric)
    if metric != "accuracy":
        ax.set_ylim(bottom=0)
    return ends

def _label_line_ends(ax, ends, metric):
    """Podpisy na prawo od linii, rozsunięte w pionie. Wywołać po ustaleniu zakresu osi Y."""
    gap = 0.062 * np.diff(ax.get_ylim())[0]
    ordered = sorted(ends.items(), key=lambda item: item[1][1])
    wanted = np.array([y for _, (_, y) in ordered])
    placed = wanted.copy()
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    placed += (wanted - placed).mean()  # rozsunięcie w obie strony, nie tylko w górę
    for (method, (x, y)), y_text in zip(ordered, placed):
        value = f"{100 * y:.0f}%" if metric == "accuracy" else f"{y:.0f}"
        ax.annotate(f"{method} {value}", xy=(x, y), xycoords="data",
                    xytext=(1.03, y_text), textcoords=ax.get_yaxis_transform(),
                    fontsize=9, color="#222222", va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=COLORS[method], lw=0.9, shrinkA=1, shrinkB=5))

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
    ends = []
    for ax, headband in zip(axes, HEADBANDS):
        ends.append(_draw_lines(ax, df[(df.headband == headband) & (df.n_calib == k)],
                                "window", metric, methods))
        ax.set_xlabel("Długość okna [s]")
    for ax, panel_ends in zip(axes, ends):
        _label_line_ends(ax, panel_ends, metric)
    title = f"{YLABELS[metric]} w zależności od długości okna"
    return _finish(fig, f"window_{metric}", title, methods, "line",
                   f"średnia po osobach ± błąd standardowy; TRCA i eTRCA: {_blocks(k)} kalibracji, "
                   f"walidacja krzyżowa po blokach",
                   chance=(metric == "accuracy"))

def plot_calibration(df, methods, window):
    """Trafność w zależności od liczby bloków kalibracji."""
    fig, axes = _headband_panels(YLABELS["accuracy"])
    for ax, headband in zip(axes, HEADBANDS):
        ends = _draw_lines(ax, df[(df.headband == headband) & (df.window == window) & (df.n_calib > 0)],
                           "n_calib", "accuracy", methods)
        _label_line_ends(ax, ends, "accuracy")
        ax.set_xlabel("Liczba bloków kalibracji")
    return _finish(fig, "calibration", "Trafność w zależności od liczby bloków kalibracji",
                   methods, "line", f"średnia po osobach ± błąd standardowy; okno {_number(window)} s; "
                   "walidacja krzyżowa po 10 blokach")

def plot_distribution(df, methods, window, k):
    """Rozkład trafności między osobami: pudełka i pojedyncze osoby jako punkty."""
    fig, axes = _headband_panels(YLABELS["accuracy"])
    rng = np.random.default_rng(0)  # stałe losowanie, żeby punkty były w tych samych miejscach
    for ax, headband in zip(axes, HEADBANDS):
        for i, method in enumerate(methods):
            values = df[(df.headband == headband) & (df.method == method) & (df.window == window)
                        & (df.n_calib == k)]["accuracy"].dropna().to_numpy()
            # punkty po lewej, pudełko po prawej: nic się nie zasłania
            ax.scatter(i - 0.2 + rng.uniform(-0.13, 0.13, len(values)), values, s=13,
                       color=COLORS[method], alpha=0.55, lw=0, zorder=3)
            ax.boxplot([values], positions=[i + 0.12], widths=0.2, patch_artist=True,
                       showfliers=False, manage_ticks=False,
                       boxprops=dict(facecolor="white", edgecolor=COLORS[method], lw=1.5),
                       medianprops=dict(color=COLORS[method], lw=3, solid_capstyle="butt"),
                       whiskerprops=dict(color=COLORS[method], lw=1.2), showcaps=False)
            ax.text(i + 0.26, np.median(values), f"{100 * np.median(values):.0f}%",
                    fontsize=9, fontweight="bold", color="#222222", va="center")
        ax.set_xticks(range(len(methods)), methods)
        ax.set_xlim(-0.5, len(methods) - 0.35)
        _style_accuracy_axis(ax)
    return _finish(fig, "distribution", "Rozkład trafności między osobami", methods, "bar",
                   f"okno {_number(window)} s; TRCA i eTRCA: {_blocks(k)} kalibracji; punkt = jedna osoba, "
                   "pudełko = środkowe 50% osób, liczba = mediana")

# ==============================================================================
# 4. WYKRESY DLA OSÓB
# ==============================================================================
def plot_subject(df, subject, methods, windows, k, prefix=""):
    """Słupki: trafność jednej osoby dla każdego okna i metody, osobno dla każdej opaski."""
    fig, axes = _headband_panels(YLABELS["accuracy"])
    for ax, headband in zip(axes, HEADBANDS):
        _draw_bars(ax, _subject_values(df, subject, headband, methods, windows, k),
                   [_number(w) for w in windows], methods)
        ax.set_xlabel("Długość okna [s]")
    return _finish(fig, f"{prefix}{subject}_bars", f"Osoba {subject}", methods, "bar",
                   f"kalibracja: {_blocks(k)}")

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
                       [_number(w) for w in windows], methods)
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
        ax.set_title(f"{subject}  (różnica {100 * gap:.0f} p.p.)")
    axes[0, 0].set_ylabel(YLABELS["accuracy"])
    return _finish(fig, "largest_differences", "Osoby z największą różnicą między metodami",
                   methods, "bar", f"okno {_number(window)} s, kalibracja: {_blocks(k)}; różnica = najlepsza minus najgorsza metoda")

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


def find_best_worst_targets(subject, window, fs=FS):
    """Najlepszy i najgorszy cel osoby wg FBCCA (obie opaski razem, 20 prób na cel).

    Cele porządkujemy po trafności, a remisy rozstrzygamy marginesem:
    średni wynik właściwego celu minus najlepszy wynik pozostałych celów.
    """
    raw = load_raw_subject(subject)
    y = raw["y"]
    scores = fbcca_window_scores(filter_window(raw["X"], window), ONSET, target_freq, fs, N_HARMONICS)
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
def compute_target_accuracy(subjects, window, methods, fs=FS):
    """Trafność każdego celu dla każdej osoby i opaski (metody bez kalibracji: CCA, FBCCA).

    Wynik dopisuje do results/target_accuracy.csv, więc kolejne rysowanie nie liczy niczego od nowa.
    """
    rows = []
    for index, subject_id in enumerate(subjects, start=1):
        print(f"Postęp: [{index}/{len(subjects)}] {subject_id}", flush=True)
        raw = load_raw_subject(subject_id)
        epochs = filter_window(raw["X"], window)
        for headband_id, headband_name in ((1, "mokra"), (0, "sucha")):
            chosen = raw["headband"] == headband_id
            trials, labels = epochs[chosen], raw["y"][chosen]
            for method in methods:
                if method == "CCA":
                    scores = cca_scores(trials[..., ONSET:], target_freq, fs, N_HARMONICS)
                else:
                    scores = fbcca_window_scores(trials, ONSET, target_freq, fs, N_HARMONICS)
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
                   methods, "bar", f"średnia po wszystkich osobach ± błąd standardowy; okno {_number(window)} s")


def plot_subject_pool(df, methods, window, k):
    """Mapa trafności osób: wiersze od najlepszej do najgorszej osoby (średnia ze wszystkich kolumn)."""
    selected = df[(df.window == window) & (df.n_calib == k) & df.method.isin(methods)]
    table = selected.pivot(index="subject", columns=["headband", "method"], values="accuracy")
    columns = pd.MultiIndex.from_product([HEADBANDS, methods])
    table = table.reindex(index=sorted(df.subject.unique()), columns=columns)
    order = table.mean(axis=1).sort_values(ascending=False, kind="stable").index
    table = table.loc[order]
    means = table.mean().to_numpy()
    n_panels = int(np.ceil(len(table) / 34))
    panels = np.array_split(np.arange(len(table)), n_panels)
    rows = len(panels[0])
    # odstęp między opaskami w osi X, a nie linia narysowana na komórkach
    n = len(methods)
    x = np.array([j + (0.35 if j >= n else 0) for j in range(len(columns))])
    cmap = plt.get_cmap("Blues")
    fig, axes = plt.subplots(1, n_panels, squeeze=False,
                             figsize=(max(9, (1.1 + len(columns) * .5) * n_panels), 2.6 + .235 * (rows + 2)))
    for ax, positions in zip(axes.flat, panels):
        values = table.iloc[positions].to_numpy(dtype=float)
        ax.grid(False)
        ax.spines[:].set_visible(False)
        # pierwszy wiersz (y = -1.4) to średnia wszystkich osób, powtórzona w każdym panelu
        for y, line, weight in [(-1.4, means, "bold")] + [(i, v, "normal") for i, v in enumerate(values)]:
            for j, value in enumerate(line):
                missing = np.isnan(value)
                color = "#F2F2F2" if missing else cmap(0.9 * value)
                luminance = np.dot(to_rgb(color), (.2126, .7152, .0722))
                ax.add_patch(Rectangle((x[j] - .5, y - .5), 1, 1, facecolor=color,
                                       edgecolor="white", lw=0.8))
                ax.text(x[j], y, "–" if missing else f"{100 * value:.0f}", ha="center", va="center",
                        fontsize=8.5, fontweight=weight,
                        color="white" if luminance < .52 else "#102940")
        ax.set_xlim(-.5, x[-1] + .5)
        ax.set_ylim(rows - .5, -1.95)
        ax.set_yticks([-1.4, *range(len(positions))],
                      ["średnia", *(f"{p + 1}.  {table.index[p]}" for p in positions)], fontsize=8.5)
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.set_xticks(x, [m for _, m in columns], fontsize=8.5)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for h, headband in enumerate(HEADBANDS):
            ax.text(x[h * n:(h + 1) * n].mean(), 1 + .3 / (ax.get_position().height * fig.get_figheight()),
                    f"Opaska {headband}" if n > 1 else headband, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
    _title(fig, f"Trafność poszczególnych osób [%], okno {_number(window)} s",
           f"osoby od najlepszej do najgorszej wg średniej z kolumn; poziom losowy 8%\n"
           f"TRCA i eTRCA: {_blocks(k)} kalibracji, walidacja krzyżowa po blokach; CCA i FBCCA: wszystkie 120 prób")
    height = fig.get_figheight()
    fig.tight_layout(rect=(0, .55 / height, 1, 1 - .85 / height), w_pad=2.5)
    scale = fig.add_axes((.36, .36 / height, .28, .12 / height))
    scale.imshow(np.linspace(0, .9, 256)[None], cmap=cmap, vmin=0, vmax=1, aspect="auto", extent=(0, 100, 0, 1))
    scale.grid(False)
    scale.spines[:].set_visible(False)
    scale.set_yticks([])
    scale.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=8)
    scale.tick_params(length=0)
    return _save_summary(fig, f"trafnosc_osob_{window:g}s_k{k}")


def plot_network(network, baselines, window):
    """Sieci obok metod klasycznych, na tych samych osobach; bez kalibracji i z kalibracją."""
    groups = (("bez kalibracji", (("FBCCA", 0, baselines), ("DNN", 0, network), ("EEGNet", 0, network))),
              ("z kalibracją (4 bloki)", (("eTRCA", 4, baselines), ("DNN-FT", 4, network),
                                          ("EEGNet-FT", 4, network))))
    colors = ("#0F4A96", "#F47230", "#00B894")  # klasyczna, SSVEPNet, EEGNet
    short = {"DNN": "SSVEP\nNet", "DNN-FT": "SSVEP\nNet", "EEGNet-FT": "EEGNet"}
    fig, axes = _headband_panels(YLABELS["accuracy"])
    drawn = []
    for ax, headband in zip(axes, HEADBANDS):
        series = {}
        for _, members in groups:
            for method, k, source in members:
                d = source[(source.method == method) & (source.n_calib == k)
                           & (source.headband == headband) & (source.window == window)]
                if len(d):
                    series[method] = d.set_index("subject")["accuracy"]
        ax.set_title(f"Opaska {headband}")
        _style_accuracy_axis(ax)
        ax.set_xticks([1, 5], [label for label, _ in groups])
        ax.tick_params(axis="x", length=0, pad=30)
        ax.set_xlim(-0.8, 6.8)
        if not any(m in series for m in ("DNN", "EEGNet")):
            ax.text(.5, .5, "brak wyników sieci", transform=ax.transAxes, ha="center")
            continue
        common = sorted(set.intersection(*(set(values.index) for values in series.values())))
        drawn.append(f"{headband}: {len(common)} osób")
        for g, (_, members) in enumerate(groups):
            for i, (method, _, _) in enumerate(members):
                if method not in series:
                    continue
                x = 4 * g + i
                values = series[method][common]
                sem = values.sem()
                ax.bar(x, values.mean(), 0.92, color=colors[i], yerr=sem, capsize=3,
                       ecolor="#555555", error_kw={"lw": 0.9}, zorder=3)
                ax.text(x, values.mean() + (0 if np.isnan(sem) else sem) + .015,
                        f"{100 * values.mean():.0f}%", ha="center", va="bottom", fontsize=9)
                ax.text(x, -.02, short.get(method, method), ha="center", va="top", fontsize=8,
                        transform=ax.get_xaxis_transform())
    if not drawn:
        plt.close(fig)
        return None
    _title(fig, f"Sieci a metody klasyczne, okno {_number(window)} s",
           f"średnia ± błąd standardowy, te same osoby dla wszystkich słupków ({'; '.join(drawn)}); "
           "linia przerywana = poziom losowy")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / fig.get_figheight()))
    return _save_summary(fig, f"sieci_{window:g}s")


def plot_block_split(k=4):
    """Schemat walidacji krzyżowej: w każdej rotacji inne k bloków służy do kalibracji."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.grid(False)
    blocks = np.repeat(np.arange(10)[None], 10, axis=0)
    for rotation in range(10):
        calibration = (rotation + np.arange(k)) % 10
        for block in blocks[rotation]:
            used = block in calibration
            ax.barh(rotation, 1, left=block, height=.84, edgecolor="white",
                    color="#0F4A96" if used else "#D5E6FA")
            ax.text(block + .5, rotation, str(block + 1), ha="center", va="center",
                    color="white" if used else "#102940")
    ax.set_xlim(0, 10)
    ax.set_xticks([])
    ax.set_yticks(range(10), [f"rotacja {i + 1}" for i in range(10)])
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    _title(fig, f"Walidacja krzyżowa po blokach: {_blocks(k)} kalibracji",
           "Jedna osoba i opaska; blok = 12 prób. Trafność to średnia z 10 rotacji.")
    fig.legend(handles=[Patch(color="#0F4A96", label="kalibracja TRCA i eTRCA"),
                        Patch(color="#D5E6FA", label="test")],
               loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, .07, 1, 1 - .75 / fig.get_figheight()))
    return _save_summary(fig, "podzial_blokow")


def _save_summary(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path
