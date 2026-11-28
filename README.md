# Klasyfikacja intencji wzrokowej w sygnalach EEG

Projekt porownuje metody odniesienia CCA, FBCCA, TRCA i eTRCA na publicznym zbiorze danych SSVEP: https://doi.org/10.6084/m9.figshare.13560281

## Uruchomienie

Zainstaluj zaleznosci i uruchom interaktywne menu:

```powershell
python -m pip install -r requirements.txt
python main.py
```

## Menu

- `przeliczenie` liczy wybrane metody, okna i osoby, a wyniki zapisuje do `results/baselines.csv`.
- `wykresy` pozwala wybierac wykresy zbiorcze, osoby, grupy skrajne, róznice metod i widma FFT; wyniki trafiaja do `results/figures/`.
- `pilotaż sieci` nie jest obecnie zaimplementowany; model i trening nie zostały przetestowane na GPU.

## Pliki

- `main.py` uruchamia menu przeliczania i generowania wykresów.
- `src/config.py` przechowuje sciezki, częstotliwosc probkowania i częstotliwosci celow.
- `src/preprocessing.py` czyta i filtruje pliki `.mat`.
- `src/dataset.py` laczy próby w `dataset.npz` i przygotowuje dane do ewaluacji.
- `src/cca.py` implementuje metode odniesienia CCA.
- `src/fbcca.py` implementuje metode odniesienia FBCCA.
- `src/trca.py` implementuje metody TRCA i eTRCA.
- `src/evaluate.py` ewaluuje metody, okna i bloki kalibracji.
- `src/stats.py` liczy testy Wilcoxona i poprawke Holma.
- `src/plots.py` rysuje wykresy metod, osob, celów i widm FFT.
- `src/model.py` zawiera definicję architektury sieci; pilotaż sieci jest jeszcze nieprzetestowany na GPU.
- `src/train.py` zawiera szkic treningu sieci; pilotaż sieci jest jeszcze nieprzetestowany na GPU.
- `src/__init__.py` oznacza katalog `src` jako pakiet Pythona.
- `online/stream.py` przetwarza dane w trybie strumieniowym.
- `online/decoder.py` dekoduje klasyfikacje w trybie online.
- `online/gui.py` zawiera interfejs graficzny trybu online.
- `requirements.txt` zawiera zaleznosci Pythona potrzebne do obliczeń i wykresów.
