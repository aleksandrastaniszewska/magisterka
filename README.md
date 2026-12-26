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
- `trenowanie sieci` (opcja 4) uruchamia krótką próbę albo pełny trening.
- `użycie sieci` (opcja 5) pokazuje, jakie cele zapisana sieć zgaduje dla bloku osoby, na której się nie uczyła.
- `wykresy` → 8 porównuje sieci z FBCCA i eTRCA na tych samych osobach.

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
- `src/model.py` zawiera architekturę małej sieci splotowej.
- `src/train.py` uczy i ocenia sieć; pełny trening nie został jeszcze przeprowadzony.
- `src/__init__.py` oznacza katalog `src` jako pakiet Pythona.
- `requirements.txt` zawiera zaleznosci Pythona potrzebne do obliczeń i wykresów.

## Ocena metod odniesienia

Okna analizy to 0,5, 1, 1,5 i 2 s. Sygnał filtrowany jest przyczynowo (tylko przeszłe próbki),
od początku próby do końca okna. TRCA i eTRCA są oceniane walidacją krzyżową po blokach:
k kolejnych bloków służy do kalibracji (przesuwanych po 10 pozycjach), reszta do testu.
CCA i FBCCA nie wymagają kalibracji i są liczone na wszystkich 120 próbach.
Wyniki i testy opisuje `results/RAPORT_wyniki_odniesienia.md`.

## Wykresy trafności osób

Na macOS uruchom `.venv/bin/python main.py`, wybierz 2 (wykresy), 2 (zachowaj pliki)
i 7 (trafność osób). Osoby są ułożone od najlepszej do najgorszej według średniej ze wszystkich
kolumn, a wiersz „średnia” podaje wynik wszystkich osób. Pliki trafiają do `results/figures/`.

## Sieć neuronowa

Uruchom `python main.py` i wybierz 4, albo bezpośrednio:

```
python -m src.train --window 1.0
```

Są dwie sieci: SSVEPNet (w wynikach `DNN`) i EEGNet (`EEGNet`); menu pozwala wybrać jedną lub obie
(z terminala: `--models ssvepnet eegnet`). Osoby są dzielone na 5 grup; testowana grupa nie bierze udziału w uczeniu, a 10 pozostałych osób
służy do walidacji. `DNN` to sieć bez kalibracji, `DNN-FT` jest dostrojona na 4 blokach osoby
(te same rotacje co eTRCA). Wyniki trafiają do `results/network.csv`. Pełne uruchomienie trwa
długo (kilkadziesiąt minut lub więcej). `torch` jest przypięty do 2.7.1, bo 2.16 nie działa
z grafiką (MPS) na macOS 14.

Wytrenowane sieci zapisują się w `models/` (poza repozytorium) razem z metryczką: ustawieniami
uczenia, trafnością na walidacji, liczbą epok i datą. Przy kolejnym uruchomieniu sieć jest wczytywana
tylko wtedy, gdy ustawienia się zgadzają; inaczej program uczy od nowa, a poprzedni plik zostaje
z dopiskiem `.stara-data`. Po zmianie samego sposobu uczenia w kodzie (nie parametrów) usuń `models/`.
