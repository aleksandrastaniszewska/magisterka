# Raport: wyniki metod odniesienia

Zbiór SSVEP z 102 osobami, 12 bodźców, opaska mokra i sucha
(https://doi.org/10.6084/m9.figshare.13560281). Poziom losowy: 8,3%.

## Najważniejsze wnioski

- Z kalibracją (4 bloki) eTRCA jest wyraźnie lepsza od FBCCA w krótkich oknach.
- Na suchej opasce przy długich oknach jest odwrotnie: FBCCA bez kalibracji wygrywa
  (przy 1,5 s różnica nie jest istotna statystycznie, przy 2 s jest). eTRCA wypada gorzej
  niż FBCCA u 57 osób przy 1,5 s i u 69 przy 2 s.
- Sucha opaska daje niższą trafność niż mokra dla każdej metody i okna.
- FBCCA daje niewielki zysk względem CCA; po korekcie istotny tylko dla mokrej opaski przy 1 s.

## Jak liczono

- Okno zaczyna się 0,64 s od początku próby (0,5 s przed bodźcem i 0,14 s opóźnienia wzrokowego).
- Filtr przyczynowy: Butterworth 4. rzędu 6–50 Hz i filtr wycinający 50 Hz, stosowane od
  początku próby do końca okna. Wynik nie korzysta z sygnału po oknie.
- CCA: 3 harmoniczne. FBCCA: 3 pasma (dolne granice 6, 14, 22 Hz, górna 50 Hz).
- TRCA i eTRCA: kalibracja i test w obrębie jednej osoby i opaski. Walidacja krzyżowa po blokach:
  k kolejnych bloków do kalibracji, przesuwanych cyklicznie po 10 pozycjach, test na pozostałych.
- CCA i FBCCA: wszystkie 120 prób (nie mają kalibracji).
- ITR [bit/min]: wzór Wolpawa, czas wyboru = okno + 0,5 s; liczony dla każdej osoby, potem uśredniony.

## Wyniki (TRCA i eTRCA: 4 bloki kalibracji)

| Metoda | Okno [s] | Mokra: trafność ± SD [%] | Mokra: ITR | Sucha: trafność ± SD [%] | Sucha: ITR |
|---|---:|---:|---:|---:|---:|
| CCA | 0,5 | 37,4 ± 16,9 | 33,3 | 25,0 ± 15,2 | 15,8 |
| CCA | 1,0 | 66,5 ± 21,7 | 66,9 | 47,8 ± 25,3 | 39,4 |
| CCA | 1,5 | 78,6 ± 19,7 | 68,0 | 62,2 ± 25,4 | 46,3 |
| CCA | 2,0 | 84,3 ± 17,2 | 61,6 | 70,1 ± 24,6 | 45,5 |
| FBCCA | 0,5 | 37,9 ± 17,2 | 34,4 | 24,6 ± 15,3 | 15,4 |
| FBCCA | 1,0 | 68,4 ± 21,4 | 70,2 | 48,9 ± 25,8 | 41,2 |
| FBCCA | 1,5 | 80,4 ± 18,2 | 70,4 | 63,5 ± 25,6 | 48,1 |
| FBCCA | 2,0 | 85,5 ± 15,7 | 63,0 | 71,6 ± 24,6 | 47,4 |
| TRCA | 0,5 | 64,5 ± 24,8 | 97,7 | 37,1 ± 26,0 | 40,7 |
| TRCA | 1,0 | 76,1 ± 23,8 | 87,9 | 45,7 ± 30,1 | 40,4 |
| TRCA | 1,5 | 82,5 ± 21,2 | 75,8 | 51,6 ± 31,2 | 37,1 |
| TRCA | 2,0 | 85,2 ± 19,7 | 64,3 | 54,6 ± 31,7 | 32,7 |
| eTRCA | 0,5 | 74,2 ± 21,3 | 122,8 | 45,8 ± 27,1 | 57,0 |
| eTRCA | 1,0 | 83,3 ± 18,3 | 100,9 | 54,4 ± 29,6 | 52,3 |
| eTRCA | 1,5 | 87,7 ± 15,9 | 83,2 | 60,4 ± 30,1 | 46,9 |
| eTRCA | 2,0 | 89,7 ± 14,4 | 69,5 | 63,5 ± 30,0 | 40,7 |

## Liczba bloków kalibracji (okno 1 s, trafność w %)

| Metoda | Opaska | 2 bloki | 4 bloki | 6 bloków | 9 bloków |
|---|---|---:|---:|---:|---:|
| TRCA | mokra | 61,2 | 76,1 | 81,6 | 85,4 |
| TRCA | sucha | 31,0 | 45,7 | 53,3 | 60,3 |
| eTRCA | mokra | 74,1 | 83,3 | 86,6 | 88,9 |
| eTRCA | sucha | 40,6 | 54,4 | 61,2 | 67,6 |

## Testy statystyczne

Test Wilcoxona dla par osób, korekta Holma po wszystkich 40 testach, α = 0,05.
Wartości to średnia różnica w punktach procentowych (pierwsza metoda lub opaska minus druga);
gwiazdka oznacza istotność. Istotnych: 32/40.

| Porównanie | Opaska | 0,5 s | 1,0 s | 1,5 s | 2,0 s |
|---|---|---:|---:|---:|---:|
| FBCCA vs CCA | mokra | +0,6 | +1,8 * | +1,7 | +1,2 |
| FBCCA vs CCA | sucha | −0,4 | +1,1 | +1,2 | +1,5 |
| eTRCA vs TRCA | mokra | +9,7 * | +7,1 * | +5,2 * | +4,5 * |
| eTRCA vs TRCA | sucha | +8,7 * | +8,8 * | +8,8 * | +8,9 * |
| eTRCA vs FBCCA | mokra | +36,3 * | +14,9 * | +7,3 * | +4,2 * |
| eTRCA vs FBCCA | sucha | +21,2 * | +5,5 * | −3,1 | −8,1 * |
| mokra vs sucha (CCA) | obie | +12,3 * | +18,8 * | +16,4 * | +14,2 * |
| mokra vs sucha (FBCCA) | obie | +13,3 * | +19,5 * | +16,9 * | +13,9 * |
| mokra vs sucha (TRCA) | obie | +27,4 * | +30,5 * | +30,9 * | +30,6 * |
| mokra vs sucha (eTRCA) | obie | +28,5 * | +28,8 * | +27,3 * | +26,2 * |

## Zmiana względem poprzedniej wersji raportu

Wcześniej filtr dwukierunkowy działał na całej próbie przed wycięciem okna, więc krótkie okna
korzystały z późniejszego sygnału. Przy 9 blokach kalibracji test miał tylko 12 prób na osobę.
Po zmianie filtra i sposobu walidacji wyniki są niższe, najbardziej dla TRCA i eTRCA na suchej
opasce. Obie zmiany wprowadzono razem, więc różnicy nie da się przypisać do jednej z nich.
Dawny spadek TRCA/eTRCA między 1,5 a 2 s na suchej opasce już nie występuje.

Uwaga o filtrowaniu: filtr dwukierunkowy na sygnale uciętym na końcu okna silnie zaniża wyniki
TRCA (efekty brzegowe), dlatego nie nadaje się do tej oceny.

## Ograniczenia

- Próby z tej samej sesji: walidacja po blokach nie mówi, jak metoda zadziała innego dnia.
- W rotacjach blok testowy bywa wcześniejszy niż kalibracyjny, inaczej niż w użyciu na żywo.
- FBCCA ma bank filtrów, TRCA i eTRCA nie. Próba na 17 osobach (co szósta) nie pokazała
  wyraźnego zysku z dodania banku do eTRCA.
- Kolejność opasek: opis impedancji w Readme zbioru podaje 1 = mokra, 2 = sucha, a impedancje
  w pliku wskazują odwrotnie dla indeksów (mediana ok. 147 i 15). W kodzie indeks 0 = sucha.

## Pliki

- `baselines.csv` — wynik każdej osoby, opaski, okna, metody i liczby bloków.
- `stats_baselines.csv` — testy statystyczne.
- `target_accuracy.csv` — trafność każdego celu (CCA, FBCCA, okno 1 s).
- `figures/` — wykresy (tworzone przez `python main.py`, poza repozytorium).
