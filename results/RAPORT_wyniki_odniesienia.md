# Raport wyników odniesienia

## Kontrole A–C

| Kontrola | Status | Szczegóły |
|---|---|---|
| A: liczba wierszy 18360 | PASS | — |
| A: każdy wymagany klucz dokładnie raz | PASS | — |
| A: 102 osoby, 2 opaski, 5 okien | PASS | — |
| A: brak NaN/Inf | PASS | — |
| A: trafność w [0, 1] | PASS | — |
| A: ITR nieujemny i zero przy trafności <= 1/12 | PASS | — |
| B: powtarzalność (seed 20261123) | PASS | Osoby: S005, S058, S092 |
| C1 wszystkie średnie > 8,3% | PASS | — |
| C2 trafność rośnie z długością okna | WARN | Spadek TRCA/eTRCA między 1,5 a 2 s na suchej opasce; nie występuje w CCA/FBCCA; regularyzacja bez wpływu; okno 1,86 s (koniec stymulacji) w większości usuwa spadek; prawdopodobna przyczyna: zakłócenia w ostatnich 0,14 s próby. |
| C3 FBCCA >= CCA (tolerancja 0,1 p.p.) | PASS | — |
| C4 eTRCA >= TRCA | PASS | — |
| C5 TRCA/eTRCA rosną z kalibracją | PASS | — |
| C6 sucha < mokra dla każdej metody i okna | PASS | — |

## Wyniki zbiorcze (D)

| Metoda | Okno [s] | Opaska | Trafność (średnia ± SD) | ITR [bit/min] |
|---|---:|---|---:|---:|
| CCA | 0.25 | mokra | 16.577% ± 5.974% | 5.504 |
| CCA | 0.25 | sucha | 12.827% ± 4.974% | 2.446 |
| CCA | 0.5 | mokra | 39.796% ± 18.456% | 38.334 |
| CCA | 0.5 | sucha | 27.525% ± 16.626% | 19.506 |
| CCA | 1 | mokra | 67.876% ± 21.379% | 69.280 |
| CCA | 1 | sucha | 50.564% ± 25.670% | 43.440 |
| CCA | 1.5 | mokra | 79.232% ± 19.379% | 68.911 |
| CCA | 1.5 | sucha | 64.600% ± 25.426% | 49.508 |
| CCA | 2 | mokra | 84.085% ± 17.140% | 61.304 |
| CCA | 2 | sucha | 70.564% ± 24.368% | 45.997 |
| FBCCA | 0.25 | mokra | 16.724% ± 6.671% | 5.959 |
| FBCCA | 0.25 | sucha | 12.794% ± 5.198% | 2.542 |
| FBCCA | 0.5 | mokra | 41.912% ± 19.183% | 42.524 |
| FBCCA | 0.5 | sucha | 28.807% ± 17.511% | 21.611 |
| FBCCA | 1 | mokra | 70.082% ± 21.118% | 73.376 |
| FBCCA | 1 | sucha | 52.377% ± 25.990% | 46.293 |
| FBCCA | 1.5 | mokra | 80.833% ± 18.350% | 71.256 |
| FBCCA | 1.5 | sucha | 65.907% ± 25.569% | 51.383 |
| FBCCA | 2 | mokra | 85.498% ± 15.950% | 63.075 |
| FBCCA | 2 | sucha | 72.279% ± 24.137% | 48.019 |
| TRCA | 0.25 | mokra | 62.337% ± 26.397% | 125.250 |
| TRCA | 0.25 | sucha | 38.725% ± 24.644% | 56.423 |
| TRCA | 0.5 | mokra | 76.389% ± 24.263% | 134.249 |
| TRCA | 0.5 | sucha | 54.739% ± 28.496% | 78.262 |
| TRCA | 1 | mokra | 85.866% ± 18.422% | 108.434 |
| TRCA | 1 | sucha | 69.690% ± 31.308% | 81.319 |
| TRCA | 1.5 | mokra | 90.114% ± 15.981% | 88.860 |
| TRCA | 1.5 | sucha | 77.042% ± 26.906% | 70.073 |
| TRCA | 2 | mokra | 90.686% ± 15.437% | 71.839 |
| TRCA | 2 | sucha | 69.199% ± 32.683% | 49.172 |
| eTRCA | 0.25 | mokra | 69.608% ± 23.821% | 149.207 |
| eTRCA | 0.25 | sucha | 47.549% ± 24.418% | 77.512 |
| eTRCA | 0.5 | mokra | 80.882% ± 19.713% | 144.535 |
| eTRCA | 0.5 | sucha | 62.500% ± 28.235% | 96.762 |
| eTRCA | 1 | mokra | 89.624% ± 13.995% | 115.798 |
| eTRCA | 1 | sucha | 73.938% ± 28.524% | 87.639 |
| eTRCA | 1.5 | mokra | 91.748% ± 13.189% | 91.066 |
| eTRCA | 1.5 | sucha | 78.922% ± 26.759% | 73.154 |
| eTRCA | 2 | mokra | 93.709% ± 11.694% | 75.848 |
| eTRCA | 2 | sucha | 76.634% ± 27.023% | 55.498 |

## Testy statystyczne (E)

Istotne porównania po poprawce Holma przy α=0,05: **13/20**. Szczegóły w [stats_baselines.csv](./stats_baselines.csv).

## Wykresy (F–G)

- `figures/okno_trafnosc.png`
- `figures/okno_itr.png`
- `figures/slupki_metody.png`
- `figures/kalibracja.png`
- `figures/osoby_fbcca.png`
- `figures/rozklad.png`
- `figures/skrajne_slupki.png`
- `figures/skrajne_okna.png`
- `figures/skrajne_widmo.png`
- `figures/wyniki_interaktywne.html`

## Osoby skrajne z find_extremes()

- **najlepsze:** S038 (mokra 99.17%, sucha 99.17%), S069 (mokra 100.00%, sucha 98.33%), S087 (mokra 99.17%, sucha 95.83%)
- **najgorsze:** S076 (mokra 29.17%, sucha 8.33%), S042 (mokra 26.67%, sucha 16.67%), S047 (mokra 30.83%, sucha 15.83%)
- **największa różnica:** S044 (mokra 80.83%, sucha 16.67%), S045 (mokra 69.17%, sucha 9.17%), S080 (mokra 95.00%, sucha 35.00%)

## Założenia

- FBCCA: wariant 3-pasmowy, pasma do 50 Hz.
- ITR: wzór Wolpawa, czas wyboru T = długość okna + 0,5 s.
- Kalibracja TRCA/eTRCA: bloki 0…k−1; test na pozostałych blokach.
- Dla porównania CCA/FBCCA przy k kalibracji użyto tych samych bloków testowych.
- Przy trafności ≤1/12 ITR wynosi 0.

## Diagnoza spadku przy długim oknie

Okna i metody pozostały bez zmian. Poniższe analizy diagnostyczne nie zostały
wpisane do CSV bazowego ani nie zmieniają ustawień domyślnych.

### 1. TRCA/eTRCA na suchej opasce: 1,5 s → 2 s

| Metoda | k kalibracji | 1,5 s | 2 s | Zmiana (p.p.) | Spadek osób | Wzrost osób |
|---|---:|---:|---:|---:|---:|---:|
| TRCA | 2 | 48,856% | 39,869% | −8,99 | 60 | 36 |
| TRCA | 4 | 63,725% | 54,548% | −9,18 | 51 | 39 |
| TRCA | 6 | 69,158% | 63,521% | −5,64 | 44 | 37 |
| TRCA | 9 | 77,042% | 69,199% | −7,84 | 43 | 19 |
| eTRCA | 2 | 58,721% | 51,338% | −7,38 | 48 | 42 |
| eTRCA | 4 | 70,003% | 64,719% | −5,28 | 45 | 41 |
| eTRCA | 6 | 74,449% | 70,935% | −3,51 | 38 | 39 |
| eTRCA | 9 | 78,922% | 76,634% | −2,29 | 29 | 24 |

### 2. CCA/FBCCA na suchej opasce: 1,5 s → 2 s

| Metoda | n_calib | 1,5 s | 2 s | Zmiana (p.p.) | Spadek osób | Wzrost osób |
|---|---:|---:|---:|---:|---:|---:|
| CCA | 0 | 64,600% | 70,564% | +5,96 | 4 | 89 |
| CCA | 2 | 63,971% | 70,108% | +6,14 | 7 | 87 |
| CCA | 4 | 63,698% | 69,867% | +6,17 | 9 | 85 |
| CCA | 6 | 63,031% | 69,444% | +6,41 | 7 | 79 |
| CCA | 9 | 65,441% | 71,569% | +6,13 | 15 | 48 |
| FBCCA | 0 | 65,907% | 72,279% | +6,37 | 7 | 92 |
| FBCCA | 2 | 65,696% | 71,916% | +6,22 | 7 | 90 |
| FBCCA | 4 | 65,686% | 71,814% | +6,13 | 10 | 83 |
| FBCCA | 6 | 65,645% | 71,732% | +6,09 | 14 | 79 |
| FBCCA | 9 | 66,585% | 74,428% | +7,84 | 7 | 58 |

### 3. Rozkład zmian TRCA, k=9

| Spadek >10 p.p. | Jakikolwiek spadek | Wzrost | Bez zmiany | Średnia zmiana | Mediana zmiany |
|---:|---:|---:|---:|---:|---:|
| 26/102 | 43/102 | 19/102 | 40/102 | −7,84 p.p. | 0,00 p.p. |

### 4. Odchylenie standardowe suchego sygnału w odcinkach 0,25 s

SD liczono w czasie na próbę i kanał, po czym uśredniono po próbach i kanałach.

| Odcinek [s] | Zakres próbek | Średnie SD | Mediana SD |
|---|---:|---:|---:|
| 0,00–0,25 | 0–61 | 10,4877 | 8,9067 |
| 0,25–0,50 | 62–124 | 10,5994 | 8,9244 |
| 0,50–0,75 | 125–187 | 10,3984 | 8,7773 |
| 0,75–1,00 | 188–249 | 10,2993 | 8,7001 |
| 1,00–1,25 | 250–311 | 10,0478 | 8,6534 |
| 1,25–1,50 | 312–374 | 9,9566 | 8,6189 |
| 1,50–1,75 | 375–437 | 10,0547 | 8,6966 |
| 1,75–2,00 | 438–499 | 11,5176 | 9,2701 |

Ostatni odcinek ma SD 1,118× mediany wcześniejszych odcinków i 1,145× poprzedniego odcinka.

### 5. Okno 1,86 s (465 próbek), k=9

| Metoda | 1,5 s | 1,86 s | 2 s | Zmiana 1,86–1,5 s | Zmiana 2–1,5 s | Osoby z wynikiem ≥ przy 1,5 s |
|---|---:|---:|---:|---:|---:|---:|
| TRCA | 77,042% | 74,837% | 69,199% | −2,21 p.p. | −7,84 p.p. | 59/102 |
| eTRCA | 78,922% | 80,147% | 76,634% | +1,23 p.p. | −2,29 p.p. | 64/102 |

### 6. Regularyzacja TRCA przy 2 s, k=9

| Bez regularyzacji | Z regularyzacją | Różnica | Osoby ze zmianą | Mediana kondycji Q | Maksymalna kondycja Q |
|---:|---:|---:|---:|---:|---:|
| 69,199% | 69,199% | 0,000 p.p. | 0/102 | 412 | 1,31×10⁶ |

**Wniosek diagnostyczny:** regularyzacja nie zmieniła wyników. Krótsze okno 1,86 s w większości usuwa spadek, a wzrost SD w ostatnim odcinku jest umiarkowany. Najbardziej prawdopodobnym wyjaśnieniem pozostają zakłócenia w ostatnich 0,14 s próby; jest to hipoteza zgodna z pomiarami, nie dowód przyczynowy.

