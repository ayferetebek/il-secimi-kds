# Yeni Mezunlar İçin İl Seçimi: CRITIC Ağırlıklı TOPSIS

Province Selection for New Graduates: A Profile-Based Decision Support Approach with CRITIC-Weighted TOPSIS

This repository contains the data, code and results of the paper. Running the four scripts in order reproduces every number, table and figure in the paper from the raw official data.

## Contents

| Folder | Content |
|---|---|
| `data/` | Official source data: TurkStat Regional Statistics extracts (2023–2025), province-level unemployment rates (2022–2025), CBRT quarterly unit rents, and the province boundary paths used for the map |
| `scripts/` | Analysis code |
| `results/` | Decision matrix (81 × 6), TOPSIS results, sensitivity and Monte Carlo results, additional analyses and figures |

## Reproducing the results

```bash
pip install -r requirements.txt
python scripts/01_matris.py      # builds results/karar_matrisi_2024.csv
python scripts/02_analiz.py      # CRITIC, entropy, TOPSIS, profiles, sensitivity, Monte Carlo
python scripts/04_ek_analiz.py   # raw-rent model, entropy diagnostics, migration comparison, rank-1 acceptability, Table A1
python scripts/05_harita.py      # Figure 1 (TR and EN)
```

The Monte Carlo analysis uses 10,000 Dirichlet(α = 1) weight sets with the random seed fixed at 42.

## Output files

| File | Description |
|---|---|
| `karar_matrisi_2024.csv` | Decision matrix with the six criteria, net migration rate and imputation flags |
| `topsis_sonuclar.csv` | TOPSIS scores and ranks for all scenarios, Monte Carlo top-10 probabilities |
| `duyarlilik.csv` | One-at-a-time weight sensitivity results |
| `ozet.json` | CRITIC and entropy weights, scenario correlations, net migration correlation |
| `ek_analiz.json` | Raw-rent model, entropy diagnostics, migration benchmarks, exclusion tests, rank-1 acceptability |
| `ek_tablo_81il.csv` | Full ranking of the 81 provinces (Table A1) |
| `alt_model_ham_kira.csv` | Ranks under the rent burden and raw-rent models |
| `monte_carlo.csv` | Rank-1, top-3 and top-10 acceptability and mean rank per province |

## Data sources

- Turkish Statistical Institute (TurkStat), Regional Statistics: https://biruni.tuik.gov.tr/bolgeselistatistik
- TurkStat, Labour Force Statistics, 2025, province-level unemployment table
- Central Bank of the Republic of Türkiye (CBRT), EVDS, Unit Rents of Valued Dwellings: https://evds3.tcmb.gov.tr
- Province boundaries: Natural Earth 1:10m admin-1 (public domain), via the `react-turkey-map` package (MIT)

The source data are official statistics published by TurkStat and the CBRT and are redistributed here only for replication; their terms of use apply.

## License

Code: MIT License (see `LICENSE`). Results: CC BY 4.0.

## Citation

ETEBEKLİOĞLU, A., & AKTÜRK, C. (2026). Province selection for new graduates: A profile-based decision support approach with CRITIC-weighted TOPSIS.
