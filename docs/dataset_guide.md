# Dataset guide

## Stage 1 — UCI Household (`configs/datasets/uci_household.yaml`)
UCI Individual Household Electric Power Consumption (id 235). Licence: CC BY 4.0.
Target `Global_active_power` (kW), 1-min readings resampled to hourly.

## Stage 2 — French national electricity (`configs/datasets/force_rte.yaml`)
| Source | What | Licence |
|---|---|---|
| RTE eCO2mix national, definitive data, via ODRE (odre.opendatasoft.com, dataset `eco2mix-national-cons-def`) | load + generation by source, MW, 15/30-min | Licence Ouverte / Etalab 2.0 (attribution: RTE) |
| Open-Meteo historical archive (archive-api.open-meteo.com), Paris 48.85N 2.35E | hourly 2 m temperature, degC | CC BY 4.0 (attribution: Open-Meteo.com) |

- Period: 2022-01-01 to 2023-12-31 (small on purpose, laptop limits).
- Channels: `consommation` (target), `temperature_2m`, `nucleaire`, `eolien`, `solaire`, `hydraulique`, `gaz` + calendar.
- Time: both sources are downloaded in UTC and joined on the same UTC hour; the index is then
  converted to Europe/Paris (tz kept in the parquet) so calendar features follow local life. DST is safe:
  timestamps stay unique.
- No leakage: RTE's own forecasts (`prevision_j`, `prevision_j1`) and the derived `taux_co2` are excluded;
  temperature is an observed/reanalysis value for the same past hour; splits are chronological and the
  scaler is fit on train only.
- Paris temperature is a single-city proxy for national weather.
- This is a portfolio experiment on public data. It is not affiliated with, endorsed by, or deployed at RTE.

Commands:
```
.\.venv\Scripts\python.exe scripts/download_data.py --dataset force_rte
.\.venv\Scripts\python.exe scripts/prepare_data.py --dataset force_rte
.\.venv\Scripts\python.exe scripts/train.py --config configs/models/forecast_sea_rte.yaml --smoke
```
