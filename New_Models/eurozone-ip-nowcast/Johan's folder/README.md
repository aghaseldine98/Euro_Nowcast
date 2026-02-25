# Johan's folder

This folder is a self-contained handover bundle for model work (not dashboard work).

## Included model bundles

1. Best weekly mixed-frequency Q/Q nowcast
- Script: `scripts/build_best_weekly_mixedfreq_nowcast.py`
- Main edit points: line 39 (stability guards), line 385 (feature maturity/scaling guard logic), line 563 (model metadata output)
- Output artifact: `output/e3_ip_nowcast/best_weekly_mixedfreq_nowcast.json`

2. EA6 weekly mixed-frequency Q/Q nowcast
- Script: `scripts/build_best_weekly_mixedfreq_nowcast_ea6.py`
- Output artifact: `output/e3_ip_nowcast/best_weekly_mixedfreq_nowcast_ea6.json`

3. E3 nowcast
- Script: `scripts/build_grs_nowcast.py`
- Main config: `src/wei_config_e3_ip_nowcast.yaml`
- Main outputs: `output/e3_ip_nowcast/e3_ip_nowcast_dashboard.json`, `output/e3_ip_nowcast/e3_ip_qoq_raw.csv`, `output/e3_ip_nowcast/e3_ip_target_series.csv`

4. EZ Q/Q latent versions
- Scripts: `scripts/build_latent_nowcast.py`, `scripts/build_latent_qar_trend.py`, `scripts/build_latent_retrospective_train.py`
- EZ Q/Q config family: `src/wei_config_ez_qar*.yaml`
- Main outputs: `output/weekly_latent_qar_nowcast.csv`, `output/weekly_latent_qar_trend.csv`, `output/weekly_latent_retro_qar.csv`, `output/latent_ez_and_entsoe_native_index.csv`

## Data bundled for editing and refresh

- Inputs: `data/raw/` (all active raw inputs used by the bundled configs)
- Targets: `data/raw/EZ_IP.csv`, `data/raw/DE_IP.csv`, `data/raw/FR_IP.csv`, `data/raw/IT_IP.csv`, `data/raw/ES_IP.csv` and country SA target files
- Revisions/vintages:
  - `data/raw/vintages/*.csv`
  - `data/vintages.db` (plus compatibility copies `data/vintage.db`, `data/vintagedb`)
  - `output/vintages.db`

Inventory files for new team members:
- `docs/input_data_inventory.csv`
- `docs/target_and_revisions_inventory.csv`

## Quick start

Run commands from this folder root:

```powershell
python scripts/build_best_weekly_mixedfreq_nowcast.py
python scripts/build_best_weekly_mixedfreq_nowcast_ea6.py
python scripts/build_grs_nowcast.py --config src/wei_config_e3_ip_nowcast.yaml
python scripts/build_latent_nowcast.py --config src/wei_config.yaml --method kalman
python scripts/build_latent_qar_trend.py --config src/wei_config.yaml
python scripts/build_latent_retrospective_train.py --config src/wei_config.yaml
python scripts/build_grs_nowcast.py --config src/wei_config_ez_qar.yaml
```

## Adding/updating data

1. Drop new input files into `data/raw/`.
2. Update file names and series flags in the relevant `src/wei_config*.yaml`.
3. If target revisions are updated, refresh `data/raw/vintages/` and/or `data/vintages.db`.
4. Re-run the relevant model script.

## Datastream note (E3)

`src/e3_target.py` in this bundle was adjusted to allow running without Datastream credentials if cached CSVs already exist in `data/raw/`.
If cached Datastream files are missing, set credentials using `.env` (`DS_USERNAME`, `DS_PASSWORD`) or add the missing cached files.
