# GeoTabFM

Can tabular foundation models (TabPFN, TabICL, TabFM) predict **groundwater salinity (electrical conductivity, EC)**
across Indian river basins better than tuned gradient boosting, especially where few wells are measured?

Course project for *Advanced Learning Paradigms for AI*.
Team: Nishad Gaikwad (23MA10038), Rohan Anvekar (23MA10052), Manmath Mishra (23EC10043), Nitin Tiwari (23AG36022).

## What is in this repository

| path | content |
|---|---|
| `data/raw/` | the national groundwater workbook (sheets 2000-2023; EC available for 2016, 2018-2023) |
| `configs/project.yaml` | features, thresholds, run profiles (smoke / quick / full), model lists per experiment group |
| `src/geotabfm/data/` | loading + harmonising the yearly sheets, logged cleaning, feature engineering, task definitions |
| `src/geotabfm/splits.py` | S1 grouped-random, S2 spatial-block (variogram-sized), S3 temporal, S4 cross-basin transfer, S5 sample-efficiency |
| `src/geotabfm/models/` | baselines (mean, ridge, IDW, kNN, RF, LightGBM, XGBoost, CatBoost), foundation models, adaptation ladder A1-A5 |
| `src/geotabfm/runner.py` | cached, restartable experiment runner (failures are logged, never dropped) |
| `src/geotabfm/{metrics,stats,interpret,spatial}.py` | metrics incl. interval coverage, Wilcoxon/Holm/Nemenyi, SHAP + permutation importance, variograms |
| `scripts/` | `check_env`, `build_data`, `eda`, `basin_card`, `run_experiment`, `make_report` |
| `notebooks/GeoTabFM_Colab.ipynb` | the Colab (T4 GPU) notebook used for the GPU run, with outputs |
| `results_colab_smoke/` | tables + figures of the Colab T4 smoke run (all three foundation models) used in the report |
| `results/` | tables + figures of the local multi-fold run (written by `make_report.py`) |
| `report/` | final report PDF and the presentation |

## Quick start

```bash
pip install -r requirements.txt          # on Colab with a GPU: requirements-colab.txt (adds TabFM)
python scripts/check_env.py              # versions + toy test of every model
python scripts/build_data.py --basin all # -> data/processed/geotab.parquet, results/tables/data_audit.md
python scripts/eda.py
python -m pytest -q tests
python scripts/run_experiment.py --group baselines,tfm --basin narmada --profile smoke
python scripts/run_experiment.py --group curves,transfer,adapt,t3,interpret --basin narmada --profile smoke
python scripts/make_report.py            # -> results/tables/results_summary.md + figures
```

`--basin target` uses `target_basin` from the config, or the profile's proxy basins while it is unset.
Set `TABPFN_TOKEN` to use TabPFN v3/v3.5 weights; without an accepted licence the code falls back to the open
v2 weights and records this in every run (`weights` / `fallback` columns). TabFM needs a CUDA GPU and is skipped
(logged) on CPU.

## Tasks

* **T1** regression of `log1p(EC)` (RMSE, R², MAE in µS/cm, Spearman, 80/90 % interval coverage, pinball loss)
* **T2** high-salinity classification, EC > 2000 µS/cm (ROC-AUC, PR-AUC, Brier, F1 at prevalence)
* **T3** exploratory: seasonal water-table fluctuation (April − November depth) from non-groundwater covariates
