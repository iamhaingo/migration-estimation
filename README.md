# Migration estimation

Predicts displacement from rapid-onset disasters (floods, storms) with ridge, random forest and XGBoost models, trained on IDMC records and Earth Engine features (VIIRS night lights, Sentinel-1 SAR) plus socioeconomic covariates.

- `notebook.ipynb`: main model (Google Colab)
- `notebook_local_ver.ipynb`: the same models from the files in `data/`, without Drive or Earth Engine
- `idp_local/`: code behind the local notebook
- `report.ipynb`: writes the results report from the `report_bundle.pkl` of a run
- `other_notebooks/`: data prep
  - `idmc_final.ipynb`: fetch and explore IDMC data
  - `build_imr_hdi_lookup.ipynb`: infant mortality + HDI lookup
  - `build_rwi_lookup.ipynb`: Relative Wealth Index raster
  - `reading_gadm.ipynb`: GADM boundaries

## Local run

Needs Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run --with jupyter jupyter lab notebook_local_ver.ipynb
```

Results go to `runs/`. For the report, set `BUNDLE_PATH = "runs"` in `report.ipynb`.

## Colab run

`notebook.ipynb` reads its inputs from Google Drive (paths in `Config`). It needs an Earth Engine project (`Config.gee_project`). Downloading IDMC data needs an `IDMC_API_KEY`.
