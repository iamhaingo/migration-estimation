# Migration estimation

Predicts displacement from rapid-onset disasters (floods, storms) with random forest and XGBoost models, trained on IDMC records and Earth Engine features (VIIRS night lights, Sentinel-1 SAR) plus socioeconomic covariates.

- `notebook.ipynb`: main model (Google Colab)
- `other_notebooks/`: data prep
  - `idmc_final.ipynb`: fetch and explore IDMC data
  - `build_imr_hdi_lookup.ipynb`: infant mortality + HDI lookup
  - `build_rwi_lookup.ipynb`: Relative Wealth Index raster
  - `reading_gadm.ipynb`: GADM boundaries

Inputs are read from Google Drive (paths in `Config`). Running it needs an Earth Engine project (`Config.gee_project`) and an `IDMC_API_KEY`.
