# Migration estimation

Predicts displacement from rapid-onset disasters (floods, storms) with random forest and XGBoost models, trained on IDMC records and Earth Engine features (VIIRS night lights, Sentinel-1 SAR) plus socioeconomic covariates.

- `notebook.ipynb`: the notebook (Google Colab)
- `notebook.py`: the same code as a script, paired with jupytext (`py:percent`)

Inputs are read from Google Drive (paths in `Config`). Running it needs an Earth Engine project (`Config.gee_project`) and an `IDMC_API_KEY`.

Sync after editing either file: `jupytext --sync notebook.ipynb`
