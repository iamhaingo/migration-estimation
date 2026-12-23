"""Sections 8–9: hold-out split, CV folds, collinearity screen."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .config import Config
from .core import RawDataset, SplitDataset

__all__ = ["CV_GROUPING", "split_data", "drop_correlated_features"]


def _holdout_indices(gdf: pd.DataFrame, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """Record-level hold-out split, stratified on target deciles."""
    # Bins of the target (deciles by default), so the test set covers small and large events in the
    # same proportions as the training set
    bins = pd.qcut(gdf["target"], q=cfg.n_target_bins, labels=False, duplicates="drop")
    tr, te = train_test_split(np.arange(len(gdf)), test_size=cfg.test_size, stratify=bins,
                              random_state=cfg.random_state)
    return tr, te


# Label of the CV grouping, shown in the report (folds are grouped by the month-year in which the
# event started)
CV_GROUPING = "month-year of `Start date`"


def _cv_groups(df_train: pd.DataFrame) -> np.ndarray:
    """Group label of each training record for the main CV (see CV_GROUPING)."""
    # "YYYY-MM" of the start date: all records that start in the same month fall in the same fold
    return pd.to_datetime(df_train["Start date"]).dt.strftime("%Y-%m").to_numpy()


def _get_cv_splits(df_train: pd.DataFrame, strat: np.ndarray, cfg: Config) -> list:
    """Main CV folds: stratified on target quintiles, grouped by _cv_groups()."""
    sgkf = StratifiedGroupKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.random_state)
    return list(sgkf.split(np.zeros(len(df_train)), strat, groups=_cv_groups(df_train)))


def _get_iso3_cv_splits(df_train: pd.DataFrame, strat: np.ndarray, cfg: Config) -> list:
    """Leave-countries-out folds: stratified, grouped by ISO3."""
    iso3 = df_train["ISO3"].astype(str).to_numpy()
    # Whole countries are held out together, so each fold tests transfer to unseen countries; there
    # cannot be more folds than countries
    sgkf = StratifiedGroupKFold(n_splits=min(cfg.n_folds, len(np.unique(iso3))),
                                shuffle=True, random_state=cfg.random_state)
    return list(sgkf.split(np.zeros(len(df_train)), strat, groups=iso3))


def split_data(ds: RawDataset, cfg: Config) -> SplitDataset:
    """Hold out the test records and build both sets of CV folds on the rest."""
    gdf = ds.gdf.reset_index(drop=True)
    tr, te = _holdout_indices(gdf, cfg)
    df_train = gdf.iloc[tr].copy().reset_index(drop=True)
    df_test  = gdf.iloc[te].copy().reset_index(drop=True)
    strat = pd.qcut(df_train["target"], q=5, labels=False, duplicates="drop").to_numpy()
    return SplitDataset(
        df_train=df_train, df_test=df_test,
        y_train=df_train["target"].to_numpy(float), y_test=df_test["target"].to_numpy(float),
        strat_labels=strat,
        month_folds=_get_cv_splits(df_train, strat, cfg),
        country_folds=_get_iso3_cv_splits(df_train, strat, cfg))


def _collinearity_screen(
    X: np.ndarray, feature_names: List[str],
    corr_threshold: float, vif_cutoff: float,
) -> Tuple[List[str], Dict]:
    """Flag Spearman pairs above the threshold, then drop features by VIF."""
    names: List[str] = list(feature_names)
    # Spearman screen: pairs above the threshold are flagged, not dropped
    corr = pd.DataFrame(X, columns=names).corr(method="spearman").abs()
    flagged = sorted(
        [(names[i], names[j], float(corr.iloc[i, j]))
         for i in range(len(names))
         for j in range(i + 1, len(names))
         if corr.iloc[i, j] > corr_threshold],
        key=lambda t: -t[2])
    dropped: List[Tuple[str, float]] = []
    # Drop the feature with the highest VIF, recompute, and repeat until all are under the cutoff
    while True:
        vifs  = {names[i]: variance_inflation_factor(X, i) for i in range(len(names))}
        worst = max(vifs, key=vifs.get)
        if vifs[worst] < vif_cutoff:
            break
        dropped.append((worst, float(vifs[worst])))
        idx = names.index(worst)
        names.pop(idx)
        X = np.delete(X, idx, axis=1)
    info = {"flagged_pairs": flagged, "dropped": dropped,
            "final_vifs": {k: float(v) for k, v in vifs.items()}}
    return names, info


def drop_correlated_features(df_train: pd.DataFrame, feature_names: List[str],
                             corr_threshold: float, vif_cutoff: float) -> Tuple[List[str], Dict]:
    """Median-impute the training features and run the collinearity screen."""
    # The VIF needs complete data, so missing values are median-imputed for this screen only
    X = SimpleImputer(strategy="median").fit_transform(df_train[feature_names].values).astype(float)
    names, info = _collinearity_screen(X, feature_names, corr_threshold, vif_cutoff)
    return names, info
