"""Section 3: run notes, target scale, seeds, data containers."""

import datetime
import os
import random
from dataclasses import dataclass
from typing import List, Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

__all__ = ["TARGET_LABEL", "TARGET_AXIS", "to_persons", "RawDataset", "SplitDataset", "ModelResults"]


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _note(notes: List[dict], level: str, stage: str, message: str) -> None:
    """Record a run note (shown in the report); print it if it is a warning."""
    notes.append({"level": level, "stage": stage, "message": message, "time": _now()})
    if level == "warn":
        print(f"  [{level}] {stage}: {message}")


# The target is log1p(displaced persons); predictions are capped at e^20 (about 485 million persons)
# so that back-transforming them cannot overflow
TARGET_LABEL = "log1p"
TARGET_AXIS  = "log1p(displaced persons)"
_LOG_CAP     = 20.0
_PERSON_CAP  = float(np.expm1(_LOG_CAP))


def to_persons(z, *, clip: bool = True) -> np.ndarray:
    """Back-transform log1p predictions to persons, capping at exp(_LOG_CAP)."""
    z = np.asarray(z, dtype=float)
    return np.expm1(np.clip(z, None, _LOG_CAP) if clip else z)


def _pin_global_seeds(seed: int) -> None:
    """Fix Python, NumPy and BLAS-thread settings so runs are reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    # One BLAS/OpenMP thread: multi-threaded linear algebra can change floating-point results
    # between runs
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class RawDataset:
    """The modelling table: one row per displacement record, with geometry."""
    gdf: gpd.GeoDataFrame


@dataclass
class SplitDataset:
    """Hold-out split plus the two sets of CV folds used on the training part."""
    df_train:      pd.DataFrame
    df_test:       pd.DataFrame
    y_train:       np.ndarray
    y_test:        np.ndarray
    # Target quintile of each training record, then the folds as (train, validation) index arrays
    strat_labels:  np.ndarray
    month_folds:   list
    country_folds: list


@dataclass
class ModelResults:
    """One fitted model family on one feature set: folds, predictions, metrics, SHAP."""
    name:          str
    family:        str
    feature_names: List[str]
    # Fitted on the training split; X_train and X_test are standardised
    scaler:        StandardScaler
    X_train:       np.ndarray
    X_test:        np.ndarray
    cv_scores:     pd.DataFrame
    oof_preds:     np.ndarray
    fitted_models: list
    params:        dict
    evaluation:    dict
    # Filled in later: hold-out prediction of the fold ensemble, then SHAP values and their
    # diagnostics (selected model only)
    test_pred:     Optional[np.ndarray] = None
    shap_values:   Optional[np.ndarray] = None
    shap_meta:     Optional[dict]       = None
