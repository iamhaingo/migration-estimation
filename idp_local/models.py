"""Sections 10–12: trainers, hold-out bootstrap, leave-countries-out CV, selection."""

from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import optuna
import xgboost as xgb
from optuna.integration import XGBoostPruningCallback
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config
from .core import ModelResults, SplitDataset, TARGET_LABEL, to_persons
from .splits import _cv_groups

__all__ = ["train_ridge", "train_xgboost", "train_random_forest", "ensemble_test_pred", "compute_bootstrap_distributions", "cross_validate_iso3", "evaluate_iso3_cv", "select_best_model"]


def _rmse(y_true, y_pred) -> float:
    return mean_squared_error(y_true, y_pred) ** 0.5


def _fold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {"rmse": _rmse(y_true, y_pred), "mae": mean_absolute_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred)}


# XGBoost also gets the validation records so that it can stop early
def _fit_fold(est, X_tr, y_tr, X_va, y_va):
    if isinstance(est, xgb.XGBRegressor):
        est.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    else:
        est.fit(X_tr, y_tr)
    return est


def _run_cv(make_est: Callable, X: np.ndarray, y: np.ndarray,
            folds: list) -> Tuple[pd.DataFrame, np.ndarray, list]:
    """Fit one estimator per fold; return fold scores, out-of-fold predictions, models."""
    oof, scores, fitted = np.full(len(y), np.nan), [], []
    for tr, va in folds:
        est = _fit_fold(make_est(), X[tr], y[tr], X[va], y[va])
        oof[va] = est.predict(X[va])
        scores.append(_fold_metrics(y[va], oof[va]))
        fitted.append(est)
    return pd.DataFrame(scores), oof, fitted


def _design(split: SplitDataset, feature_names: List[str]):
    """Standardise features on the training split; return scaler, X_train, X_test."""
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(split.df_train[feature_names].values)
    return scaler, X_tr, scaler.transform(split.df_test[feature_names].values)


def _results(name, family, feature_names, design, cv, oof, fitted, params,
             evaluation) -> ModelResults:
    """Pack a trained family into ModelResults."""
    scaler, X_tr, X_te = design
    evaluation = {**evaluation, "oof_coverage": float(np.isfinite(oof).mean())}
    return ModelResults(name, family, list(feature_names), scaler, X_tr, X_te, cv, oof,
                        fitted, params, evaluation)


_MEDIAN_IMPUTED = "median imputation, fitted within each fold"


def train_ridge(split: SplitDataset, cfg: Config, feature_names: List[str],
                name: str) -> ModelResults:
    """Ridge regression (alpha = 1) with in-fold median imputation."""
    design = _design(split, feature_names)
    # The imputer sits inside the pipeline, so the medians are learned on each fold's training part
    # only (no leakage from the validation records)
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("ridge", Ridge(alpha=1.0))])
    cv, oof, fitted = _run_cv(lambda: clone(pipe), design[1], split.y_train, split.month_folds)
    return _results(name, "ridge", feature_names, design, cv, oof, fitted, {"alpha": 1.0}, {
        "tuning": "none (alpha = 1.0 fixed)", "tuned_on_cv_folds": False,
        "early_stopping": None, "early_stopping_on_scored_fold": False,
        "missing_values": _MEDIAN_IMPUTED})


def train_xgboost(split: SplitDataset, cfg: Config, feature_names: List[str],
                  name: str) -> ModelResults:
    """XGBoost tuned with Optuna on the CV folds, early-stopped per fold."""
    design = _design(split, feature_names)
    X_tr, y = design[1], split.y_train

    def objective(trial):
        params = dict(
            objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
            max_depth=trial.suggest_int("max_depth", 3, 8),
            learning_rate=trial.suggest_float("learning_rate", 5e-3, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
            gamma=trial.suggest_float("gamma", 1e-8, 1.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True))
        res = xgb.cv(params, xgb.DMatrix(X_tr, label=y), num_boost_round=1000,
                     folds=split.month_folds, early_stopping_rounds=30,
                     callbacks=[XGBoostPruningCallback(trial, "test-rmse")],
                     seed=cfg.random_state, verbose_eval=False)
        return float(res["test-rmse-mean"].iloc[-1])

    # Median pruning stops a trial when it does worse than the median of the earlier trials at the
    # same step
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(multivariate=True, n_startup_trials=20,
                                           seed=cfg.random_state),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=10))
    study.optimize(objective, n_trials=cfg.n_optuna_trials, show_progress_bar=True, n_jobs=1)
    best = {"objective": "reg:squarederror", "n_estimators": 1000, **study.best_params}
    cv, oof, fitted = _run_cv(
        lambda: xgb.XGBRegressor(**best, early_stopping_rounds=30,
                                 random_state=cfg.random_state, tree_method="hist"),
        X_tr, y, split.month_folds)
    # Average number of trees kept by early stopping across the folds; stored as n_estimators and
    # reused for the SHAP refit
    n_trees = int(np.mean([m.best_iteration + 1 for m in fitted]))
    return _results(name, "xgb", feature_names, design, cv, oof, fitted,
                    {**best, "n_estimators": n_trees}, {
        "tuning": f"Optuna TPE, {cfg.n_optuna_trials} trials, scored by xgb.cv on the "
                  "CV folds",
        "tuned_on_cv_folds": True,
        "early_stopping": "30 rounds on each fold's validation records",
        "early_stopping_on_scored_fold": True,
        "missing_values": "native (learned default direction)"})


def train_random_forest(split: SplitDataset, cfg: Config, feature_names: List[str],
                        name: str) -> ModelResults:
    """Random Forest tuned with Optuna + Hyperband on one inner grouped split."""
    design = _design(split, feature_names)
    X_tr, y = design[1], split.y_train
    # One month-grouped inner split used for tuning (the first of five stratified folds)
    in_tr, in_va = next(StratifiedGroupKFold(n_splits=5, shuffle=True,
                                             random_state=cfg.random_state)
                        .split(X_tr, split.strat_labels, groups=_cv_groups(split.df_train)))
    imp = SimpleImputer(strategy="median").fit(X_tr[in_tr])
    X_t, X_v = imp.transform(X_tr[in_tr]), imp.transform(X_tr[in_va])

    # Grow the forest in steps of 25 trees (warm start) and report the RMSE after each step, so
    # Hyperband can stop weak trials early
    def objective(trial):
        rf = RandomForestRegressor(
            max_depth=trial.suggest_int("max_depth", 3, 20),
            max_features=trial.suggest_float("max_features", 0.3, 1.0),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            n_estimators=25, warm_start=True, random_state=cfg.random_state, n_jobs=-1)
        for step in range(25, 201, 25):
            rf.set_params(n_estimators=step).fit(X_t, y[in_tr])
            rmse = _rmse(y[in_va], rf.predict(X_v))
            trial.report(rmse, step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return rmse

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(multivariate=True, n_startup_trials=20,
                                           seed=cfg.random_state),
        pruner=optuna.pruners.HyperbandPruner(min_resource=25, max_resource=200,
                                              reduction_factor=2))
    study.optimize(objective, n_trials=cfg.n_optuna_trials, show_progress_bar=True, n_jobs=1)
    best = {**study.best_params, "n_estimators": 500}
    pipe = lambda: Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("rf", RandomForestRegressor(**best, random_state=cfg.random_state,
                                                          n_jobs=-1))])
    cv, oof, fitted = _run_cv(pipe, X_tr, y, split.month_folds)
    return _results(name, "rf", feature_names, design, cv, oof, fitted, best, {
        "tuning": f"Optuna TPE + Hyperband, {cfg.n_optuna_trials} trials, on one inner "
                  "split of the training records, grouped as the CV (which CV also scores)",
        "tuned_on_cv_folds": True,
        "early_stopping": None, "early_stopping_on_scored_fold": False,
        "missing_values": _MEDIAN_IMPUTED})


# Each family is trained twice, with and without the satellite features
_FAMILIES: Dict[str, Tuple[str, Callable[..., ModelResults]]] = {
    "ridge": ("Ridge",         train_ridge),
    "rf":    ("Random Forest", train_random_forest),
    "xgb":   ("XGBoost",       train_xgboost),
}


def _suite(models: Dict[str, ModelResults]) -> Tuple[ModelResults, ...]:
    """The six fits in plotting order: (Model A, Model B) for each family."""
    return tuple(models[k] for fam in _FAMILIES for k in (f"{fam}_ns", fam))


def ensemble_test_pred(r: ModelResults) -> np.ndarray:
    """Hold-out prediction: mean of the fold models (cached on the result)."""
    if r.test_pred is None:
        r.test_pred = np.mean([m.predict(r.X_test) for m in r.fitted_models], axis=0)
    return r.test_pred


def _log_raw_metrics(y_log: np.ndarray, pred_log: np.ndarray) -> dict:
    """Hold-out metrics on the log1p scale and in persons."""
    # Back-transform to persons for the raw-scale metrics (predictions are capped, observations are
    # not)
    ye, pe = to_persons(y_log, clip=False), to_persons(pred_log)
    err = np.abs(ye - pe)
    return {"rmse_log": _rmse(y_log, pred_log), "mae_log": mean_absolute_error(y_log, pred_log),
            "r2_log": r2_score(y_log, pred_log), "rmse_raw": _rmse(ye, pe),
            "mae_raw": float(err.mean()), "medae_raw": float(np.median(err)),
            "r2_raw": r2_score(ye, pe)}


def _bootstrap_draws(split: SplitDataset, cfg: Config) -> Tuple[List[np.ndarray], dict]:
    """Record-level bootstrap index draws over the hold-out set."""
    rng = np.random.default_rng(cfg.random_state)
    n = len(split.y_test)
    # The same index draws are used for every model, so their bootstrap distributions can be
    # compared draw by draw
    draws = list(rng.integers(0, n, size=(cfg.n_boot, n)))
    return draws, {"unit": "record", "n_units": n, "n_boot": cfg.n_boot}


def compute_bootstrap_distributions(models: Dict[str, ModelResults], split: SplitDataset,
                                    cfg: Config) -> Tuple[Dict[str, Dict[str, np.ndarray]], dict]:
    """Bootstrap RMSE, MAE and R² of every model on the hold-out set."""
    draws, meta = _bootstrap_draws(split, cfg)
    y = split.y_test
    boot = {}
    for tag, r in models.items():
        err = ensemble_test_pred(r) - y
        out = {"rmse": np.empty(len(draws)), "mae": np.empty(len(draws)), "r2": np.empty(len(draws))}
        for b, idx in enumerate(draws):
            e, yb = err[idx], y[idx]
            ss_res, ss_tot = float((e ** 2).sum()), float(((yb - yb.mean()) ** 2).sum())
            out["rmse"][b] = np.sqrt(ss_res / len(idx))
            out["mae"][b] = np.abs(e).mean()
            out["r2"][b] = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        boot[tag] = out
    return boot, meta


def cross_validate_iso3(r: ModelResults, split: SplitDataset) -> Tuple[pd.DataFrame, dict]:
    """Refit one model on the leave-countries-out folds."""
    # Clone a fitted fold model: same hyperparameters, refitted from scratch on the country folds
    # (no re-tuning)
    cv, oof, _ = _run_cv(lambda: clone(r.fitted_models[0]), r.X_train, split.y_train,
                         split.country_folds)
    ok = np.isfinite(oof)
    return cv, _fold_metrics(split.y_train[ok], oof[ok])


def evaluate_iso3_cv(models: Dict[str, ModelResults], split: SplitDataset) -> dict:
    """Leave-countries-out CV for every model."""
    per_model = {}
    for tag, r in models.items():
        cv, oof = cross_validate_iso3(r, split)
        per_model[tag] = {"cv": cv, "oof": oof}
    n_iso3 = int(split.df_train["ISO3"].nunique())
    return {"folds_n": len(split.country_folds), "n_iso3": n_iso3, "per_model": per_model}


def select_best_model(models: Dict[str, ModelResults], split: SplitDataset) -> Tuple[str, dict]:
    """Pick the Model B family with the highest hold-out R²."""
    # Only the satellite-augmented (Model B) fits compete; the no-satellite baselines are kept for
    # comparison
    r2 = {fam: float(r2_score(split.y_test, ensemble_test_pred(models[fam]))) for fam in _FAMILIES}
    best = max(r2, key=r2.get)
    return best, {"criterion": f"highest hold-out R² ({TARGET_LABEL}) among the Model B fits",
                  "candidates": r2, "chosen": best}
