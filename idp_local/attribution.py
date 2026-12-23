"""Section 13: block permutation, SHAP values, SHAP dependence summary."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from .config import Config
from .core import ModelResults, SplitDataset, _note
from .models import _rmse, ensemble_test_pred

__all__ = ["compute_block_permutation", "ensure_shap", "summarize_shap_dependence"]


_MODALITY_BLOCKS: Dict[str, List[str]] = {
    "SAR (flood extent, exposed pop.)": ["flood_area_km2", "pop_exposed"],
    "NTL (light deficit)":              ["ntl_deficit_acute",
                                         "ntl_deficit_persistent"],
    "Precipitation (IMERG)":          ["peak_precip_event", "accum_precip_event",
                                       "antecedent_precip_30d"],
    "Wind (ERA5-Land)":               ["peak_wind_event"],
    "Terrain (TWI, built-up)":        ["mean_slope_deg", "mean_twi", "built_surface_m2"],
    "Socioeconomic (IMR, RWI)":       ["infant_mortality_rate", "hdi",
                                       "rwi_mean", "rwi_std"],
    "Hazard type":                    ["disaster_type"],
}
_SATELLITE_BLOCKS = {
    "SAR (flood extent, exposed pop.)", "NTL (light deficit)",
    "Precipitation (IMERG)", "Wind (ERA5-Land)",
    "Terrain (TWI, built-up)",
}
# Old block label to new one, for results saved by earlier runs
_BLOCK_RENAMES: Dict[str, str] = {"Terrain (slope, built-up)": "Terrain (TWI, built-up)"}


def _current_block_labels(obj):
    """Rename old block labels so outputs from earlier runs plot unchanged."""
    if isinstance(obj, pd.DataFrame):
        return obj.assign(block=obj["block"].replace(_BLOCK_RENAMES)) if "block" in obj else obj
    return {_BLOCK_RENAMES.get(k, k): v for k, v in obj.items()}


def compute_block_permutation(res: ModelResults, split: SplitDataset, cfg: Config) -> Dict:
    """Hold-out RMSE increase when each feature block is permuted."""
    rng = np.random.default_rng(cfg.random_state)
    base = _rmse(split.y_test, ensemble_test_pred(res))
    deltas: Dict[str, np.ndarray] = {}
    for block, feats in _MODALITY_BLOCKS.items():
        # Columns of this block that survived the collinearity filter
        cols = [res.feature_names.index(f) for f in feats if f in res.feature_names]
        if not cols:
            continue
        X = res.X_test.copy()
        d = np.empty(cfg.n_perm)
        for k in range(cfg.n_perm):
            # Shuffle the block's columns together (same row order for all of them): this breaks
            # their link with the target but keeps their relationship to each other
            X[:, cols] = res.X_test[rng.permutation(len(X))][:, cols]
            d[k] = _rmse(split.y_test, np.mean([m.predict(X) for m in res.fitted_models],
                                               axis=0)) - base
        deltas[block] = d
    return {"model": res.name, "baseline_rmse": base, "deltas": deltas}


def _impute(X: np.ndarray, med: np.ndarray) -> np.ndarray:
    """Replace NaNs by the given column medians."""
    return np.where(np.isnan(X), med, X)


def ensure_shap(res: ModelResults, split: SplitDataset, cfg: Config,
                notes: List[dict]) -> ModelResults:
    """Compute SHAP values on a median-imputed refit of the chosen model (once)."""
    if res.shap_values is not None:
        return res
    # SHAP explains one model refitted on the whole training split, not the fold ensemble. Missing
    # values are replaced by the training medians
    med = np.nanmedian(res.X_train, axis=0)
    X_tr, X_te, y = _impute(res.X_train, med), _impute(res.X_test, med), split.y_train
    if res.family == "ridge":
        model = Ridge(**res.params).fit(X_tr, y)
        explainer, label = shap.LinearExplainer(model, X_tr), "LinearExplainer, Ridge refit"
    elif res.family == "rf":
        # Cap the forest size to keep SHAP fast
        params = {**res.params, "n_estimators": min(res.params["n_estimators"], cfg.shap_rf_trees)}
        if params["n_estimators"] < res.params["n_estimators"]:
            _note(notes, "info", "shap", f"the SHAP-only Random Forest refit uses "
                  f"{params['n_estimators']} of {res.params['n_estimators']} trees")
        model = RandomForestRegressor(**params, random_state=cfg.random_state, n_jobs=-1).fit(X_tr, y)
        explainer, label = shap.TreeExplainer(model), "TreeExplainer, Random Forest refit"
    else:
        model = xgb.XGBRegressor(**res.params, random_state=cfg.random_state,
                                 tree_method="hist").fit(X_tr, y)
        explainer, label = shap.TreeExplainer(model), "TreeExplainer, XGBoost refit"
    # One row per training record, one column per feature, on the log1p scale
    sv = np.asarray(explainer.shap_values(X_tr), dtype=float)
    base = float(np.ravel(explainer.expected_value)[0])
    refit_test, ens_test = model.predict(X_te), ensemble_test_pred(res)
    res.shap_values = sv
    res.shap_meta = {
        "explainer": label, "data": "training split, median-imputed", "n_records": len(X_tr),
        "expected_value": base,
        "additivity_max_abs_err": float(np.max(np.abs(sv.sum(axis=1) + base - model.predict(X_tr)))),
        "refit_test_r2": float(r2_score(split.y_test, refit_test)),
        "ensemble_test_r2": float(r2_score(split.y_test, ens_test)),
        "refit_vs_ensemble_r2": float(r2_score(ens_test, refit_test))}
    return res


def _sat_feature_names(fn: List[str], cfg: Config) -> List[str]:
    """The satellite features among `fn`."""
    return [f for f in fn if f not in set(cfg.features_no_satellite)]


def _running_median(x: np.ndarray, y: np.ndarray, nbins: int = 12):
    """Binned running median of y against x (1st–99th percentile range)."""
    x_lo, x_hi = (float(v) for v in np.nanpercentile(x, [1, 99]))
    if x_hi <= x_lo:
        return None, None, (x_lo, x_hi)
    # Bins without data give NaN
    edges   = np.linspace(x_lo, x_hi, nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    med = np.array([float(np.median(y[(x >= a) & (x < b)]))
                    if np.any((x >= a) & (x < b)) else np.nan
                    for a, b in zip(edges[:-1], edges[1:])])
    return centers, med, (x_lo, x_hi)


def _dominant_interaction(X_phys: np.ndarray, y_shap: np.ndarray,
                          fi: int) -> Tuple[Optional[int], float]:
    """Feature whose values correlate most with a SHAP column."""
    others = [j for j in range(X_phys.shape[1]) if j != fi]
    if not others:
        return None, 0.0
    def _absr(j: int) -> float:
        a = X_phys[:, j]
        if np.std(a) < 1e-12 or np.std(y_shap) < 1e-12:
            return 0.0
        return abs(float(np.corrcoef(a, y_shap)[0, 1]))
    ci = max(others, key=_absr)
    return ci, _absr(ci)


def summarize_shap_dependence(sv: np.ndarray, X_phys: np.ndarray,
                              fn: List[str],
                              sat_feats: List[str]) -> List[dict]:
    """Shape, sign change and main interaction of each satellite feature's SHAP curve."""
    out: List[dict] = []
    order = sorted((fn.index(f) for f in sat_feats),
                   key=lambda i: -np.abs(sv[:, i]).mean())
    for fi in order:
        x, y = X_phys[:, fi], sv[:, fi]
        d: dict = {
            "feature":  fn[fi],
            "mean_abs": float(np.abs(y).mean()),
            "rho": (float(stats.spearmanr(x, y).correlation)
                    if np.std(x) > 1e-12 and np.std(y) > 1e-12 else float("nan")),
        }
        centers, med, (x_lo, x_hi) = _running_median(x, y)
        d["x_lo"], d["x_hi"] = x_lo, x_hi
        if centers is None:
            cs = ms = np.array([])
        else:
            keep   = np.isfinite(med)
            cs, ms = centers[keep], med[keep]
        d.update(x_zero=None, n_cross=0, pct_pos_below=None,
                 pct_pos_above=None, median_sign=None)
        if len(ms) >= 2:
            sgn   = np.sign(ms)
            cross = [k for k in range(len(ms) - 1) if sgn[k] * sgn[k + 1] < 0]
            d["n_cross"] = len(cross)
            if cross:
                k  = cross[0]
                # Linear interpolation of the first zero crossing
                x0 = cs[k] + (cs[k + 1] - cs[k]) * (0 - ms[k]) / (ms[k + 1] - ms[k])
                d["x_zero"] = float(x0)
                if np.any(x < x0):
                    d["pct_pos_below"] = float(100 * np.mean(y[x < x0] > 0))
                if np.any(x >= x0):
                    d["pct_pos_above"] = float(100 * np.mean(y[x >= x0] > 0))
            elif np.all(ms > 0):
                d["median_sign"] = "positive"
            elif np.all(ms < 0):
                d["median_sign"] = "negative"
        d["shape"], d["net_shift"] = "—", None
        if len(ms) >= 3:
            amp = float(ms.max() - ms.min())
            d["net_shift"] = float(ms[-1] - ms[0])
            dif  = np.diff(ms)
            # Monotonicity index: 1 when the curve only rises or only falls, near 0 when it goes
            # back and forth
            mono = abs(float(dif.sum())) / (float(np.abs(dif).sum()) + 1e-12)
            # Curves that move less than the noise level, or less than 15% of the mean |SHAP|, count
            # as flat
            noise_amp = 6.5 * float(np.std(y)) / max(np.sqrt(len(y) / 12.0), 1.0)
            if amp < max(noise_amp, 0.15 * (d["mean_abs"] + 1e-12)):
                d["shape"] = "≈ flat"
            elif mono >= 0.7:
                mid = len(ms) // 2
                r1, r2 = ms[mid] - ms[0], ms[-1] - ms[mid]
                # Saturating: the second half of the curve changes less than a quarter as much as
                # the first half
                sat = abs(r1) > 1e-12 and abs(r2) < 0.25 * abs(r1)
                d["shape"] = (("monotonic ↑" if dif.sum() > 0 else "monotonic ↓")
                              + (", saturating" if sat else ""))
            else:
                d["shape"] = "non-monotonic"
        # int_gap: mean SHAP where the interacting feature is at or above its median, minus the mean
        # below it
        d.update(int_feature=None, int_absr=None, int_gap=None)
        ci, absr = _dominant_interaction(X_phys, y, fi)
        if ci is not None:
            d["int_feature"], d["int_absr"] = fn[ci], absr
            hi = X_phys[:, ci] >= np.median(X_phys[:, ci])
            if 0 < hi.sum() < len(hi):
                d["int_gap"] = float(y[hi].mean() - y[~hi].mean())
        out.append(d)
    return out
