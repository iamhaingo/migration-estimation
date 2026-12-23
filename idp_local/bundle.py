"""Section 22: report bundle (<run_dir>/report_bundle.pkl) for report.ipynb."""

import dataclasses
import datetime
import hashlib
import json
import os
import pickle
import sys
from importlib import metadata
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import pycountry
import pycountry_convert as pc
from sklearn.impute import SimpleImputer

from .config import Config
from .core import ModelResults, TARGET_AXIS, TARGET_LABEL, _PERSON_CAP, _now, to_persons
from .splits import CV_GROUPING, _cv_groups
from .models import _FAMILIES, _fold_metrics, _log_raw_metrics, ensemble_test_pred
from .attribution import _MODALITY_BLOCKS, _SATELLITE_BLOCKS, summarize_shap_dependence
from .figures import _feat_label
from .pipeline import _RUN_RECORDS

__all__ = ["REPORT_BUNDLE_VERSION", "REPORT_BUNDLE_NAME", "validate_bundle", "build_report_bundle", "save_report_bundle"]


REPORT_BUNDLE_VERSION = 3
REPORT_BUNDLE_NAME    = "report_bundle.pkl"
_BUNDLE_TYPES: Dict[str, type] = {
    "bundle_version": int, "created": str, "run_tag": str, "run_dir": str,
    "config": dict, "target": dict, "families": dict, "model_order": list,
    "models": dict, "best_tag": str, "selection": dict, "sat_features": list,
    "ns_features": list, "hyperparams": dict, "collinearity": dict, "iso3_cv": dict,
    "block_perm": dict, "shap": dict, "y_train": np.ndarray, "y_test": np.ndarray,
    "df_train": pd.DataFrame, "df_test": pd.DataFrame, "dataset": pd.DataFrame,
    "vocab": dict, "provenance": dict, "split_meta": dict, "cv_design": dict,
    "evaluation": dict, "bootstrap_meta": dict, "stage_meta": dict,
    "run_notes": list, "case_studies": dict, "manifest": dict,
}
_BUNDLE_SUBKEYS: Dict[str, Tuple[str, ...]] = {
    "target":         ("short_label", "person_cap", "test_quintile_edges",
                       "test_quintile_edges_persons"),
    "selection":      ("criterion", "candidates", "chosen"),
    "hyperparams":    ("xgb", "xgb_best_iters", "rf"),
    "collinearity":   ("flagged_pairs", "dropped", "final_vifs"),
    "iso3_cv":        ("folds_n", "n_iso3"),
    "block_perm":     ("model", "baseline_rmse", "deltas"),
    "shap":           ("values", "feature_names", "sat_features", "dependence", "meta"),
    "vocab":          ("feature_labels", "feature_sources", "modality_blocks",
                       "satellite_blocks", "iso3_to_region"),
    "provenance":     ("run", "outputs_source", "config_drift", "config_hash", "python",
                       "inputs", "packages"),
    "split_meta":     ("declared", "measured"),
    "cv_design":      ("cv", "country"),
    "bootstrap_meta": ("unit", "n_units", "n_boot"),
}
_MODEL_KEYS = ("tag", "name", "family", "set", "feature_names", "test_pred", "test_metrics",
               "cv_scores", "oof_metrics", "boot", "iso3_cv")
_SPLIT_COLUMNS = ("event_id", "ISO3", "Start date", "disaster_type", "target",
                  "distributed_figure")
_FRAME_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "df_train": _SPLIT_COLUMNS + ("centroid_ok",),
    "df_test":  _SPLIT_COLUMNS,
    "dataset":  _SPLIT_COLUMNS + ("event_year",),
}


def validate_bundle(B: Dict) -> List[dict]:
    """Structural checks of the bundle (keys, types, columns); soundness checks live in report.ipynb."""
    probs: List[dict] = []
    def err(check: str, detail: str) -> None:
        probs.append({"level": "error", "check": check, "detail": detail})
    # The later checks index into these keys, so stop here if any is missing or has the wrong type
    for k, t in _BUNDLE_TYPES.items():
        if k not in B:
            err("bundle keys", f"`{k}` is missing")
        elif not isinstance(B[k], t):
            err("bundle types", f"`{k}` is {type(B[k]).__name__}, not {t.__name__}")
    if probs:
        return probs
    if B["bundle_version"] != REPORT_BUNDLE_VERSION:
        err("bundle version", f"{B['bundle_version']} ≠ {REPORT_BUNDLE_VERSION}")
    for k, subs in _BUNDLE_SUBKEYS.items():
        miss = [s for s in subs if s not in B[k]]
        if miss:
            err("bundle keys", f"`{k}` lacks {miss}")
    if "holdout_group" not in B["split_meta"].get("declared", {}):
        err("bundle keys", "`split_meta.declared` lacks `holdout_group`")
    for name, cols in _FRAME_COLUMNS.items():
        miss = [c for c in cols if c not in B[name].columns]
        if miss:
            err("frame columns", f"`{name}` lacks {miss}")
    models = B["models"]
    if set(B["model_order"]) != set(models):
        err("model records", "`model_order` and `models` list different model sets")
    for t, m in models.items():
        miss = [k for k in _MODEL_KEYS if k not in m]
        if miss:
            err("model records", f"`{t}` lacks {miss}")
        if t not in B["evaluation"]:
            err("model records", f"no evaluation record for `{t}`")
    best = B["best_tag"]
    if best not in models or models[best].get("set") != "B":
        err("selection", f"best_tag `{best}` is not a Model B fit")
    elif B["selection"].get("chosen") != best:
        err("selection", f"selection chose `{B['selection'].get('chosen')}`, best_tag is `{best}`")
    return probs


_FEATURE_SOURCES: Dict[str, str] = {
    "flood_area_km2": "Sentinel-1 GRD IW/VV `COPERNICUS/S1_GRD`, z < "
                      "`sar_z_threshold` vs. a `sar_baseline_days` baseline, "
                      "permanent water masked out (JRC GSW), 30 m",
    "pop_exposed": "Sentinel-1 flood mask × GHS-POP "
                   "`JRC/GHSL/P2023A/GHS_POP` (2025), 30 m",
    "ntl_deficit_acute": "Black Marble C2 `VNP46A2` + `VJ146A2` (non-gap-filled, "
                         "QF = 0, cloud/snow masked) × GHS-POP on the native "
                         "15″ grid: Σpop·(base − post) / Σpop·base over pixels "
                         "with ≥ `ntl_min_valid_nights` clean nights, days 0–10, "
                         "minus the same `ntl_placebo_offset_days` earlier "
                         "(`attach_ntl_deficit()`)",
    "ntl_deficit_persistent": "as above, days `ntl_persistent_start_day`–"
                              "`ntl_persistent_end_day` (`attach_ntl_deficit()`)",
    "peak_precip_event": "IMERG V07 `NASA/GPM_L3/IMERG_V07`, max over the "
                         "event window, 11 km",
    "accum_precip_event": "IMERG V07 half-hourly sum × 0.5 → mm "
                          "(`engineer_features()`), 11 km",
    "antecedent_precip_30d": "IMERG V07 sum over the 30 d before onset × 0.5 "
                             "→ mm (`engineer_features()`), 11 km",
    "peak_wind_event": "ERA5-Land `ECMWF/ERA5_LAND/HOURLY`, max 10 m wind "
                       "speed, 11 km",
    "mean_slope_deg": "SRTM `USGS/SRTMGL1_003` slope, AOI mean, 30 m",
    "mean_twi": "HydroSHEDS `WWF/HydroSHEDS/15ACC` flow accumulation over "
                "SRTM slope, AOI mean, 500 m",
    "built_surface_m2": "GHS-BUILT-S `JRC/GHSL/P2023A/GHS_BUILT_S` (2025), "
                        "AOI mean, 100 m",
    "infant_mortality_rate": "country-year lookup, `Config.imr_hdi_csv` "
                             "(`merge_imr_hdi()`)",
    "hdi": "country-year lookup, `Config.imr_hdi_csv` (`merge_imr_hdi()`)",
    "rwi_mean": "Relative Wealth Index raster `Config.rwi_tif`, AOI zonal "
                "mean (`merge_rwi()`)",
    "rwi_std": "Relative Wealth Index raster `Config.rwi_tif`, AOI zonal "
               "s.d. (`merge_rwi()`)",
    "disaster_type": "IDMC `Hazard type`, binarised by "
                     "`encode_disaster_type()`",
}
_CONTINENT_CODE_TO_NAME: dict[str, str] = {
    "AF": "Africa", "AS": "Asia", "EU": "Europe",
    "NA": "North America", "SA": "South America", "OC": "Oceania",
}


def _build_iso3_region_map() -> dict[str, str]:
    """ISO3 to continent name, for the report's region labels."""
    mapping: dict[str, str] = {}
    for country in pycountry.countries:
        try:
            code = pc.country_alpha2_to_continent_code(country.alpha_2)
            mapping[country.alpha_3] = _CONTINENT_CODE_TO_NAME.get(code, "Other")
        # Territories without a continent code are left out
        except (KeyError, AttributeError):
            pass
    return mapping


_ISO3_TO_REGION: dict[str, str] = _build_iso3_region_map()


def _to_plain(obj, _depth: int = 0):
    """Convert run objects to plain Python / NumPy / pandas for pickling."""
    # Stop at very deep (or self-referencing) structures
    if _depth > 12:
        return None
    if obj is None or isinstance(obj, (bool, int, float, str, bytes,
                                       np.generic, pd.Timestamp, pd.Timedelta,
                                       datetime.date, datetime.datetime)):
        return obj
    if isinstance(obj, np.ndarray):
        return obj if obj.dtype != object else _to_plain(obj.tolist(), _depth + 1)
    # GeoDataFrames become plain DataFrames without their geometry columns
    if isinstance(obj, gpd.GeoDataFrame):
        geo_cols = [c for c in obj.columns if isinstance(obj[c], gpd.GeoSeries)]
        return pd.DataFrame(obj.drop(columns=geo_cols))
    if isinstance(obj, gpd.GeoSeries):
        return None
    if isinstance(obj, (pd.DataFrame, pd.Series, pd.Index)):
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_plain(getattr(obj, f.name), _depth + 1)
                for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            # Drop entries whose value could not be converted, but keep values that really are None
            pv = _to_plain(v, _depth + 1)
            if pv is not None or v is None:
                out[k if isinstance(k, (str, int, float, bool, tuple)) else str(k)] = pv
        return out
    if isinstance(obj, (list, tuple, set)):
        items = [_to_plain(v, _depth + 1) for v in obj]
        return tuple(items) if isinstance(obj, tuple) else items
    return None


def _plain_df(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Copy the listed columns (those present) into a plain DataFrame."""
    keep = [c for c in cols if c in df.columns]
    return pd.DataFrame({c: df[c].to_numpy() for c in keep}, index=df.index)


def _dir_listing(d: str) -> Optional[List[Tuple[str, int]]]:
    """File names and sizes in a folder."""
    if not os.path.isdir(d):
        return None
    rows = []
    for fname in sorted(os.listdir(d)):
        fp = os.path.join(d, fname)
        if os.path.isfile(fp):
            try:
                rows.append((fname, int(os.path.getsize(fp))))
            except OSError:
                rows.append((fname, -1))
    return rows


_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "shap", "optuna",
             "statsmodels", "geopandas")
_INPUT_FIELDS = ("final_data_parquet", "idu_parquet")


def _version(pkg: str) -> Optional[str]:
    """Installed version of a package, or None."""
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def _file_facts(path: Optional[str]) -> dict:
    """Path, size and modification time of an input file."""
    if not path or not os.path.exists(path):
        return {"path": path, "exists": False}
    st = os.stat(path)
    return {"path": path, "exists": True, "bytes": int(st.st_size),
            "modified": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")}


def _provenance(outputs: Dict, cfg: Config) -> dict:
    """Run times, config drift, Python and package versions, input files."""
    run_cfg, now_cfg = outputs["config"], dataclasses.asdict(cfg)
    return {
        "run": dict(outputs["run"]), "outputs_source": outputs.get("outputs_source", "—"),
        # Settings that differ between the saved run and the current Config (e.g. after reloading an
        # old run)
        "config_drift": sorted(k for k in run_cfg.keys() | now_cfg.keys()
                               if run_cfg.get(k) != now_cfg.get(k)),
        "config_hash": hashlib.sha1(json.dumps(run_cfg, sort_keys=True, default=str)
                                    .encode()).hexdigest()[:12],
        "python": sys.version.split()[0],
        "inputs": {k: _file_facts(run_cfg.get(k)) for k in _INPUT_FIELDS},
        "packages": {p: _version(p) for p in _PACKAGES}}


def _fold_layout(folds: list, df: pd.DataFrame, grouping: str, groups: np.ndarray) -> dict:
    """Fold sizes and how many events are split across folds."""
    fold_of = np.full(len(df), -1)
    for k, (_, va) in enumerate(folds):
        fold_of[va] = k
    events = df["event_id"].astype(str).to_numpy()
    per_event = pd.Series(fold_of).groupby(events).nunique()
    split_events = set(per_event.index[per_event > 1])
    return {"grouping": grouping, "n_folds": len(folds),
            "val_sizes": [int(len(va)) for _, va in folds],
            "groups_per_fold": [int(pd.unique(groups[va]).size) for _, va in folds],
            "events_split_across_folds": len(split_events),
            "records_in_split_events": int(np.isin(events, list(split_events)).sum())}


def _hyperparams(models: Dict[str, ModelResults]) -> dict:
    """Tuned hyperparameters of the XGBoost and Random Forest fits."""
    # Keep the listed keys; values that are not plain scalars are stored as text
    def plain(p: dict, keys: List[str]) -> dict:
        return {k: p.get(k) if isinstance(p.get(k), (type(None), bool, int, float, str))
                else str(p.get(k)) for k in keys}
    xgb_keys = ["max_depth", "learning_rate", "subsample", "colsample_bytree",
                "min_child_weight", "gamma", "reg_alpha", "reg_lambda", "n_estimators",
                "objective"]
    rf_keys = ["n_estimators", "max_depth", "max_features", "min_samples_split",
               "min_samples_leaf"]
    # Model B = satellite-augmented, Model A = no-satellite baseline (tag suffix _ns)
    pairs = {"B": "", "A": "_ns"}
    return {
        "xgb": {s: plain(models[f"xgb{x}"].fitted_models[0].get_params(), xgb_keys)
                for s, x in pairs.items()},
        "xgb_best_iters": {s: [int(m.best_iteration) + 1 for m in models[f"xgb{x}"].fitted_models]
                           for s, x in pairs.items()},
        "rf": {s: plain(models[f"rf{x}"].fitted_models[0].named_steps["rf"].get_params(), rf_keys)
               for s, x in pairs.items()}}


def build_report_bundle(outputs: Dict, cfg: Config) -> Dict:
    """Everything report.ipynb needs, as plain objects."""
    missing = [k for k in _RUN_RECORDS if k not in outputs]
    if missing:
        raise KeyError(f"outputs lacks the run records {missing}; re-run run_pipeline().")
    run_cfg, run_dir = outputs["config"], outputs["run_dir"]
    split, models, best_tag = outputs["split"], outputs["models"], outputs["best_tag"]
    best = models[best_tag]
    order = [t for fam in _FAMILIES for t in (f"{fam}_ns", fam)]
    iso = outputs["iso3_cv"]["per_model"]
    rows = {}
    for t in order:
        r = models[t]
        pred = np.asarray(ensemble_test_pred(r), dtype=float)
        ok = np.isfinite(r.oof_preds)
        rows[t] = {
            "tag": t, "name": r.name, "family": r.family,
            "set": "A" if t.endswith("_ns") else "B", "feature_names": list(r.feature_names),
            "test_pred": pred,
            "test_metrics": {k: float(v) for k, v in _log_raw_metrics(split.y_test, pred).items()},
            "cv_scores": r.cv_scores.reset_index(drop=True),
            "oof_metrics": {k: float(v) for k, v in
                            _fold_metrics(split.y_train[ok], r.oof_preds[ok]).items()},
            "boot": {k: np.asarray(v, dtype=float) for k, v in outputs["boot"][t].items()},
            "iso3_cv": {"cv": iso[t]["cv"].reset_index(drop=True),
                        "oof": {k: float(v) for k, v in iso[t]["oof"].items()}}}

    fn = list(best.feature_names)
    sat_dep = [f for f in fn if f not in set(run_cfg["features_no_satellite"])]
    dep = []
    if sat_dep:
        X_phys = SimpleImputer(strategy="median").fit_transform(split.df_train[fn].values)
        dep = summarize_shap_dependence(best.shap_values, X_phys.astype(float), fn, sat_dep)
        for d in dep:
            d["frac_imputed"] = float(split.df_train[d["feature"]].isna().mean())

    cols = list(dict.fromkeys(list(run_cfg["features"]) + list(_SPLIT_COLUMNS) + ["event_year"]))
    df_train = _plain_df(split.df_train, cols)
    # Flag the records whose centroid is usable for the maps (the geometry itself is not stored)
    cent = split.df_train.geometry.centroid
    df_train["centroid_ok"] = np.isfinite(cent.x.to_numpy()) & np.isfinite(cent.y.to_numpy())
    q = np.quantile(split.y_test, np.linspace(0, 1, 6))
    col = outputs["collinearity"]
    bp = outputs["block_perm"]
    return {
        "bundle_version": REPORT_BUNDLE_VERSION, "created": _now(),
        "run_dir": run_dir, "run_tag": os.path.basename(os.path.normpath(run_dir)),
        "config": _to_plain(run_cfg),
        "provenance": _provenance(outputs, cfg),
        "run_notes": list(outputs["run_notes"]),
        "target": {"name": "log1p", "short_label": TARGET_LABEL, "axis_label": TARGET_AXIS,
                   "person_cap": _PERSON_CAP, "test_quintile_edges": q,
                   "test_quintile_edges_persons": to_persons(q, clip=False)},
        "families": {fam: label for fam, (label, _) in _FAMILIES.items()},
        "model_order": order, "models": rows,
        "best_tag": best_tag, "selection": _to_plain(outputs["selection"]),
        "evaluation": {t: dict(models[t].evaluation) for t in order},
        "sat_features": list(outputs["sat_features"]),
        "ns_features": list(outputs["ns_features"]),
        "hyperparams": _hyperparams(models),
        "collinearity": {"flagged_pairs": [(str(a), str(b), float(r)) for a, b, r in col["flagged_pairs"]],
                         "dropped": {str(k): float(v) for k, v in col["dropped"]},
                         "final_vifs": {str(k): float(v) for k, v in col["final_vifs"].items()}},
        "split_meta": {
            "declared": {"holdout_group": None,
                         **{k: run_cfg[k] for k in ("test_size", "n_target_bins",
                                                    "random_state")}},
            "measured": {"n_train": len(split.df_train), "n_test": len(split.df_test)}},
        "cv_design": {
            "cv": _fold_layout(split.month_folds, split.df_train, CV_GROUPING,
                               _cv_groups(split.df_train)),
            "country": _fold_layout(split.country_folds, split.df_train, "`ISO3`",
                                    split.df_train["ISO3"].astype(str).to_numpy())},
        "bootstrap_meta": dict(outputs["boot_meta"]),
        "iso3_cv": {"folds_n": int(outputs["iso3_cv"]["folds_n"]),
                    "n_iso3": int(outputs["iso3_cv"]["n_iso3"])},
        "block_perm": {"model": bp["model"], "baseline_rmse": float(bp["baseline_rmse"]),
                       "deltas": {k: np.asarray(v, dtype=float) for k, v in bp["deltas"].items()}},
        "shap": {"values": np.asarray(best.shap_values, dtype=float), "feature_names": fn,
                 "sat_features": sat_dep, "dependence": dep, "meta": dict(best.shap_meta or {})},
        "y_train": np.asarray(split.y_train, dtype=float),
        "y_test": np.asarray(split.y_test, dtype=float),
        "df_train": df_train,
        "df_test": _plain_df(split.df_test, cols),
        "dataset": _plain_df(outputs["ds"].gdf, [
            "event_id", "Event ID", "ISO3", "Start date", "event_year", "admin3_gid",
            "disaster_type", "Hazard type", "target", "distributed_figure"]),
        "vocab": {
            "feature_labels": {f: _feat_label(f) for f in list(run_cfg["features"]) + ["target"]},
            "feature_sources": dict(_FEATURE_SOURCES),
            "modality_blocks": {k: list(v) for k, v in _MODALITY_BLOCKS.items()},
            "satellite_blocks": sorted(_SATELLITE_BLOCKS),
            "iso3_to_region": dict(_ISO3_TO_REGION)},
        "case_studies": _to_plain(outputs["case_studies"]),
        "stage_meta": _to_plain(outputs["stage_meta"]),
        "manifest": {label: {"path": d, "files": _dir_listing(d)} for label, d in (
            ("Run root", run_dir), ("Figures", os.path.join(run_dir, "plots")),
            ("Case-study results", os.path.join(run_dir, "stages")))},
    }


def save_report_bundle(outputs: Dict, cfg: Config, path: Optional[str] = None) -> str:
    """Validate the bundle and write <run_dir>/report_bundle.pkl."""
    B = build_report_bundle(outputs, cfg)
    # Problems are printed and stored in the bundle rather than raised: the report displays them
    B["validation"] = validate_bundle(B)
    for p in B["validation"]:
        print(f"  ✗ contract: {p['check']}: {p['detail']}")
    path = path or os.path.join(B["run_dir"], REPORT_BUNDLE_NAME)
    # Write to a temp file and rename it, so report.ipynb never reads a half-written bundle
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(B, fh, protocol=4)
    os.replace(path + ".tmp", path)
    print(f"Report bundle: {path}  ({os.path.getsize(path) / 2**20:.1f} MB, "
          f"{len(B['validation'])} contract problem(s)). Next: report.ipynb.")
    return path
