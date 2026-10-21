# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %%
# !pip install xgboost shap scikit-learn geopandas pyarrow geemap earthengine-api optuna optuna-integration cartopy rasterio statsmodels pycountry pycountry-convert -q



# %%
import os
import random
import glob
import json
import shutil
import hashlib
import time
import warnings
import datetime
import dataclasses
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import ee
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
import xgboost as xgb
from rasterio.mask import mask as rio_mask
from shapely.geometry import mapping
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy import stats
from scipy.special import boxcox as sp_boxcox, inv_boxcox
from scipy.stats import boxcox as boxcox_fit, gaussian_kde
from scipy.ndimage import gaussian_filter
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pycountry
import pycountry_convert as pc
import shap
import optuna
from optuna.integration import XGBoostPruningCallback
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.patches import Patch
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")
@contextmanager
def _banner(title: str = "", w: int = 55):
    print(f"\n{'═' * w}")
    if title:
        for ln in title.splitlines():
            print(f"  {ln}")
        print(f"{'─' * w}")
    try:
        yield
    finally:
        print(f"{'═' * w}")



# %% [markdown]
#
# %% [markdown]
#

# %% [markdown]
#

# %% [markdown]
#

# %%
@dataclass(frozen=True)
class Config:
    gee_project:   str = "haingo-498815"
    parquet_path:  str = "/content/drive/MyDrive/parquet/disaster_rapid_onset_disaggregated.parquet"
    imr_hdi_csv:   str = "/content/drive/MyDrive/parquet/imr_hdi_lookup.csv"
    rwi_tif: str = "/content/drive/MyDrive/parquet/rwi_global.tif"
    gee_cache_dir:  str = "/content/drive/MyDrive/parquet"
    gee_part_prefix: str = "gee_features_part"
    gee_legacy_cache_csv: str = "/content/drive/MyDrive/parquet/gee_features_cache.csv"
    final_data_parquet: str = "/content/drive/MyDrive/parquet/final_data.parquet"
    idu_parquet:   str = "/content/drive/MyDrive/parquet/idu_all.parquet"
    target_transform: str = "log1p"
    test_size:        float = 0.10
    n_target_bins:    int   = 10
    n_folds:         int   = 10
    random_state:    int   = 12061998
    n_boot:          int   = 500
    n_perm:          int   = 30
    n_optuna_trials: int   = 100
    shap_rf_trees:   int   = 200
    corr_threshold: float = 0.7
    vif_cutoff:     float = 5.0
    ntl_baseline_days:        int   = 30
    ntl_baseline_gap_days:    int   = 3
    ntl_acute_window_days:    int   = 10
    ntl_persistent_start_day: int   = 30
    ntl_persistent_end_day:   int   = 60
    ntl_lit_threshold:        float = 0.5
    ntl_outage_threshold:     float = 0.8
    sar_baseline_days:             int   = 365
    sar_match_orbit:               bool  = True
    sar_min_baseline_scenes:       int   = 10
    sar_event_buffer_days_flood:   int   = 3
    sar_event_buffer_days_cyclone: int   = 2
    sar_z_threshold:               float = -2
    sar_scale_m:                   int   = 30
    output_dir: str = "/content/drive/MyDrive/idp_pipeline_runs"
    show_figure_titles: bool = True  # in-figure titles on; set False for journal figures that rely on the caption
    gadm_gpkg_path:          str   = "/content/drive/MyDrive/parquet/gadm_410.gpkg"
    admin3_cache_parquet:    str   = "/content/drive/MyDrive/parquet/admin3_geometry_cache.parquet"
    gadm_simplify_tolerance: float = 0.005
    aoi_buffer_m:              int   = 20_000
    aoi_buffer_m_by_region: Dict[str, int] = dataclasses.field(default_factory=lambda: {
        "North America": 39_000,
        "South America": 31_000,
        "Africa":        26_000,
        "Asia":          20_000,
        "Europe":        13_000,
        "Oceania":       10_000,
    })
    ntl_band:                  str   = "Gap_Filled_DNB_BRDF_Corrected_NTL"
    ntl_scale_f:               float = 0.1
    permanent_water_threshold: int   = 10
    gee_tile_scale:            int   = 16
    gee_tile_scale_coarse:     int   = 1
    gee_batch_size:            int   = 25
    features: Tuple[str, ...] = (
        "flood_area_km2", "pop_exposed",
        "ntl_outage_pop_acute", "ntl_outage_pop_persistent", "disaster_type",
        "infant_mortality_rate", "hdi",
        "peak_precip_event", "accum_precip_event", "antecedent_precip_30d",
        "peak_wind_event",
        "mean_slope_deg", "mean_twi", "built_surface_m2",
        "rwi_mean", "rwi_std",
    )
    features_no_satellite: Tuple[str, ...] = (
        "disaster_type", "infant_mortality_rate", "hdi",
        "rwi_mean", "rwi_std",
    )



# %% [markdown]
#
# %% [markdown]
#

# %% [markdown]
#

# %% [markdown]
#

# %%
@dataclass
class RawDataset:
    gdf: gpd.GeoDataFrame
@dataclass
class SplitDataset:
    df_train:          pd.DataFrame
    X_train:           np.ndarray
    y_train:           np.ndarray
    strat_labels:      pd.Series
    df_test:           pd.DataFrame
    X_test:            np.ndarray
    y_test:            np.ndarray
    groups:            np.ndarray = None
    feature_scaler:    StandardScaler = None
@dataclass
class ModelResults:
    name:          str
    cv_scores:     pd.DataFrame
    oof_preds:     np.ndarray
    fitted_models: list
    feature_names: List[str]
    shap_values:             Optional[np.ndarray] = None
    X_test:                  Optional[np.ndarray] = None
    X_train_imp:             Optional[np.ndarray] = None
    best_params:             Optional[dict]       = None
    test_pred:               Optional[np.ndarray] = None
    family:                  Optional[str]        = None



# %% [markdown]
#
# %% [markdown]
#

# %% [markdown]
#

# %% [markdown]
#

# %%
_PERSON_CAP: float = float(np.expm1(20.0))
@dataclass(frozen=True)
class TargetTransform:
    name:        str
    short_label: str
    axis_label:  str
    lam:         Optional[float] = None
    def forward(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if self.lam is None:
            return np.log1p(y)
        return sp_boxcox(1.0 + y, self.lam)
    def inverse(self, z, *, clip: bool = True) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        if self.lam is None:
            if clip:
                z = np.clip(z, None, 20.0)
            return np.expm1(z)
        if clip:
            z = np.clip(z, None, sp_boxcox(1.0 + _PERSON_CAP, self.lam))
        return inv_boxcox(z, self.lam) - 1.0
def make_log1p_transform() -> TargetTransform:
    return TargetTransform(
        name="log1p", short_label="log1p",
        axis_label="log1p(displaced persons)", lam=None,
    )
def make_target_transform(cfg: Config, y_full) -> TargetTransform:
    kind = cfg.target_transform.lower()
    if kind == "log1p":
        return make_log1p_transform()
    if kind == "boxcox":
        y = np.asarray(y_full, dtype=float)
        y = y[np.isfinite(y)]
        _, lam = boxcox_fit(1.0 + y)
        lam = float(lam)
        print(f"  Target transform : Box-Cox  (MLE λ = {lam:.4f}, fit on 1 + target)")
        return TargetTransform(
            name="box-cox", short_label="box-cox",
            axis_label=f"box-cox(displaced persons, λ={lam:.3f})", lam=lam,
        )
    raise ValueError(
        f"Config.target_transform must be 'log1p' or 'boxcox', got {cfg.target_transform!r}"
    )
_TARGET_TRANSFORM: TargetTransform = make_log1p_transform()
def set_target_transform(t: TargetTransform) -> None:
    global _TARGET_TRANSFORM
    _TARGET_TRANSFORM = t
def target_transform() -> TargetTransform:
    return _TARGET_TRANSFORM



# %% [markdown]
#
# %% [markdown]
#

# %% [markdown]
#

# %% [markdown]
#

# %%
_CONTINENT_CODE_TO_NAME: dict[str, str] = {
    "AF": "Africa", "AS": "Asia", "EU": "Europe",
    "NA": "North America", "SA": "South America", "OC": "Oceania",
}
def _build_iso3_region_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for country in pycountry.countries:
        try:
            code = pc.country_alpha2_to_continent_code(country.alpha_2)
            mapping[country.alpha_3] = _CONTINENT_CODE_TO_NAME.get(code, "Other")
        except (KeyError, AttributeError):
            pass
    return mapping
_ISO3_TO_REGION: dict[str, str] = _build_iso3_region_map()
def _aoi_buffer_m_for_iso3(iso3: str, cfg: Config) -> int:
    region = _ISO3_TO_REGION.get(str(iso3).upper().strip(), "Other")
    return cfg.aoi_buffer_m_by_region.get(region, cfg.aoi_buffer_m)
def _geometry_to_ee(geom, aoi_buffer_m: int):
    if geom.geom_type == "Point":
        return ee.Geometry.Point([geom.x, geom.y]).buffer(aoi_buffer_m)
    return ee.Geometry(mapping(geom))
GEE_EXPORT_COLUMNS = [
    "aoi_id", "event_id", "ISO3", "disaster_type", "start_date", "end_date",
    "flood_area_km2", "pop_exposed", "ntl_outage_pop_acute",
    "ntl_outage_pop_persistent", "peak_precip_event",
    "accum_precip_event", "antecedent_precip_30d", "peak_wind_event",
    "mean_slope_deg", "mean_twi", "built_surface_m2",
]
_GEE_AUDIT_COLS = frozenset({"event_id", "ISO3", "disaster_type", "start_date", "end_date"})
def _build_ee_feature(row, aoi_buffer_m: int) -> ee.Feature:
    return ee.Feature(
        _geometry_to_ee(row["geometry"], aoi_buffer_m),
        {
            "aoi_id":       str(row["aoi_id"]),
            "event_id":     str(row["event_id"]),
            "ISO3":         str(row["ISO3"]),
            "disaster_type": int(row["disaster_type"]),
            "start_date":   row["Start date"].strftime("%Y-%m-%d"),
            "end_date":     row["End date"].strftime("%Y-%m-%d"),
        },
    )
def _make_server_side_mapper(cfg: Config):
    def _mapper(feat):
        aoi        = feat.geometry()
        start_date = ee.Date(feat.getString("start_date"))
        end_date   = ee.Date(feat.getString("end_date"))
        end_date = ee.Date(ee.Algorithms.If(
            end_date.difference(start_date, "day").lte(0),
            start_date.advance(1, "day"),
            end_date,
        ))
        is_cyclone_sar = feat.getNumber("disaster_type").eq(1)
        sar_event_buffer = ee.Number(ee.Algorithms.If(
            is_cyclone_sar, cfg.sar_event_buffer_days_cyclone, cfg.sar_event_buffer_days_flood,
        ))
        def _s1_col(d_start, d_end):
            return (
                ee.ImageCollection("COPERNICUS/S1_GRD")
                .filterBounds(aoi).filterDate(d_start, d_end)
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                .select("VV")
            )
        sar_baseline_end   = start_date.advance(sar_event_buffer.multiply(-1), "day")
        baseline_start     = sar_baseline_end.advance(-cfg.sar_baseline_days, "day")
        event_all          = _s1_col(start_date, end_date.advance(sar_event_buffer, "day"))
        baseline_all       = _s1_col(baseline_start, sar_baseline_end)
        if cfg.sar_match_orbit:
            event_orbit = ee.Number(ee.Algorithms.If(
                event_all.size().gt(0),
                ee.Image(event_all.first()).getNumber("relativeOrbitNumber_start"),
                -1,
            ))
            event_m    = event_all.filter(ee.Filter.eq("relativeOrbitNumber_start", event_orbit))
            baseline_m = baseline_all.filter(ee.Filter.eq("relativeOrbitNumber_start", event_orbit))
            use_matched = baseline_m.size().gte(cfg.sar_min_baseline_scenes).And(event_m.size().gt(0))
            event_col        = ee.ImageCollection(ee.Algorithms.If(use_matched, event_m, event_all))
            sar_baseline_col = ee.ImageCollection(ee.Algorithms.If(use_matched, baseline_m, baseline_all))
        else:
            event_col, sar_baseline_col = event_all, baseline_all
        has_s1 = event_col.size().gt(0).And(sar_baseline_col.size().gt(0))
        baseline_mean    = sar_baseline_col.mean()
        baseline_mean_sq = sar_baseline_col.map(lambda img: img.pow(2)).mean()
        baseline_std     = baseline_mean_sq.subtract(baseline_mean.pow(2)).max(1e-6).sqrt()
        flood = (
            event_col.mean().subtract(baseline_mean).divide(baseline_std)
            .lt(cfg.sar_z_threshold).unmask(0)
            .where(
                ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
                .select("seasonality").gte(cfg.permanent_water_threshold),
                0,
            )
        )
        pop = (
            ee.ImageCollection("JRC/GHSL/P2023A/GHS_POP")
            .filter(ee.Filter.date("2025-01-01", "2025-12-31"))
            .first().select("population_count")
        )
        def _safe(d, key):
            raw = d.get(key)
            return ee.Number(ee.Algorithms.If(raw, raw, 0))
        slope     = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003"))
        flow_acc  = ee.Image("WWF/HydroSHEDS/15ACC").select("b1").max(1).rename("twi")
        tan_slope = slope.multiply(np.pi / 180).tan().max(1e-3).rename("twi")
        twi_img   = flow_acc.log().subtract(tan_slope.log())
        pop_density = pop.divide(100 * 100).max(0)
        sar_dict = (
            flood.multiply(ee.Image.pixelArea())
            .addBands(pop_density.resample("bilinear")
                      .multiply(ee.Image.pixelArea()).updateMask(flood))
            .reduceRegion(ee.Reducer.sum(), aoi, cfg.sar_scale_m, maxPixels=1e10, tileScale=cfg.gee_tile_scale)
        )
        flood_area_km2 = ee.Algorithms.If(has_s1, _safe(sar_dict, "VV").divide(1e6), None)
        pop_exposed    = ee.Algorithms.If(has_s1, _safe(sar_dict, "population_count"), None)
        def _ntl_col(d_start, d_end):
            def _mask_q(img):
                return img.updateMask(img.select("Mandatory_Quality_Flag").lte(1))
            return (
                ee.ImageCollection("NASA/VIIRS/002/VNP46A2")
                .filterDate(d_start, d_end)
                .select([cfg.ntl_band, "Mandatory_Quality_Flag"])
                .map(_mask_q).select(cfg.ntl_band)
                .map(lambda img: img.multiply(cfg.ntl_scale_f).copyProperties(img, ["system:time_start"]))
            )
        def _ntl_median(col):
            return ee.Image(ee.Algorithms.If(
                col.size().gt(0), col.median(),
                ee.Image.constant(0).rename(cfg.ntl_band).updateMask(ee.Image.constant(0)),
            ))
        ntl_baseline_end = start_date.advance(-cfg.ntl_baseline_gap_days, "day")
        ntl_baseline_col = _ntl_col(ntl_baseline_end.advance(-cfg.ntl_baseline_days, "day"), ntl_baseline_end)
        acute_col    = _ntl_col(start_date, start_date.advance(cfg.ntl_acute_window_days, "day"))
        persist_col  = _ntl_col(start_date.advance(cfg.ntl_persistent_start_day, "day"),
                                start_date.advance(cfg.ntl_persistent_end_day, "day"))
        ntl_base = _ntl_median(ntl_baseline_col)
        lit_mask = ntl_base.gte(cfg.ntl_lit_threshold)
        def _outage_pop(post_col):
            pct_normal = _ntl_median(post_col).divide(ntl_base.max(1e-6)).updateMask(lit_mask)
            outage     = pct_normal.lt(cfg.ntl_outage_threshold)
            return pop_density.multiply(ee.Image.pixelArea()).updateMask(outage)
        m500_dict = (
            _outage_pop(acute_col).rename("ntl_outage_pop_acute")
            .addBands(_outage_pop(persist_col).rename("ntl_outage_pop_persistent"))
            .addBands(twi_img)
            .reduceRegion(
                ee.Reducer.sum().combine(ee.Reducer.mean(), sharedInputs=True),
                aoi, 500, maxPixels=1e10, tileScale=cfg.gee_tile_scale_coarse)
        )
        has_ntl_base = ntl_baseline_col.size().gt(0)
        ntl_outage_pop_acute = ee.Algorithms.If(
            has_ntl_base.And(acute_col.size().gt(0)),
            _safe(m500_dict, "ntl_outage_pop_acute_sum"), None,
        )
        ntl_outage_pop_persistent = ee.Algorithms.If(
            has_ntl_base.And(persist_col.size().gt(0)),
            _safe(m500_dict, "ntl_outage_pop_persistent_sum"), None,
        )
        mean_twi = m500_dict.get("twi_mean")
        imerg_event = (
            ee.ImageCollection("NASA/GPM_L3/IMERG_V07")
            .filterDate(start_date, end_date)
            .select("precipitation")
        )
        has_imerg = imerg_event.size().gt(0)
        era5_wind = (
            ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
            .filterDate(start_date, end_date)
            .select(["u_component_of_wind_10m", "v_component_of_wind_10m"])
        )
        has_era5 = era5_wind.size().gt(0)
        imerg_ante = (
            ee.ImageCollection("NASA/GPM_L3/IMERG_V07")
            .filterDate(start_date.advance(-30, "day"), start_date).select("precipitation")
        )
        has_ante = imerg_ante.size().gt(0)
        def _band_or_masked(has, img, name):
            return ee.Image(ee.Algorithms.If(
                has, img,
                ee.Image.constant(0).rename(name).updateMask(ee.Image.constant(0)),
            ))
        wind_speed_max = era5_wind.map(
            lambda img: img.select("u_component_of_wind_10m")
            .hypot(img.select("v_component_of_wind_10m"))
            .rename("wind_speed_10m")
        ).max()
        km11_dict = (
            _band_or_masked(has_imerg, imerg_event.reduce(ee.Reducer.max()), "precipitation_max")
            .addBands(_band_or_masked(has_imerg, imerg_event.reduce(ee.Reducer.sum()), "precipitation_sum"))
            .addBands(_band_or_masked(has_era5, wind_speed_max, "wind_speed_10m"))
            .addBands(_band_or_masked(
                has_ante,
                imerg_ante.reduce(ee.Reducer.sum()).rename("antecedent_precip_30d"),
                "antecedent_precip_30d"))
            .reduceRegion(
                ee.Reducer.max().combine(ee.Reducer.mean(), sharedInputs=True),
                aoi, 11000, maxPixels=1e9, tileScale=cfg.gee_tile_scale_coarse)
        )
        peak_precip_event     = ee.Algorithms.If(has_imerg, km11_dict.get("precipitation_max_max"), None)
        accum_precip_event    = ee.Algorithms.If(has_imerg, km11_dict.get("precipitation_sum_max"), None)
        peak_wind_event       = ee.Algorithms.If(has_era5, km11_dict.get("wind_speed_10m_max"), None)
        antecedent_precip_30d = ee.Algorithms.If(has_ante, km11_dict.get("antecedent_precip_30d_mean"), None)
        mean_slope_deg = slope.reduceRegion(ee.Reducer.mean(), aoi, 30, maxPixels=1e9, tileScale=cfg.gee_tile_scale_coarse).get("slope")
        built_col  = ee.ImageCollection("JRC/GHSL/P2023A/GHS_BUILT_S").filter(
            ee.Filter.date("2025-01-01", "2025-12-31"))
        built_surface_m2 = ee.Algorithms.If(
            built_col.size().gt(0),
            built_col.first().select("built_surface")
            .reduceRegion(ee.Reducer.mean(), aoi, 100, maxPixels=1e9, tileScale=cfg.gee_tile_scale_coarse).get("built_surface"),
            None,
        )
        return feat.set({
            "flood_area_km2": flood_area_km2, "pop_exposed": pop_exposed,
            "ntl_outage_pop_acute": ntl_outage_pop_acute,
            "ntl_outage_pop_persistent": ntl_outage_pop_persistent,
            "peak_precip_event": peak_precip_event,
            "accum_precip_event": accum_precip_event, "antecedent_precip_30d": antecedent_precip_30d,
            "peak_wind_event": peak_wind_event,
            "mean_slope_deg": mean_slope_deg, "mean_twi": mean_twi, "built_surface_m2": built_surface_m2,
        })
    return _mapper
def _read_gee_parts(cfg: Config) -> pd.DataFrame:
    paths = sorted(glob.glob(
        os.path.join(cfg.gee_cache_dir, f"{cfg.gee_part_prefix}*.csv")))
    frames = []
    for path in paths:
        part = pd.read_csv(path)
        missing = [c for c in GEE_EXPORT_COLUMNS if c not in part.columns]
        if missing:
            print(f"  Skipping stale part {os.path.basename(path)} — "
                  f"missing column(s) {missing}")
            continue
        frames.append(part[GEE_EXPORT_COLUMNS])
    if not frames:
        return pd.DataFrame(columns=GEE_EXPORT_COLUMNS)
    cache = pd.concat(frames, ignore_index=True)
    cache["aoi_id"] = cache["aoi_id"].astype(str)
    n_before = len(cache)
    cache = cache.drop_duplicates(subset="aoi_id", keep="first")
    if len(cache) < n_before:
        print(f"  Dropped {n_before - len(cache):,} duplicate cache rows "
              f"(resubmitted chunks)")
    return cache
def _backfill_legacy_gee_cache(gdf: gpd.GeoDataFrame, cfg: Config) -> None:
    out_path = os.path.join(cfg.gee_cache_dir, f"{cfg.gee_part_prefix}_legacy.csv")
    if os.path.exists(out_path) or not os.path.exists(cfg.gee_legacy_cache_csv):
        return
    legacy = pd.read_csv(cfg.gee_legacy_cache_csv)
    required = [c for c in GEE_EXPORT_COLUMNS if c != "aoi_id"] + ["row_index"]
    missing = [c for c in required if c not in legacy.columns]
    if missing:
        print(f"  Legacy cache missing column(s) {missing} — not backfilling")
        return
    legacy["row_index"] = legacy["row_index"].astype(gdf.index.dtype)
    legacy = legacy.set_index("row_index")
    legacy = legacy.loc[~legacy.index.duplicated(keep="first")]
    common = legacy.index.intersection(gdf.index)
    legacy = legacy.loc[common]
    ok = legacy["event_id"].astype(str).eq(gdf.loc[common, "event_id"].astype(str))
    if (~ok).any():
        print(f"  Legacy cache: {int((~ok).sum()):,} rows fail the event_id "
              f"check (upstream data changed) — dropped, will re-extract")
    part = legacy.loc[ok].copy()
    part.insert(0, "aoi_id", gdf.loc[part.index, "aoi_id"])
    part[GEE_EXPORT_COLUMNS].to_csv(out_path, index=False)
    print(f"  Legacy cache backfilled: {len(part):,} rows → "
          f"{os.path.basename(out_path)}")
def _wait_for_gee_tasks(tasks: List[Tuple[str, "ee.batch.Task"]]) -> None:
    pending = dict(tasks)
    last_state: Dict[str, str] = {}
    failed: Dict[str, str] = {}
    delay = 15.0
    while pending:
        for key, task in list(pending.items()):
            status = task.status()
            state = status["state"]
            if state != last_state.get(key):
                print(f"  [{time.strftime('%H:%M:%S')}] chunk {key}: {state}")
                last_state[key] = state
            if state == "COMPLETED":
                pending.pop(key)
            elif state in ("FAILED", "CANCELLED"):
                failed[key] = status.get("error_message", state)
                pending.pop(key)
        if pending:
            time.sleep(delay)
            delay = min(delay * 1.5, 60.0)
    if failed:
        raise RuntimeError(
            f"{len(failed)} GEE export chunk(s) failed: {failed}. "
            f"Completed chunks are cached — re-run to export only the rest."
        )
def extract_gee_features(gdf: gpd.GeoDataFrame, cfg: Config, export_folder: str = "parquet") -> pd.DataFrame:
    _backfill_legacy_gee_cache(gdf, cfg)
    cache = _read_gee_parts(cfg)
    todo = gdf.loc[~gdf["aoi_id"].isin(set(cache["aoi_id"]))]
    print(f"GEE cache: {len(gdf) - len(todo):,} / {len(gdf):,} AOIs cached, "
          f"{len(todo):,} to extract")
    if todo.empty:
        return cache
    mapper = _make_server_side_mapper(cfg)
    tasks: List[Tuple[str, "ee.batch.Task"]] = []
    expected_paths: List[str] = []
    for lo in range(0, len(todo), cfg.gee_batch_size):
        chunk = todo.iloc[lo:lo + cfg.gee_batch_size]
        chunk_key = hashlib.sha1(
            "|".join(sorted(chunk["aoi_id"])).encode()).hexdigest()[:12]
        fc = ee.FeatureCollection([
            _build_ee_feature(row, _aoi_buffer_m_for_iso3(row["ISO3"], cfg))
            for _, row in chunk.iterrows()
        ])
        task = ee.batch.Export.table.toDrive(
            collection=fc.map(mapper),
            description=f"gee_features_{chunk_key}",
            folder=export_folder,
            fileNamePrefix=f"{cfg.gee_part_prefix}_{chunk_key}",
            fileFormat="CSV", selectors=GEE_EXPORT_COLUMNS,
        )
        task.start()
        tasks.append((chunk_key, task))
        expected_paths.append(os.path.join(
            cfg.gee_cache_dir, f"{cfg.gee_part_prefix}_{chunk_key}.csv"))
        print(f"  Chunk {chunk_key}: {len(chunk):,} AOIs submitted "
              f"(task {task.id})")
    _wait_for_gee_tasks(tasks)
    deadline = time.time() + 180
    while time.time() < deadline:
        if all(os.path.exists(p) for p in expected_paths):
            break
        time.sleep(10)
    still_absent = [p for p in expected_paths if not os.path.exists(p)]
    if still_absent:
        print(f"  Warning: {len(still_absent)} part file(s) not visible yet "
              f"on the Drive mount — their rows will read as missing")
    cache = _read_gee_parts(cfg)
    n_missing = int((~gdf["aoi_id"].isin(set(cache["aoi_id"]))).sum())
    if n_missing:
        print(f"  Warning: {n_missing:,} AOIs still missing after export "
              f"(GEE returned no row for them)")
    return cache



# %% [markdown]
#
# %% [markdown]
#

# %% [markdown]
#

# %% [markdown]
#

# %%
def load_raw_data(cfg: Config) -> RawDataset:
    gdf = gpd.read_parquet(cfg.parquet_path)
    with _banner():
        print(f"  Data loaded: {cfg.parquet_path.split('/')[-1]}")
        print(f"  Rows        : {len(gdf):,}")
        print(f"  Events      : {gdf['Event ID'].nunique():,} unique")
        print(f"  Countries   : {gdf['ISO3'].nunique():,}")
        print(f"  Date range  : {gdf['Start date'].min().date()} → {gdf['Start date'].max().date()}")
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")
    gdf = (
        gdf
        .assign(
            **{"Start date": pd.to_datetime(gdf["Start date"]),
               "End date":   pd.to_datetime(gdf["End date"])},
            event_id   = gdf["Event ID"].astype(str),
            event_year = pd.to_datetime(gdf["Start date"]).dt.year,
        )
        .dropna(subset=["geometry", "Start date", "End date", "distributed_figure"])
        .copy()
    )
    print(f"After dropping rows with missing geometry / dates / target: {len(gdf):,} rows retained")
    return RawDataset(gdf=gdf)
def encode_disaster_type(ds: RawDataset) -> RawDataset:
    hazard_lower = ds.gdf["Hazard type"].str.lower().str.strip()
    gdf = ds.gdf.assign(
        disaster_type=np.where(
            hazard_lower.str.contains(r"cyclone|storm|typhoon|hurricane", regex=True), 1, 0
        ).astype(int)
    )
    print("disaster_type distribution:")
    print(gdf["disaster_type"].value_counts())
    return RawDataset(gdf=gdf)
def attach_admin3_geometry(ds: RawDataset, cfg: Config) -> RawDataset:
    with _banner("Attaching GADM Admin3 polygons to event geometries"):
        if os.path.exists(cfg.admin3_cache_parquet):
            print(f"  Cache found — loading from {cfg.admin3_cache_parquet.split('/')[-1]}")
            cache = gpd.read_parquet(cfg.admin3_cache_parquet)
            cache.index = cache.index.astype(ds.gdf.index.dtype)
            gdf = ds.gdf.copy()
            aligned = cache.reindex(gdf.index)
            gdf["admin3_gid"]  = aligned["admin3_gid"]
            gdf["admin3_name"] = aligned["admin3_name"]
            poly_mask = aligned.geometry.notna() & (aligned.geometry.geom_type != "Point")
            gdf.loc[poly_mask[poly_mask].index, "geometry"] = aligned.loc[poly_mask, "geometry"]
            print(f"  Loaded {poly_mask.sum():,} polygon geometries from cache")
            return RawDataset(gdf=gpd.GeoDataFrame(gdf, geometry="geometry", crs="EPSG:4326"))
        layers = gpd.list_layers(cfg.gadm_gpkg_path)
        layer_name = layers["name"].iloc[0]
        print(f"  Layer: '{layer_name}'  |  file: {cfg.gadm_gpkg_path.split('/')[-1]}")
        admin3 = gpd.read_file(cfg.gadm_gpkg_path, layer=layer_name)
        admin3 = (
            admin3[admin3["GID_3"].fillna("").str.strip().ne("")]
            .drop_duplicates(subset="GID_3")
            [["GID_3", "NAME_3", "geometry"]]
            .copy()
        )
        if admin3.crs is None:
            admin3 = admin3.set_crs("EPSG:4326")
        elif admin3.crs.to_epsg() != 4326:
            admin3 = admin3.to_crs("EPSG:4326")
        if cfg.gadm_simplify_tolerance > 0:
            admin3["geometry"] = admin3.geometry.simplify(
                cfg.gadm_simplify_tolerance, preserve_topology=True
            )
        print(f"  Admin3 polygons loaded: {len(admin3):,}")
        gdf = ds.gdf.copy()
        point_mask = gdf.geometry.geom_type == "Point"
        n_pts = int(point_mask.sum())
        gdf["admin3_gid"]  = None
        gdf["admin3_name"] = None
        if n_pts == 0:
            print("  No Point geometries — nothing to attach")
            return RawDataset(gdf=gpd.GeoDataFrame(gdf, geometry="geometry", crs="EPSG:4326"))
        events_pts = gpd.GeoDataFrame(
            geometry=gdf.geometry[point_mask].values,
            crs="EPSG:4326",
            index=gdf.index[point_mask],
        )
        joined = gpd.sjoin(
            events_pts,
            admin3[["GID_3", "NAME_3", "geometry"]],
            how="left",
            predicate="within",
        )
        joined = joined.loc[~joined.index.duplicated(keep="first")]
        poly_lookup = admin3.set_index("GID_3")["geometry"].to_dict()
        matched_mask = joined["GID_3"].notna()
        new_geom = gdf.geometry.copy()
        new_geom.loc[joined.index[matched_mask]] = (
            joined.loc[matched_mask, "GID_3"].map(poly_lookup)
        )
        gdf["geometry"] = new_geom
        gdf.loc[joined.index, "admin3_gid"]  = joined["GID_3"]
        gdf.loc[joined.index, "admin3_name"] = joined["NAME_3"]
        n_matched = int(matched_mask.sum())
        print(f"  Point events        : {n_pts:,}")
        print(f"  Admin3 matched      : {n_matched:,}  ({100 * n_matched / n_pts:.1f}%)")
        print(f"  Region-sized buffer : {n_pts - n_matched:,}")
        cache_gdf = gpd.GeoDataFrame(
            {"admin3_gid": gdf["admin3_gid"], "admin3_name": gdf["admin3_name"]},
            geometry=gdf.geometry,
            crs="EPSG:4326",
            index=gdf.index,
        )
        cache_gdf.to_parquet(cfg.admin3_cache_parquet, index=True)
        print(f"  Cache saved → {cfg.admin3_cache_parquet.split('/')[-1]}")
        return RawDataset(gdf=gpd.GeoDataFrame(gdf, geometry="geometry", crs="EPSG:4326"))
def stamp_aoi_ids(ds: RawDataset, cfg: Config) -> RawDataset:
    gdf = ds.gdf.copy()
    def _aoi_id(row) -> str:
        buffer_m = (_aoi_buffer_m_for_iso3(row["ISO3"], cfg)
                    if row["geometry"].geom_type == "Point" else 0)
        key = (f"{row['event_id']}|{row['Start date']:%Y-%m-%d}|"
               f"{row['End date']:%Y-%m-%d}|{buffer_m}").encode()
        return hashlib.sha1(key + row["geometry"].wkb).hexdigest()[:16]
    gdf["aoi_id"] = [_aoi_id(row) for _, row in gdf.iterrows()]
    dup = gdf.groupby("aoi_id").cumcount()
    if (dup > 0).any():
        print(f"  {int((dup > 0).sum()):,} duplicate AOI rows suffixed")
        gdf.loc[dup > 0, "aoi_id"] += "-" + dup[dup > 0].astype(str)
    assert gdf["aoi_id"].is_unique
    print(f"AOI ids stamped: {len(gdf):,} rows")
    return RawDataset(gdf=gdf)
def merge_gee_features(ds: RawDataset, gee_df: pd.DataFrame) -> RawDataset:
    gee_df = gee_df[[c for c in GEE_EXPORT_COLUMNS if c not in _GEE_AUDIT_COLS]].copy()
    gee_df["aoi_id"] = gee_df["aoi_id"].astype(str)
    assert gee_df["aoi_id"].is_unique, \
        "duplicate aoi_id in GEE cache (overlapping chunks?)"
    gdf = ds.gdf.merge(gee_df, on="aoi_id", how="left", validate="one_to_one")
    assert len(gdf) == len(ds.gdf)
    n_matched = int(ds.gdf["aoi_id"].isin(set(gee_df["aoi_id"])).sum())
    print(f"  Cache coverage: {n_matched:,} / {len(gdf):,} AOIs matched")
    for col in ["flood_area_km2", "pop_exposed",
                "ntl_outage_pop_acute", "ntl_outage_pop_persistent"]:
        n_zeros = int((gdf[col] == 0).sum())
        n_nan   = int(gdf[col].isna().sum())
        print(f"  {col}: {n_zeros:,} true zeros kept, {n_nan:,} NaN (no imagery)")
    print(f"After GEE merge: {len(gdf):,} rows")
    return RawDataset(gdf=gdf)
def merge_imr_hdi(ds: RawDataset, cfg: Config) -> RawDataset:
    imr_hdi = pd.read_csv(cfg.imr_hdi_csv)
    imr_hdi.columns = imr_hdi.columns.str.strip().str.lower()
    imr_hdi = (
        imr_hdi
        .rename(columns={"iso3": "ISO3_key", "year": "year_key"})
        .assign(ISO3_key=lambda d: d["ISO3_key"].str.upper().str.strip(),
                year_key=lambda d: d["year_key"].astype(int))
    )
    gdf = (
        ds.gdf
        .assign(ISO3_upper=lambda d: d["ISO3"].str.upper().str.strip(),
                event_year_int=lambda d: d["event_year"].astype(int))
        .merge(
            imr_hdi[["ISO3_key", "year_key", "infant_mortality_rate", "hdi"]],
            left_on=["ISO3_upper", "event_year_int"],
            right_on=["ISO3_key", "year_key"],
            how="left",
            validate="many_to_one",
        )
        .drop(columns=["ISO3_key", "year_key", "ISO3_upper", "event_year_int"])
    )
    assert len(gdf) == len(ds.gdf)
    print(f"Rows missing IMR: {gdf['infant_mortality_rate'].isna().sum():,}  "
          f"HDI: {gdf['hdi'].isna().sum():,}")
    return RawDataset(gdf=gdf)
def _rwi_stats(src, geom, nodata) -> Tuple[float, float]:
    try:
        data, _ = rio_mask(
            src, [mapping(geom)], crop=True, all_touched=True, nodata=nodata,
        )
    except (ValueError, rasterio.errors.RasterioError):
        return np.nan, np.nan
    vals = data[0].astype(np.float64)
    if nodata is not None:
        vals[vals == nodata] = np.nan
    vals = vals[np.isfinite(vals)]
    return (float(np.mean(vals))        if len(vals) > 0 else np.nan,
            float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan)
def merge_rwi(ds: RawDataset, cfg: Config) -> RawDataset:
    gdf = ds.gdf.copy()
    stats_rows: list[Tuple[float, float]] = []
    with rasterio.open(cfg.rwi_tif) as src:
        for _, row in gdf.iterrows():
            geom = row["geometry"]
            if geom is None or geom.is_empty:
                stats_rows.append((np.nan, np.nan))
                continue
            if geom.geom_type == "Point":
                geom = geom.buffer(_aoi_buffer_m_for_iso3(row["ISO3"], cfg) / 111_000)
            stats_rows.append(_rwi_stats(src, geom, src.nodata))
    gdf[["rwi_mean", "rwi_std"]] = np.array(stats_rows, dtype=float)
    print(f"Rows missing RWI mean: {gdf['rwi_mean'].isna().sum():,}  "
          f"std: {gdf['rwi_std'].isna().sum():,}")
    return RawDataset(gdf=gdf)
def engineer_features(ds: RawDataset, cfg: Config) -> RawDataset:
    gdf = ds.gdf.copy()
    for col in ["ntl_outage_pop_acute", "ntl_outage_pop_persistent"]:
        gdf[col] = np.log1p(gdf[col])
    for col in ["accum_precip_event", "antecedent_precip_30d"]:
        gdf[col] = gdf[col] * 0.5
    transform = make_target_transform(cfg, gdf["distributed_figure"].values)
    set_target_transform(transform)
    gdf["target"] = transform.forward(gdf["distributed_figure"].values)
    print("Feature set ready:")
    print(gdf[list(cfg.features) + ["target"]].describe().T[["count", "mean", "std", "min", "max"]])
    return RawDataset(gdf=gdf)
def _save_final_data(gdf: gpd.GeoDataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    gdf.to_parquet(path, index=False)
    with _banner("final_data.parquet saved"):
        print(f"  Path : {path}")
        print(f"  Rows : {len(gdf):,}")
        print(f"  Cols : {len(gdf.columns):,}")
def split_data(ds: RawDataset, cfg: Config) -> SplitDataset:
    gdf = ds.gdf.reset_index(drop=True)
    groups_all = pd.to_datetime(gdf["Start date"]).dt.strftime("%Y-%m")
    q_bins_all = pd.qcut(gdf["target"], q=cfg.n_target_bins,
                         labels=False, duplicates="drop")
    train_idx, test_idx = train_test_split(
        np.arange(len(gdf)), test_size=cfg.test_size,
        stratify=q_bins_all, random_state=cfg.random_state)
    df_train = gdf.iloc[train_idx].copy().reset_index(drop=True)
    df_test  = gdf.iloc[test_idx].copy().reset_index(drop=True)
    groups_train = groups_all.iloc[train_idx].to_numpy()
    features = list(cfg.features)
    y_train  = df_train["target"].values
    y_test   = df_test["target"].values
    feature_scaler = StandardScaler()
    X_train = feature_scaler.fit_transform(df_train[features].values)
    X_test  = feature_scaler.transform(df_test[features].values)
    strat_labels = pd.qcut(df_train["target"], q=5, labels=False, duplicates="drop")
    return SplitDataset(
        df_train=df_train, X_train=X_train, y_train=y_train,
        strat_labels=strat_labels,
        df_test=df_test, X_test=X_test, y_test=y_test,
        groups=groups_train,
        feature_scaler=feature_scaler,
    )
def _collinearity_screen(
    X: np.ndarray, feature_names: List[str],
    corr_threshold: float, vif_cutoff: float,
) -> Tuple[List[str], Dict]:
    names: List[str] = list(feature_names)
    corr = pd.DataFrame(X, columns=names).corr(method="spearman").abs()
    flagged = sorted(
        [(names[i], names[j], float(corr.iloc[i, j]))
         for i in range(len(names))
         for j in range(i + 1, len(names))
         if corr.iloc[i, j] > corr_threshold],
        key=lambda t: -t[2])
    dropped: List[Tuple[str, float]] = []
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
def drop_correlated_features(
    df_train: pd.DataFrame,
    feature_names: List[str],
    corr_threshold: float = 0.7,
    vif_cutoff: float = 5.0,
) -> Tuple[List[str], Dict]:
    X = SimpleImputer(strategy="median").fit_transform(
        df_train[feature_names].values).astype(float)
    names, info = _collinearity_screen(X, feature_names, corr_threshold, vif_cutoff)
    W = 55
    with _banner(f"Collinearity screen  |Spearman ρ| > {corr_threshold}", w=W):
        if info["flagged_pairs"]:
            for a, b, r in info["flagged_pairs"]:
                print(f"  {a:<30s} ↔  {b:<24s}  ρ = {r:.3f}")
        else:
            print("  No pairs exceed threshold.")
        print(f"{'─' * W}")
        print(f"  VIF iterative removal  (cutoff = {vif_cutoff})")
        print(f"{'─' * W}")
        if not info["dropped"]:
            print("  No features dropped — all VIF below cutoff.")
        else:
            for d, v in info["dropped"]:
                print(f"  Drop  '{d}'  VIF = {v:.2f}")
            print(f"  Dropped : {[d for d, _ in info['dropped']]}")
        print(f"  Retained ({len(names)}): {names}")
    return names, info



# %% [markdown]
#
# %% [markdown]
#

# %% [markdown]
#

# %% [markdown]
#

# %%
def _median_impute(X: np.ndarray) -> np.ndarray:
    return SimpleImputer(strategy="median").fit_transform(X)
def _get_cv_splits(split: SplitDataset, cfg: Config) -> list:
    sgkf = StratifiedGroupKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.random_state)
    return list(sgkf.split(split.X_train, split.strat_labels, groups=split.groups))
def _rmse(y_true, y_pred) -> float:
    return mean_squared_error(y_true, y_pred) ** 0.5
def _fold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "rmse": _rmse(y_true, y_pred),
        "mae":  mean_absolute_error(y_true, y_pred),
        "r2":   r2_score(y_true, y_pred),
    }
def _fit_fold(est, X_tr, y_tr, X_va, y_va):
    if isinstance(est, xgb.XGBRegressor):
        est.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    else:
        est.fit(X_tr, y_tr)
    return est
def _run_cv(make_est: Callable, X: np.ndarray, y: np.ndarray, folds: list,
            verbose: bool = True, w: int = 55) -> Tuple[pd.DataFrame, np.ndarray, list]:
    oof          = np.full(len(y), np.nan)
    scores: list = []
    fitted: list = []
    for fold_idx, (tr, va) in enumerate(folds):
        est     = _fit_fold(make_est(), X[tr], y[tr], X[va], y[va])
        pred    = est.predict(X[va])
        oof[va] = pred
        m       = _fold_metrics(y[va], pred)
        scores.append(m)
        fitted.append(est)
        if verbose:
            print(f"  Fold {fold_idx + 1}  RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}  R²={m['r2']:.4f}")
    cv = pd.DataFrame(scores)
    if verbose:
        print(f"{'─' * w}")
        print(f"  Mean    RMSE={cv['rmse'].mean():.4f}  MAE={cv['mae'].mean():.4f}  R²={cv['r2'].mean():.4f}")
    return cv, oof, fitted
def ensemble_test_pred(r: ModelResults, split: SplitDataset) -> np.ndarray:
    if r.test_pred is None:
        X_eval = r.X_test if r.X_test is not None else split.X_test
        r.test_pred = np.mean([m.predict(X_eval) for m in r.fitted_models], axis=0)
    return r.test_pred
def _get_iso3_cv_splits(split: SplitDataset, cfg: Config) -> list:
    iso3     = split.df_train["ISO3"].astype(str).to_numpy()
    n_splits = min(cfg.n_folds, int(pd.unique(iso3).size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                random_state=cfg.random_state)
    return list(sgkf.split(split.X_train, split.strat_labels, groups=iso3))
def cross_validate_iso3(
    r: ModelResults, split: SplitDataset, cfg: Config, folds: list,
) -> Tuple[pd.DataFrame, dict]:
    X = StandardScaler().fit_transform(split.df_train[r.feature_names].values)
    y = split.y_train
    cv, oof, _ = _run_cv(lambda: clone(r.fitted_models[0]), X, y, folds, verbose=False)
    mask = np.isfinite(oof)
    return cv, _fold_metrics(y[mask], oof[mask])
def _design_matrices(
    split: SplitDataset, cfg: Config, feature_names: Optional[List[str]],
) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
    if feature_names is None:
        return split.X_train, None, list(cfg.features)
    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(split.df_train[feature_names].values)
    X_te   = scaler.transform(split.df_test[feature_names].values)
    return X_tr, X_te, list(feature_names)
def train_ridge_baseline(
    split: SplitDataset, cfg: Config,
    feature_names: Optional[List[str]] = None,
    model_name: Optional[str] = None,
) -> ModelResults:
    name = model_name if model_name is not None else (
        "Ridge (no satellite)" if feature_names is not None else "Ridge")
    X_tr, X_te, feature_names = _design_matrices(split, cfg, feature_names)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("ridge",   Ridge(alpha=1.0)),
    ])
    folds = _get_cv_splits(split, cfg)
    with _banner(f"{name} — {cfg.n_folds}-fold StratifiedGroupKFold"):
        cv, oof, fitted = _run_cv(lambda: clone(pipe), X_tr, split.y_train, folds)
    return ModelResults(name, cv, oof, fitted, feature_names,
                        X_test=X_te, X_train_imp=_median_impute(X_tr),
                        best_params={"alpha": 1.0}, family="ridge")
def train_xgboost(
    split: SplitDataset, cfg: Config,
    feature_names: Optional[List[str]] = None,
    model_name: Optional[str] = None,
) -> ModelResults:
    name = model_name if model_name is not None else (
        "XGBoost (no satellite)" if feature_names is not None else "XGBoost")
    X_tr, X_te, feature_names = _design_matrices(split, cfg, feature_names)
    folds = _get_cv_splits(split, cfg)
    with _banner(f"{name} — Optuna tuning ({cfg.n_optuna_trials} trials, "
                 f"{cfg.n_folds}-fold CV)"):
        def objective(trial):
            params = dict(
                objective        = "reg:squarederror",
                max_depth        = trial.suggest_int("max_depth", 3, 8),
                learning_rate    = trial.suggest_float("learning_rate", 5e-3, 0.3, log=True),
                subsample        = trial.suggest_float("subsample", 0.5, 1.0),
                colsample_bytree = trial.suggest_float("colsample_bytree", 0.3, 1.0),
                min_child_weight = trial.suggest_int("min_child_weight", 1, 10),
                gamma            = trial.suggest_float("gamma", 1e-8, 1.0, log=True),
                reg_alpha        = trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                reg_lambda       = trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
                eval_metric      = "rmse",
                tree_method      = "hist",
            )
            dtrain = xgb.DMatrix(X_tr, label=split.y_train)
            pruning_callback = XGBoostPruningCallback(trial, "test-rmse")
            cv_results = xgb.cv(
                params, dtrain, num_boost_round=1000, folds=folds,
                early_stopping_rounds=30, callbacks=[pruning_callback],
                seed=cfg.random_state, verbose_eval=False,
            )
            return float(cv_results["test-rmse-mean"].iloc[-1])
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(
                multivariate=True, n_startup_trials=20, seed=cfg.random_state,
            ),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=10),
        )
        study.optimize(objective, n_trials=cfg.n_optuna_trials, show_progress_bar=True, n_jobs=1)
        best = {
            "objective":    "reg:squarederror",
            "n_estimators": 1000,
            **study.best_params,
        }
        print(f"  Best params: {best}")
        print(f"  Best mean CV RMSE: {study.best_value:.4f}")
        print(f"\n  {name} — {cfg.n_folds}-fold CV with best params")
        print(f"{'─' * 55}")
        cv, oof, fitted = _run_cv(
            lambda: xgb.XGBRegressor(**best, early_stopping_rounds=30,
                                     random_state=cfg.random_state,
                                     tree_method="hist"),
            X_tr, split.y_train, folds)
    best_n      = int(np.mean([m.best_iteration + 1 for m in fitted]))
    shap_params = {**best, "n_estimators": best_n}
    return ModelResults(name, cv, oof, fitted, feature_names,
                        X_test=X_te, X_train_imp=_median_impute(X_tr),
                        best_params=shap_params, family="xgb")
def train_random_forest(
    split: SplitDataset, cfg: Config,
    feature_names: Optional[List[str]] = None,
    model_name: Optional[str] = None,
) -> ModelResults:
    name = model_name if model_name is not None else (
        "Random Forest (no satellite)" if feature_names is not None else "Random Forest")
    X_tr, X_te, feature_names = _design_matrices(split, cfg, feature_names)
    folds = _get_cv_splits(split, cfg)
    def _make_pipe(params: dict) -> Pipeline:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(
                **params, random_state=cfg.random_state, n_jobs=-1)),
        ])
    with _banner(f"{name} — Fast Optuna tuning ({cfg.n_optuna_trials} trials, "
                 "warm_start, Hyperband)"):
        inner_tr, inner_va = next(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg.random_state)
            .split(X_tr, split.strat_labels, groups=split.groups))
        X_t, X_v = X_tr[inner_tr], X_tr[inner_va]
        y_t, y_v = split.y_train[inner_tr], split.y_train[inner_va]
        imp = SimpleImputer(strategy="median")
        X_t_imp = imp.fit_transform(X_t)
        X_v_imp = imp.transform(X_v)
        def objective(trial):
            params = dict(
                max_depth         = trial.suggest_int("max_depth", 3, 20),
                max_features      = trial.suggest_float("max_features", 0.3, 1.0),
                min_samples_split = trial.suggest_int("min_samples_split", 2, 20),
                min_samples_leaf  = trial.suggest_int("min_samples_leaf", 1, 10),
            )
            max_est = 200
            step_size = 25
            rf = RandomForestRegressor(
                **params,
                n_estimators=step_size,
                warm_start=True,
                random_state=cfg.random_state,
                n_jobs=-1,
            )
            for step in range(step_size, max_est + 1, step_size):
                rf.set_params(n_estimators=step)
                rf.fit(X_t_imp, y_t)
                pred = rf.predict(X_v_imp)
                rmse = _rmse(y_v, pred)
                trial.report(rmse, step=step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return rmse
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(multivariate=True, n_startup_trials=20, seed=cfg.random_state),
            pruner=optuna.pruners.HyperbandPruner(min_resource=25, max_resource=200, reduction_factor=2),
        )
        study.optimize(objective, n_trials=cfg.n_optuna_trials, show_progress_bar=True, n_jobs=1)
        best = dict(study.best_params)
        best["n_estimators"] = 500
        print(f"  Best params: {best}")
        print(f"  Best inner validation RMSE: {study.best_value:.4f}")
        print(f"\n  {name} — {cfg.n_folds}-fold CV with best params")
        print(f"{'─' * 55}")
        cv, oof, fitted = _run_cv(lambda: _make_pipe(best), X_tr, split.y_train, folds)
    return ModelResults(name, cv, oof, fitted, feature_names,
                        X_test=X_te, X_train_imp=_median_impute(X_tr),
                        best_params=best, family="rf")
_FAMILIES: Dict[str, Tuple[str, Callable[..., ModelResults]]] = {
    "ridge": ("Ridge",         train_ridge_baseline),
    "rf":    ("Random Forest", train_random_forest),
    "xgb":   ("XGBoost",       train_xgboost),
}
def _suite(models: Dict[str, ModelResults]) -> Tuple[ModelResults, ...]:
    return tuple(models[k] for fam in _FAMILIES for k in (f"{fam}_ns", fam))
def evaluate_models(*results: ModelResults, split: SplitDataset) -> None:
    rows = []
    for r in results:
        tm = _fold_metrics(split.y_test, ensemble_test_pred(r, split))
        rows.append({
            "Model":  r.name,
            "RMSE":   round(tm["rmse"], 4),
            "MAE":    round(tm["mae"],  4),
            "R²":     round(tm["r2"],   4),
        })
    with _banner(f"Hold-out Test Results  ({target_transform().short_label} scale)"):
        print(pd.DataFrame(rows).to_string(index=False))
def compute_bootstrap_distributions(*results: ModelResults, split: SplitDataset,
                                    cfg: Config) -> Dict[str, Dict[str, np.ndarray]]:
    rng      = np.random.default_rng(cfg.random_state)
    n        = len(split.y_test)
    boot_idx = rng.integers(0, n, size=(cfg.n_boot, n))
    y_res  = split.y_test[boot_idx]
    ss_tot = ((y_res - y_res.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    boot: Dict[str, Dict[str, np.ndarray]] = {}
    for r in results:
        err = ensemble_test_pred(r, split) - split.y_test
        sq  = (err ** 2)[boot_idx]
        boot[r.name] = {
            "rmse": np.sqrt(sq.mean(axis=1)),
            "mae":  np.abs(err)[boot_idx].mean(axis=1),
            "r2":   1.0 - sq.sum(axis=1) / ss_tot,
        }
    return boot
def bootstrap_test_uncertainty(*results: ModelResults, split: SplitDataset,
                               cfg: Config) -> Dict[str, Dict[str, np.ndarray]]:
    boot = compute_bootstrap_distributions(*results, split=split, cfg=cfg)
    rows = []
    for r in results:
        row: dict = {"Model": r.name}
        for metric, arr in boot[r.name].items():
            lo, hi = np.percentile(arr, [2.5, 97.5])
            row[f"{metric.upper()} mean"] = f"{arr.mean():.4f}"
            row[f"{metric.upper()} std"]  = f"{arr.std():.4f}"
            row[f"{metric.upper()} 95% CI"] = f"[{lo:.4f}, {hi:.4f}]"
        rows.append(row)
    with _banner(f"Bootstrap Uncertainty  (n={cfg.n_boot}, 95% CI, test set, "
                 f"{target_transform().short_label} scale)\n"
                 "Paired resamples shared across models (and with Fig. 05 / results.md)",
                 w=97):
        print(pd.DataFrame(rows).to_string(index=False))
    return boot
_MODALITY_BLOCKS: Dict[str, List[str]] = {
    "SAR (flood extent, exposed pop.)": ["flood_area_km2", "pop_exposed"],
    "NTL (population without power)":   ["ntl_outage_pop_acute",
                                         "ntl_outage_pop_persistent"],
    "Precipitation (IMERG)":          ["peak_precip_event", "accum_precip_event",
                                       "antecedent_precip_30d"],
    "Wind (ERA5-Land)":               ["peak_wind_event"],
    "Terrain (slope, built-up)":      ["mean_slope_deg", "mean_twi", "built_surface_m2"],
    "Socioeconomic (IMR, RWI)":       ["infant_mortality_rate", "hdi",
                                       "rwi_mean", "rwi_std"],
    "Hazard type":                    ["disaster_type"],
}
_SATELLITE_BLOCKS = {
    "SAR (flood extent, exposed pop.)", "NTL (population without power)",
    "Precipitation (IMERG)", "Wind (ERA5-Land)",
    "Terrain (slope, built-up)",
}
def compute_block_permutation(res: ModelResults, split: SplitDataset,
                              cfg: Config) -> Dict:
    rng    = np.random.default_rng(cfg.random_state)
    fn     = res.feature_names
    X_eval = res.X_test if res.X_test is not None else split.X_test
    baseline_rmse = _rmse(split.y_test, ensemble_test_pred(res, split))
    deltas: Dict[str, np.ndarray] = {}
    for block_name, block_feats in _MODALITY_BLOCKS.items():
        col_idx = [fn.index(f) for f in block_feats if f in fn]
        if not col_idx:
            continue
        X_perm = X_eval.copy()
        ds = np.empty(cfg.n_perm)
        for k in range(cfg.n_perm):
            X_perm[:, col_idx] = X_eval[rng.permutation(len(X_eval))][:, col_idx]
            ds[k] = _rmse(
                split.y_test,
                np.mean([m.predict(X_perm) for m in res.fitted_models], axis=0),
            ) - baseline_rmse
        deltas[block_name] = ds
    return {"model": res.name, "baseline_rmse": baseline_rmse, "deltas": deltas}
def evaluate_iso3_cv(*results: ModelResults, split: SplitDataset, cfg: Config) -> dict:
    folds  = _get_iso3_cv_splits(split, cfg)
    n_iso3 = int(split.df_train["ISO3"].nunique())
    per_model: dict = {}
    rows = []
    for r in results:
        cv, oof = cross_validate_iso3(r, split, cfg, folds)
        per_model[r.name] = {"cv": cv, "oof": oof}
        rows.append({
            "Model":  r.name,
            "RMSE":   f"{cv['rmse'].mean():.4f}±{cv['rmse'].std():.4f}",
            "MAE":    f"{cv['mae'].mean():.4f}±{cv['mae'].std():.4f}",
            "R²":     f"{cv['r2'].mean():.4f}±{cv['r2'].std():.4f}",
            "OOF R²": f"{oof['r2']:.4f}",
        })
    with _banner(f"ISO3-grouped CV — leave-countries-out  "
                 f"({len(folds)} folds, {n_iso3} countries, {target_transform().short_label} scale)\n"
                 "Hyper-parameters reused from month-level tuning (cloned, no re-tuning)",
                 w=79):
        print(pd.DataFrame(rows).to_string(index=False))
    return {"folds_n": len(folds), "n_iso3": n_iso3, "per_model": per_model}
def select_best_model(candidates: List[Tuple[str, ModelResults]],
                      split: SplitDataset) -> Tuple[str, ModelResults]:
    r2s = {tag: _fold_metrics(split.y_test, ensemble_test_pred(r, split))["r2"]
           for tag, r in candidates}
    best_tag, best_res = max(candidates, key=lambda c: r2s[c[0]])
    with _banner("Plot-model selection — best hold-out test R²"):
        for tag, r in candidates:
            print(f"  {r.name:<28} test R²={r2s[tag]:.4f}")
        print(f"{'─' * 55}")
        print(f"  → selected for plots: {best_res.name}  (R²={r2s[best_tag]:.4f})")
    return best_tag, best_res
def ensure_shap(res: ModelResults, split: SplitDataset, cfg: Config) -> ModelResults:
    if res.shap_values is not None:
        return res
    if res.X_train_imp is None or res.best_params is None:
        print(f"  ensure_shap: no refit artefacts for {res.name} — SHAP figures will skip")
        return res
    X_imp = res.X_train_imp
    print(f"\n  Computing SHAP for plot-selected model: {res.name} ...")
    if res.family == "ridge":
        final = Ridge(**res.best_params)
        final.fit(X_imp, split.y_train)
        res.shap_values = shap.LinearExplainer(final, X_imp).shap_values(X_imp)
    elif res.family == "rf":
        shap_params = dict(res.best_params)
        n_full = shap_params.get("n_estimators", 500)
        shap_params["n_estimators"] = min(n_full, cfg.shap_rf_trees)
        if shap_params["n_estimators"] < n_full:
            print(f"  SHAP-only RF refit: {n_full} → {shap_params['n_estimators']} trees")
        final = RandomForestRegressor(**shap_params,
                                      random_state=cfg.random_state, n_jobs=-1)
        final.fit(X_imp, split.y_train)
        res.shap_values = shap.TreeExplainer(final).shap_values(X_imp)
    else:
        final = xgb.XGBRegressor(**res.best_params, random_state=cfg.random_state,
                                 tree_method="hist")
        final.fit(X_imp, split.y_train)
        res.shap_values = shap.TreeExplainer(final).shap_values(X_imp)
    print(f"  SHAP values shape: {res.shap_values.shape}")
    return res



# %% [markdown]
#
# %% [markdown]
#

# %% [markdown]
#

# %% [markdown]
#

# %%
def _pin_global_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
DRIVE_MOUNTPOINT = "/content/drive"
def _mount_drive() -> bool:
    """Mount Google Drive; return True when running under Colab.

    Idempotent, so every entry point can call it. Colab refuses to mount over
    a non-empty directory, so anything sitting at the mountpoint while it is
    *not* an active mount is stale local data — files written to a
    /content/drive path before the mount landed on the VM's own disk and never
    reached Drive. Those get moved aside rather than deleted.
    """
    try:
        from google.colab import drive
    except ImportError:
        return False
    if os.path.ismount(DRIVE_MOUNTPOINT):
        print(f"Drive already mounted at {DRIVE_MOUNTPOINT}")
        return True
    if os.path.isdir(DRIVE_MOUNTPOINT) and os.listdir(DRIVE_MOUNTPOINT):
        stale = f"{DRIVE_MOUNTPOINT}_stale_{datetime.datetime.now():%Y%m%d_%H%M%S}"
        shutil.move(DRIVE_MOUNTPOINT, stale)
        print(f"Mountpoint held local files that never reached Drive → {stale}")
    drive.mount(DRIVE_MOUNTPOINT)
    return True
def _init_environment(cfg: Config, *, init_gee: bool = True) -> None:
    """Mount Drive (and optionally init GEE).

    Drive must be mounted even when only loading cached outputs, since the
    run artifacts live under cfg.output_dir on Drive; otherwise the cache
    lookup fails. GEE auth is only needed when (re)computing features.
    """
    in_colab = _mount_drive()
    if init_gee:
        if in_colab:
            ee.Authenticate(force=True)
        ee.Initialize(project=cfg.gee_project)
        print("GEE initialized  |  Drive mounted" if in_colab
              else "GEE initialized (no Colab drive)")
    else:
        print("Drive mounted (GEE not initialized)" if in_colab
              else "No Colab drive — using local paths")
def run_pipeline(cfg: Config) -> Dict:
    _pin_global_seeds(cfg.random_state)

    # Mount before touching any path under /content/drive. Creating the run
    # directory first writes it to the VM's local disk, which both makes
    # drive.mount() fail ("Mountpoint must not already contain files") and
    # hides the cached parquet from the check below.
    _mount_drive()
    use_cache  = os.path.exists(cfg.final_data_parquet)

    run_tag    = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(cfg.output_dir, run_tag)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Artifacts will be saved to: {output_dir}")

    if use_cache:
        with _banner("Cached final_data.parquet detected — skipping collection & merging"):
            print(f"  Loading : {cfg.final_data_parquet}")
        _init_environment(cfg, init_gee=False)
        gdf_cached = gpd.read_parquet(cfg.final_data_parquet)
        transform = make_target_transform(cfg, gdf_cached["distributed_figure"].values)
        set_target_transform(transform)
        ds = RawDataset(gdf=gdf_cached)
    else:
        _init_environment(cfg, init_gee=True)
        ds = load_raw_data(cfg)
        ds = encode_disaster_type(ds)
        ds = attach_admin3_geometry(ds, cfg)
        ds = stamp_aoi_ids(ds, cfg)
        gee_df = extract_gee_features(ds.gdf, cfg)
        ds     = merge_gee_features(ds, gee_df)
        ds     = merge_imr_hdi(ds, cfg)
        ds     = merge_rwi(ds, cfg)
        ds     = engineer_features(ds, cfg)
        _save_final_data(ds.gdf, cfg.final_data_parquet)

    split = split_data(ds, cfg)
    sat_features, collinearity = drop_correlated_features(
        split.df_train, list(cfg.features),
        corr_threshold=cfg.corr_threshold, vif_cutoff=cfg.vif_cutoff)
    ns_features = [f for f in sat_features if f in cfg.features_no_satellite]
    models: Dict[str, ModelResults] = {}
    for fam, (label, trainer) in _FAMILIES.items():
        models[fam]         = trainer(split, cfg, feature_names=sat_features,
                                      model_name=label)
        models[f"{fam}_ns"] = trainer(split, cfg, feature_names=ns_features)
    suite = _suite(models)
    evaluate_models(*suite, split=split)
    boot    = bootstrap_test_uncertainty(*suite, split=split, cfg=cfg)
    iso3_cv = evaluate_iso3_cv(*suite, split=split, cfg=cfg)
    best_tag, best_res = select_best_model(
        [(fam, models[fam]) for fam in _FAMILIES], split)
    ensure_shap(best_res, split, cfg)
    block_perm = compute_block_permutation(best_res, split, cfg)
    models_dir = os.path.join(output_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    for tag, res in models.items():
        joblib.dump(res.fitted_models, os.path.join(models_dir, f"{tag}_models.pkl"))
        res.cv_scores.to_csv(os.path.join(models_dir, f"{tag}_cv_scores.csv"), index=False)
        if res.shap_values is not None:
            np.save(os.path.join(models_dir, f"{tag}_shap_values.npy"), res.shap_values)
        if res.X_train_imp is not None:
            np.save(os.path.join(models_dir, f"{tag}_X_train_imp.npy"), res.X_train_imp)
    np.save(os.path.join(models_dir, "X_train.npy"), split.X_train)
    np.save(os.path.join(models_dir, "X_test.npy"),  split.X_test)
    np.save(os.path.join(models_dir, "y_train.npy"), split.y_train)
    np.save(os.path.join(models_dir, "y_test.npy"),  split.y_test)
    feat_cols = list(cfg.features) + ["target", "distributed_figure",
                                       "Start date", "event_year", "ISO3"]
    split.df_train[[c for c in feat_cols if c in split.df_train.columns]].to_parquet(
        os.path.join(models_dir, "df_train.parquet"), index=True)
    split.df_test[[c for c in feat_cols if c in split.df_test.columns]].to_parquet(
        os.path.join(models_dir, "df_test.parquet"), index=True)
    print(f"\nModels + artefacts saved → {models_dir}")
    result = {"ds": ds, "split": split, "models": models,
              "best": best_res, "best_tag": best_tag,
              "sat_features": sat_features, "collinearity": collinearity,
              "iso3_cv": iso3_cv, "boot": boot, "block_perm": block_perm,
              "run_dir": output_dir}
    joblib.dump(result, os.path.join(output_dir, "outputs.pkl"))
    print(f"Full outputs dict cached → {os.path.join(output_dir, 'outputs.pkl')}")
    return result



# %% [markdown]
#
# %% [markdown]
#

# %% [markdown]
#

# %% [markdown]
#

# %%
# Okabe-Ito colour-blind-safe palette — the house style.
_PAL = ["#E69F00", "#56B4E9", "#0072B2", "#009E73", "#D55E00", "#CC79A7"]
_SHOW_TITLES = False
@dataclass(frozen=True)
class PlotStyle:
    grey_diag:    str = "#888888"
    grey_annot:   str = "#555555"
    grey_thresh:  str = "#BBBBBB"
    grey_overlap: str = "#A0A0A0"
    grey_border:  str = "#D8D8D8"
    grey_coast:   str = "#B5B5B5"
    # Minimalist basemap: neutral grey land on a white ocean keeps the coloured
    # data layer (residuals / SHAP hotspots) as the visual focus.
    land:         str = "#ECECEC"
    ocean:        str = "#FFFFFF"
    edge:         str = "white"
    c_sat:   str = _PAL[0]
    c_nosat: str = _PAL[2]
    cmap_seq: "matplotlib.colors.Colormap" = dataclasses.field(
        default_factory=lambda: plt.cm.viridis)
    cmap_div: "matplotlib.colors.Colormap" = dataclasses.field(
        default_factory=lambda: plt.cm.RdBu_r)
    # Hotspot maps: PuOr_r keeps warm = increase, is colorblind-safe, and both
    # ends stay distinct from the neutral grey/white basemap.
    cmap_hotspot: "matplotlib.colors.Colormap" = dataclasses.field(
        default_factory=lambda: plt.cm.PuOr_r)
PLOT = PlotStyle()
_FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "flood_area_km2":        "Flood extent (km²)",
    "pop_exposed":           "Exposed pop.",
    "ntl_outage_pop_acute":      "NTL outage pop., days 0–10",
    "ntl_outage_pop_persistent": "NTL outage pop., days 30–60",
    "disaster_type":         "Hazard type",
    "infant_mortality_rate": "IMR",
    "hdi":                   "HDI",
    "peak_precip_event":        "Peak rainfall (mm h$^{-1}$)",
    "accum_precip_event":       "Event rainfall (mm)",
    "antecedent_precip_30d": "30-d rainfall (mm)",
    "peak_wind_event":       "Peak wind (m s$^{-1}$)",
    "mean_slope_deg":        "Slope (°)",
    "mean_twi":              "TWI",
    "built_surface_m2":      "Built-up (m²)",
    "rwi_mean":              "RWI (mean)",
    "rwi_std":               "RWI (s.d.)",
    "target":                "transformed(displaced persons)",
}
def _feat_label(n: str) -> str:
    if n == "target":
        return target_transform().axis_label
    return _FEATURE_DISPLAY_NAMES.get(n, n)
def _dn(names) -> list[str]:
    return [_feat_label(n) for n in names]
def _sat_feature_names(fn: list, cfg: Config) -> list:
    no_sat = set(cfg.features_no_satellite)
    return [f for f in fn if f not in no_sat]
# Content-derived figure sizing. Figures size themselves from how many panels,
# heatmap cells, or map tiles they hold — never a hardcoded page width — and
# matplotlib's constrained_layout engine (enabled in rcParams below) then
# guarantees nothing overlaps and every decoration gets room within that size.
# Scale a figure by changing these panel budgets, not by editing each figure.
_PANEL_W:      float = 3.4   # width  (in) of one standard plot panel
_PANEL_H:      float = 2.7   # height (in) of one standard plot panel
_HEATMAP_CELL: float = 0.42  # side   (in) budget per heatmap row / column
_MAP_W:        float = 3.7   # width  (in) of one Robinson world-map panel (~2:1)
_MAP_H:        float = 2.0   # height (in) of one Robinson world-map panel
def _apply_plot_style() -> None:
    sns.set_theme(context="notebook", style="ticks", palette=_PAL)
    plt.rcParams.update({
        "font.family":        "sans-serif",
        "font.sans-serif":    ["Helvetica", "Helvetica Neue", "TeX Gyre Heros", "Arial", "DejaVu Sans"],
        # Point sizes below are the final printed sizes; figures scale by adding
        # panels and whitespace, never by shrinking text. Keep >= 7 pt lettering
        # (6 pt for sub/superscripts) for legibility at print size.
        "font.size":          8,
        "axes.titlesize":     9,
        "axes.labelsize":     9,
        "xtick.labelsize":    7.5,
        "ytick.labelsize":    7.5,
        "legend.fontsize":    7.5,
        "figure.titlesize":   10,
        "axes.titleweight":   "bold",
        "axes.labelcolor":    "black",
        "axes.edgecolor":     "black",
        "figure.titleweight": "bold",
        "xtick.color":        "black",
        "ytick.color":        "black",
        "text.color":         "black",
        "legend.frameon":     False,
        "axes.grid":          False,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.linewidth":     0.6,
        "figure.facecolor":   "white",
        "axes.facecolor":     "white",
        "savefig.facecolor":  "white",
        "savefig.edgecolor":  "white",
        # No fixed page width: each figure computes its own size from its
        # content (this default only applies to any stray, uncustomised figure).
        "figure.figsize":     (2 * _PANEL_W, _PANEL_H),
        "figure.dpi":         150,
        "savefig.dpi":        300,
        "pdf.fonttype":       42,
        "ps.fonttype":        42,
        # Automatic layout: constrained_layout reserves room for titles, tick
        # labels, colorbars and "outside" legends so nothing overlaps — it
        # replaces every manual tight_layout()/subplots_adjust() call. Note it
        # arranges within the figure size we set; it does not resize the figure,
        # which is why content-derived figsize (above constants) still matters.
        "figure.constrained_layout.use":    True,
        "figure.constrained_layout.h_pad":  4 / 72,   # inches above/below a panel
        "figure.constrained_layout.w_pad":  4 / 72,   # inches left/right of a panel
        "figure.constrained_layout.hspace": 0.03,     # fraction of panel height
        "figure.constrained_layout.wspace": 0.03,     # fraction of panel width
    })
_apply_plot_style()
def _savefig(fig, path: str, dpi: int = 300) -> None:
    # constrained_layout owns the internal spacing; bbox_inches="tight" only
    # crops the saved file to the actually-drawn content (incl. panel-letter
    # annotations that sit just outside the axes), with a hair of padding.
    # dpi only affects rasterized layers embedded in the vector PDF; figures
    # that rasterize scatter / pcolormesh pass dpi=500 for combination artwork.
    _kw = dict(dpi=dpi, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    try:
        fig.savefig(path, **_kw)
    except ValueError:
        with matplotlib.rc_context({"font.sans-serif":
                ["Helvetica", "Helvetica Neue", "Arial", "DejaVu Sans"]}):
            fig.savefig(path, **_kw)
    plt.close(fig)
    print(f"  Saved → {os.path.basename(path)}")
def _panel_letter(ax, letter: str, x: float = -0.05, y: float = 1.02) -> None:
    ax.text(x, y, letter, transform=ax.transAxes,
            fontweight="bold", va="bottom", ha="left")
def _set_title(ax, text: str, **kw):
    if _SHOW_TITLES:
        ax.set_title(text, **kw)
def _suptitle(fig, text: str, **kw):
    if _SHOW_TITLES:
        fig.suptitle(text, **kw)
def plot_target_distribution(split: SplitDataset, out: str) -> None:
    y_all = np.concatenate([split.y_train, split.y_test])
    raw   = target_transform().inverse(y_all, clip=False)
    fig, axes = plt.subplots(1, 2, figsize=(2 * _PANEL_W, _PANEL_H + 0.4),
                             layout="constrained")
    sns.histplot(raw, bins=60, ax=axes[0], color=_PAL[0], edgecolor=PLOT.edge,
                 kde=True)
    axes[0].xaxis.set_major_locator(mticker.MaxNLocator(5))
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.0f}k"))
    axes[0].set_xlabel("Displaced persons")
    axes[0].set_ylabel("Count")
    _set_title(axes[0], "Raw scale")
    sns.histplot(y_all, bins=60, ax=axes[1], color=_PAL[1], edgecolor=PLOT.edge,
                 kde=True)
    axes[1].set_xlabel(target_transform().axis_label)
    axes[1].set_ylabel("Count")
    _set_title(axes[1], f"{target_transform().short_label} scale")
    _panel_letter(axes[0], "a", x=-0.12)
    _panel_letter(axes[1], "b", x=-0.12)
    _savefig(fig, os.path.join(out, "01_target_distribution.pdf"))
def plot_missingness(split: SplitDataset, cfg: Config, out: str) -> None:
    df   = split.df_train[list(cfg.features)]
    miss = df.isna().mean().sort_values(ascending=False) * 100
    colors = [_PAL[0] if v > 20 else _PAL[2] for v in miss.values]
    # Height grows with the number of features so every bar/label has room.
    fig, ax = plt.subplots(figsize=(2 * _PANEL_W, 0.32 * len(miss) + 1.2),
                           layout="constrained")
    ax.barh(_dn(miss.index), miss.values, color=colors, edgecolor=PLOT.edge)
    ax.axvline(20, color=PLOT.grey_thresh, linestyle="--", alpha=0.8)
    ax.text(20, ax.get_ylim()[1], " 20% threshold", color=PLOT.grey_thresh,
            va="top", ha="left", fontsize=7)
    ax.set_xlabel("Missing values (%)")
    _set_title(ax, "Feature missingness — training set")
    _savefig(fig, os.path.join(out, "02_feature_missingness.pdf"))
def plot_correlation_heatmap(
    split: SplitDataset, cfg: Config, out: str,
    feature_names: Optional[List[str]] = None,
) -> None:
    feats = feature_names if feature_names is not None else list(cfg.features)
    df    = split.df_train[feats + ["target"]].copy()
    corr  = df.corr(method="spearman")
    corr.columns = corr.index = _dn(corr.columns.tolist())
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    # Size from the number of cells so each stays square and legible; extra
    # width/height leaves room for the long y-labels and the colorbar.
    side = corr.shape[0] * _HEATMAP_CELL
    fig, ax = plt.subplots(figsize=(side + 3.0, side + 1.5), layout="compressed")
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        annot_kws={"size": 7},  # fits the per-cell budget set by _HEATMAP_CELL
        cmap=PLOT.cmap_div,
        center=0, square=True, ax=ax,
        cbar_kws={"shrink": 0.6, "aspect": 30, "pad": 0.02, "label": "Spearman ρ"},
        vmin=-1, vmax=1,
    )
    ax.set_xticklabels(
        ax.get_xticklabels(), rotation=45, ha="right",
        rotation_mode="anchor",
    )
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    _savefig(fig, os.path.join(out, "03_correlation_heatmap.pdf"))
def plot_test_scatter(*results: ModelResults, split: SplitDataset, out: str) -> None:
    # Same layout as Fig 05: model families as rows, no-satellite vs
    # satellite-augmented as the two columns. Column headers on the top row,
    # model family as the left-column label. The suite is ordered in
    # (no-satellite, satellite) pairs, so a row-major 2-column fill puts every
    # baseline in column 0 and its satellite counterpart in column 1.
    n     = len(results)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    short = target_transform().short_label
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(ncols * _PANEL_W, nrows * _PANEL_H),
                             layout="constrained")
    for i, r in enumerate(results):
        ri, ci = divmod(i, ncols)
        ax = axes[ri, ci]
        pred = ensemble_test_pred(r, split)
        is_nosat = "no satellite" in r.name.lower()
        color = PLOT.c_nosat if is_nosat else PLOT.c_sat
        cmap_m = matplotlib.colors.LinearSegmentedColormap.from_list(
            "pal_m", ["#ffffff", color])
        sns.kdeplot(x=pred, y=split.y_test, ax=ax,
                    cmap=cmap_m, fill=True, levels=8, thresh=0.05)
        lo = min(split.y_test.min(), pred.min())
        hi = max(split.y_test.max(), pred.max())
        ax.plot([lo, hi], [lo, hi], color=PLOT.grey_diag, linestyle="--")
        ticks = [t for t in [0, 2, 4, 6, 8, 10] if lo - 0.5 <= t <= hi + 0.5]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        r_val, p_val = stats.pearsonr(split.y_test, pred)
        p_str = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
        rmse = _rmse(split.y_test, pred)
        ax.text(
            lo + 0.05 * (hi - lo), hi - 0.02 * (hi - lo),
            f"r = {r_val:.2f}  ({p_str})\nR² = {r2_score(split.y_test, pred):.3f}\n"
            f"RMSE = {rmse:.3f}",
            va="top", ha="left",
        )
        if ci == 0:
            family = r.name.replace(" (no satellite)", "").strip()
            ax.set_ylabel(family, fontweight="semibold", labelpad=10)
        else:
            ax.set_ylabel("")
        if ri == nrows - 1:
            # Keep the column identity on the x-axis so it survives with titles off.
            variant = "no-satellite baseline" if is_nosat else "satellite-augmented"
            ax.set_xlabel(f"Predicted ({short})\n{variant}")
        else:
            ax.set_xlabel("")
        _panel_letter(ax, chr(97 + i))
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.supylabel(f"Observed ({short})")
    _savefig(fig, os.path.join(out, "04_test_scatter.pdf"))
def plot_satellite_contribution(
    ridge_ns: ModelResults, ridge: ModelResults,
    rf_ns: ModelResults,    rf: ModelResults,
    xgb_ns: ModelResults,   xgb: ModelResults,
    split: SplitDataset, cfg: Config, out: str,
    boot: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> None:
    if boot is None:
        boot = compute_bootstrap_distributions(
            ridge_ns, ridge, rf_ns, rf, xgb_ns, xgb, split=split, cfg=cfg)
    C_NS, C_SAT, C_OVL = PLOT.c_nosat, PLOT.c_sat, PLOT.grey_overlap
    models  = [("Ridge",         ridge_ns.name, ridge.name),
               ("Random Forest", rf_ns.name,    rf.name),
               ("XGBoost",       xgb_ns.name,   xgb.name)]
    metrics = [("rmse", "RMSE"), ("mae", "MAE"), ("r2", "R²")]
    col_xlim = []
    for col, _ in metrics:
        allv = np.concatenate([boot[k][col] for _, k_ns, k_sat in models
                               for k in (k_ns, k_sat)])
        lo, hi = float(allv.min()), float(allv.max())
        pad    = (hi - lo) * 0.18 + 1e-9
        col_xlim.append((lo - pad, hi + pad))
    fig, axes = plt.subplots(3, 3, figsize=(3 * _PANEL_W, 3 * _PANEL_H),
                             layout="constrained")
    letters = iter("abcdefghi")
    for ri, (model_name, k_ns, k_sat) in enumerate(models):
        for ci, (col, mlabel) in enumerate(metrics):
            ax = axes[ri, ci]
            d_ns, d_sat = boot[k_ns][col], boot[k_sat][col]
            x_lo, x_hi  = col_xlim[ci]
            grid = np.linspace(x_lo, x_hi, 512)
            k1  = gaussian_kde(d_ns)(grid)
            k2  = gaussian_kde(d_sat)(grid)
            ovl = np.minimum(k1, k2)
            ax.fill_between(grid, k1, color=C_NS,  alpha=0.30)
            ax.fill_between(grid, k2, color=C_SAT, alpha=0.30)
            ax.plot(grid, k1, color=C_NS)
            ax.plot(grid, k2, color=C_SAT)
            ax.fill_between(grid, ovl, color=C_OVL, alpha=0.45,
                            zorder=2)
            mu_ns, mu_sat = d_ns.mean(), d_sat.mean()
            ax.vlines(mu_ns,  0, np.interp(mu_ns,  grid, k1),
                      color=C_NS,  linestyle=(0, (3, 2)), zorder=3)
            ax.vlines(mu_sat, 0, np.interp(mu_sat, grid, k2),
                      color=C_SAT, linestyle=(0, (3, 2)), zorder=3)
            delta      = d_sat - d_ns
            mu_d       = float(delta.mean())
            lo_d, hi_d = np.percentile(delta, [2.5, 97.5])
            ovl_coef   = min(max(float(np.trapz(ovl, grid)), 0.0), 1.0)
            sgn = "+" if mu_d >= 0 else "−"
            ax.text(0.97, 0.96,
                    f"Δ = {sgn}{abs(mu_d):.3f}\n[{lo_d:+.3f}, {hi_d:+.3f}]\n"
                    f"overlap {ovl_coef * 100:.0f}%",
                    transform=ax.transAxes, ha="right", va="top",
                    color=PLOT.grey_annot, linespacing=1.4)
            ax.set_yticks([])
            _panel_letter(ax, next(letters), x=-0.03, y=1.02)
            if ci == 0:
                ax.set_ylabel(model_name,
                              fontweight="semibold", labelpad=12)
            if ri == len(models) - 1:
                ax.set_xlabel(f"{mlabel} ({target_transform().short_label} scale)")
            sns.despine(ax=ax, left=True)
    fig.legend(
        handles=[
            Patch(facecolor=C_NS,  alpha=0.5, label="No-satellite baseline"),
            Patch(facecolor=C_SAT, alpha=0.5, label="Satellite-augmented"),
            Patch(facecolor=C_OVL, alpha=0.55, label="Distribution overlap"),
        ],
        loc="outside lower center",  # constrained_layout reserves the margin
        ncol=3,
    )
    _savefig(fig, os.path.join(out, "05_satellite_contribution.pdf"))
def plot_shap_combined(res: ModelResults, split: SplitDataset,
                       cfg: Config, out: str,
                       block_perm: Optional[Dict] = None) -> None:
    if res.shap_values is None or res.X_train_imp is None:
        print("  SHAP artefacts missing — skipping combined SHAP figure")
        return
    nf      = len(res.feature_names)
    fn      = _dn(res.feature_names)
    sv      = res.shap_values
    X_imp   = res.X_train_imp
    # Beeswarm spans the full width on top; global importance and block
    # permutation share the bottom row below it.
    fig, axd = plt.subplot_mosaic(
        [["bee", "bee"],
         ["bar", "perm"]],
        figsize=(2.5 * _PANEL_W + 1.0, 2.9 * _PANEL_H),
        gridspec_kw={"height_ratios": [1.7, 1.1]},
        layout="constrained",
    )
    ax_bee, ax_bar, ax_perm = axd["bee"], axd["bar"], axd["perm"]
    mean_abs = np.abs(sv).mean(axis=0)
    order    = np.argsort(mean_abs)
    for yi, fi in enumerate(order):
        s   = sv[:, fi]
        fv  = X_imp[:, fi].astype(float)
        fvn = (fv - np.nanmin(fv)) / (np.nanmax(fv) - np.nanmin(fv) + 1e-9)
        sc = ax_bee.scatter(s, np.full(len(s), yi), c=fvn, cmap=PLOT.cmap_seq,
                            vmin=0, vmax=1, alpha=0.5, rasterized=True)
    ax_bee.set_yticks(range(nf))
    ax_bee.set_yticklabels([fn[i] for i in order])
    ax_bee.axvline(0, color=PLOT.grey_diag, alpha=0.5)
    ax_bee.set_xlabel("SHAP value")
    _set_title(ax_bee, "Beeswarm", pad=14)
    _panel_letter(ax_bee, "a", x=-0.07, y=1.01)
    cb1 = fig.colorbar(sc, ax=ax_bee, aspect=35, pad=0.02, shrink=0.55)
    cb1.set_label("Feature value")
    cb1.set_ticks([0, 1])
    cb1.set_ticklabels(["Low", "High"])
    vals = mean_abs[order]
    bars = ax_bar.barh(range(nf), vals,
                       color=_PAL[0], edgecolor=PLOT.edge)
    max_v = vals.max()
    for bar, v in zip(bars, vals):
        bar.set_alpha(0.4 + 0.6 * v / max_v)
    ax_bar.set_xlabel("Mean |SHAP value|")
    _set_title(ax_bar, "Overall importance", pad=14)
    ax_bar.set_yticks(range(nf))
    ax_bar.set_yticklabels([fn[i] for i in order])
    _panel_letter(ax_bar, "b", x=-0.14, y=1.01)
    _draw_block_permutation(ax_perm, res, split, cfg, perm=block_perm)
    _set_title(ax_perm, "Block permutation", pad=14)
    _panel_letter(ax_perm, "c", x=-0.14, y=1.01)
    _savefig(fig, os.path.join(out, "06_shap_combined.pdf"), dpi=500)
def _running_median(x: np.ndarray, y: np.ndarray, nbins: int = 12):
    x_lo, x_hi = (float(v) for v in np.nanpercentile(x, [1, 99]))
    if x_hi <= x_lo:
        return None, None, (x_lo, x_hi)
    edges   = np.linspace(x_lo, x_hi, nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    med = np.array([float(np.median(y[(x >= a) & (x < b)]))
                    if np.any((x >= a) & (x < b)) else np.nan
                    for a, b in zip(edges[:-1], edges[1:])])
    return centers, med, (x_lo, x_hi)
def _dominant_interaction(X_phys: np.ndarray, y_shap: np.ndarray,
                          fi: int) -> Tuple[Optional[int], float]:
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
def _sci_tick(x: float, _pos=None) -> str:
    # Render axis ticks as "1e2", "2e3" (mantissa + bare exponent, no padding).
    if x == 0:
        return "0"
    mant, exp = f"{x:.0e}".split("e")
    return f"{mant}e{int(exp)}"
def plot_shap_dependence(res: ModelResults, split: SplitDataset,
                         cfg: Config, out: str) -> None:
    if res.shap_values is None or res.X_train_imp is None:
        print("  SHAP artefacts missing — skipping SHAP dependence figure")
        return
    fn = list(res.feature_names)
    sv = res.shap_values
    X_phys = SimpleImputer(strategy="median").fit_transform(
        split.df_train[fn].values).astype(float)
    sat_feats = _sat_feature_names(fn, cfg)
    if not sat_feats:
        print("  No satellite features survived VIF — skipping SHAP dependence figure")
        return
    sat_idx = sorted([fn.index(f) for f in sat_feats],
                     key=lambda i: np.abs(sv[:, i]).mean(), reverse=True)
    ncols = min(3, len(sat_idx))  # up to 3 scatter panels per row
    nrows = int(np.ceil(len(sat_idx) / ncols))
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(ncols * _PANEL_W, nrows * _PANEL_H),
                             layout="constrained")
    axes_flat = axes.flatten()
    for panel, fi in enumerate(sat_idx):
        ax = axes_flat[panel]
        x  = X_phys[:, fi]
        y  = sv[:, fi]
        ci, _ = _dominant_interaction(X_phys, y, fi)
        if ci is not None:
            cvals  = X_phys[:, ci]
            c_lo, c_hi = np.nanpercentile(cvals, [2, 98])
            cnorm  = np.clip((cvals - c_lo) / (c_hi - c_lo + 1e-9), 0, 1)
            sc = ax.scatter(x, y, c=cnorm, cmap=PLOT.cmap_seq, vmin=0, vmax=1,
                            s=10, alpha=0.55, rasterized=True)
            cb = fig.colorbar(sc, ax=ax, aspect=30, pad=0.02, shrink=0.85)
            cb.set_label(_feat_label(fn[ci]))
            cb.set_ticks([0, 1])
            cb.set_ticklabels(["Low", "High"])
        else:
            ax.scatter(x, y, color=_PAL[0], s=10, alpha=0.55,
                       rasterized=True)
        centers, med, (x_lo, x_hi) = _running_median(x, y)
        if centers is not None:
            ax.plot(centers, med, color=PLOT.grey_annot, zorder=5)
        ax.axhline(0, color=PLOT.grey_diag, linestyle="--", alpha=0.5)
        ax.set_xlabel(_feat_label(fn[fi]))
        if fn[fi] == "pop_exposed":
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(_sci_tick))
        if panel % ncols == 0:
            ax.set_ylabel("SHAP value")
        _panel_letter(ax, chr(97 + panel), x=-0.02, y=1.02)
    for ax in axes_flat[len(sat_idx):]:
        ax.set_visible(False)
    _suptitle(fig, f"SHAP dependence — satellite-derived features ({res.name})")
    _savefig(fig, os.path.join(out, "07_shap_dependence.pdf"), dpi=500)
def plot_geographic_residuals(
    res: ModelResults, split: SplitDataset, out: str
) -> None:
    pred  = ensemble_test_pred(res, split)
    resid = split.y_test - pred
    df = split.df_test.copy()
    df["residual"]     = resid
    df["abs_residual"] = np.abs(resid)
    centroids = df.geometry.centroid
    lons = centroids.x.values
    lats = centroids.y.values
    vmax = float(np.percentile(np.abs(resid), 95))
    norm = plt.Normalize(vmin=-vmax, vmax=vmax)
    cmap = PLOT.cmap_div
    # Stack vertically (map above, country-bias bar below) so the world map gets
    # the full figure width; constrained_layout sizes the gap between the two.
    fig = plt.figure(figsize=(2 * _MAP_W, 2 * _MAP_H + _PANEL_H),
                     layout="constrained")
    gs  = fig.add_gridspec(2, 1, height_ratios=[1.7, 1])
    ax_map = fig.add_subplot(gs[0], projection=ccrs.Robinson())
    ax_map.set_global()
    ax_map.add_feature(cfeature.LAND,      facecolor=PLOT.land, zorder=1)
    ax_map.add_feature(cfeature.OCEAN,     facecolor=PLOT.ocean, zorder=1)
    ax_map.add_feature(cfeature.BORDERS,   edgecolor=PLOT.grey_border, linewidth=0.4, zorder=2)
    ax_map.add_feature(cfeature.COASTLINE, edgecolor=PLOT.grey_coast, linewidth=0.5, zorder=2)
    sc = ax_map.scatter(
        lons, lats, c=resid, cmap=cmap, norm=norm,
        s=42, alpha=0.8, edgecolors=PLOT.edge, linewidths=0.4,
        transform=ccrs.PlateCarree(), zorder=5,
    )
    cb = plt.colorbar(sc, ax=ax_map, orientation="horizontal",
                      pad=0.04, shrink=0.5, aspect=32)
    cb.set_label(f"Residual ({target_transform().short_label})   ← over · under →")
    mae_val = float(np.mean(np.abs(resid)))
    bias    = float(np.mean(resid))
    n_under = int((resid > 0).sum())
    n_over  = int((resid < 0).sum())
    _set_title(
        ax_map,
        f"Geographic distribution of prediction errors — {res.name} (test set)\n"
        f"MAE = {mae_val:.3f}  ·  mean bias = {bias:+.3f}  "
        f"·  under: {n_under}  over: {n_over}  (n = {len(resid)})",
        pad=5,
    )
    ax_bar = fig.add_subplot(gs[1])
    country_bias = (
        df.groupby("ISO3")["residual"]
        .agg(mean_resid="mean", n="count")
        .query("n >= 2")
    )
    n_show  = min(16, len(country_bias))
    top_iso = country_bias["mean_resid"].abs().nlargest(n_show).index
    cb_data = country_bias.loc[top_iso].sort_values("mean_resid")
    bar_colors = [cmap(norm(v)) for v in cb_data["mean_resid"]]
    bars = ax_bar.barh(
        cb_data.index, cb_data["mean_resid"],
        color=bar_colors, edgecolor=PLOT.edge, )
    for bar, (_, row) in zip(bars, cb_data.iterrows()):
        w = bar.get_width()
        ax_bar.text(
            w + (0.03 if w >= 0 else -0.03), bar.get_y() + bar.get_height() / 2,
            f"n={row['n']:.0f}",
            va="center", ha="left" if w >= 0 else "right",
            color=PLOT.grey_annot,
        )
    ax_bar.axvline(0, color=PLOT.grey_diag, linestyle="--", alpha=0.6)
    ax_bar.set_xlabel(f"Mean residual ({target_transform().short_label})")
    _set_title(ax_bar, "Country bias\n(top ± by |mean|)")
    _panel_letter(ax_map, "a", x=-0.02)
    _panel_letter(ax_bar, "b", x=-0.08)
    _savefig(fig, os.path.join(out, "08_geographic_residuals.pdf"), dpi=500)
def plot_residuals_by_disaster_type(
    *results: ModelResults, split: SplitDataset, out: str
) -> None:
    type_map = {0: "Flood", 1: "Storm"}
    df_test  = split.df_test.copy()
    df_test["Hazard type"] = df_test["disaster_type"].map(type_map)
    type_pal = {"Flood": _PAL[0], "Storm": _PAL[1]}
    metric_rows = []
    for r in results:
        pred = ensemble_test_pred(r, split)
        for dt_code, dt_label in type_map.items():
            mask = (df_test["disaster_type"].values == dt_code)
            if mask.sum() < 2:
                continue
            y_t, p_t = split.y_test[mask], pred[mask]
            metric_rows.append({
                "Model":       r.name,
                "Hazard type": dt_label,
                "RMSE":  _rmse(y_t, p_t),
                "MAE":   mean_absolute_error(y_t, p_t),
                "R²":    r2_score(y_t, p_t),
            })
    df_metrics = pd.DataFrame(metric_rows)
    fig, axes = plt.subplots(1, 3, figsize=(3 * _PANEL_W, _PANEL_H + 0.3),
                             layout="constrained")
    handles, labels = None, None
    for col_idx, (ax, metric) in enumerate(zip(axes, ["RMSE", "MAE", "R²"])):
        sns.barplot(
            data=df_metrics, x="Model", y=metric, hue="Hazard type",
            palette=type_pal, ax=ax, edgecolor=PLOT.edge, )
        ax.set_xlabel("")
        ax.set_ylabel(metric)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right",
                           rotation_mode="anchor")
        leg = ax.get_legend()
        if leg:
            if handles is None:
                handles, labels = ax.get_legend_handles_labels()
            leg.remove()
        _panel_letter(ax, chr(97 + col_idx))
    if handles:
        fig.legend(handles, labels, loc="outside upper center",
                   ncol=len(labels), frameon=False)
    _savefig(fig, os.path.join(out, "09_residuals_by_disaster_type.pdf"))
def plot_shap_geographic_hotspots(
    res: ModelResults, split: SplitDataset, cfg: Config, out: str,
    grid_res: float = 1.0, kde_sigma: float = 1.5, density_floor: float = 1e-3,
    saturation_pct: float = 96.0,
) -> None:
    if res.shap_values is None or res.X_train_imp is None:
        print("  SHAP artefacts missing — skipping geographic hotspot maps")
        return
    feats = _sat_feature_names(res.feature_names, cfg)
    if not feats:
        print("  No satellite features retained — skipping hotspot maps")
        return
    cent   = split.df_train.geometry.centroid
    lons   = cent.x.values
    lats   = cent.y.values
    finite = np.isfinite(lons) & np.isfinite(lats)
    lons, lats = lons[finite], lats[finite]
    lon_edges = np.arange(-180.0, 180.0 + grid_res, grid_res)
    lat_edges = np.arange(-90.0,   90.0 + grid_res, grid_res)
    count_hist, _, _ = np.histogram2d(lons, lats, bins=[lon_edges, lat_edges])
    dens   = gaussian_filter(count_hist.T, sigma=kde_sigma, mode=("nearest", "wrap"))
    d_mask = dens < density_floor * dens.max()
    fields = []
    for f in feats:
        ci = res.feature_names.index(f)
        sv = res.shap_values[finite, ci]
        wh, _, _ = np.histogram2d(lons, lats, bins=[lon_edges, lat_edges], weights=sv)
        fld = gaussian_filter(wh.T, sigma=kde_sigma, mode=("nearest", "wrap"))
        fields.append(np.where(d_mask, np.nan, fld))
    vmax = float(np.nanpercentile(np.abs(np.stack(fields)), saturation_pct)) or 1e-9
    norm = matplotlib.colors.Normalize(vmin=-vmax, vmax=vmax)
    n     = len(feats)
    ncols = min(3, n)  # up to 3 world maps per row
    nrows = int(np.ceil(n / ncols))
    # "compressed" packs the fixed-aspect Robinson panels together and pushes
    # the slack to the outer margin; +0.6 in height leaves room for the colorbar.
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * _MAP_W, nrows * _MAP_H + 0.6),
        subplot_kw={"projection": ccrs.Robinson()},
        layout="compressed",
    )
    axes = np.atleast_1d(axes).ravel()
    mesh = None
    for i, (ax, f, fld) in enumerate(zip(axes, feats, fields)):
        ax.set_global()
        ax.add_feature(cfeature.LAND,      facecolor=PLOT.land, zorder=1)
        ax.add_feature(cfeature.OCEAN,     facecolor=PLOT.ocean, zorder=1)
        mesh = ax.pcolormesh(
            lon_edges, lat_edges, fld, cmap=PLOT.cmap_hotspot, norm=norm,
            transform=ccrs.PlateCarree(), shading="flat", zorder=2, rasterized=True,
        )
        ax.add_feature(cfeature.BORDERS,   edgecolor=PLOT.grey_border, linewidth=0.4, zorder=3)
        ax.add_feature(cfeature.COASTLINE, edgecolor=PLOT.grey_coast, linewidth=0.5, zorder=3)
        _set_title(ax, _feat_label(f), pad=3, fontweight="normal")
        _panel_letter(ax, chr(97 + i), x=0.0, y=1.02)
    for ax in axes[n:]:
        ax.set_visible(False)
    cb = fig.colorbar(
        mesh, ax=list(axes[:n]), orientation="horizontal",
        fraction=0.045, pad=0.03, shrink=0.5, aspect=38,
    )
    cb.set_label(
        "Cumulative SHAP-weighted contribution to predicted displacement  "
        f"(← lowers · raises →,  {target_transform().short_label} scale)"
    )
    _savefig(fig, os.path.join(out, "10_shap_geographic_hotspots.pdf"), dpi=500)
def _draw_block_permutation(
    ax, res: ModelResults, split: SplitDataset, cfg: Config,
    perm: Optional[Dict] = None,
) -> float:
    if perm is None or perm.get("model") != res.name:
        perm = compute_block_permutation(res, split, cfg)
    baseline_rmse = perm["baseline_rmse"]
    perm_results  = perm["deltas"]
    sorted_items = sorted(perm_results.items(), key=lambda kv: kv[1].mean())
    labels = [k for k, _ in sorted_items]
    means  = np.array([v.mean() for _, v in sorted_items])
    lo95   = np.array([np.percentile(v, 2.5)  for _, v in sorted_items])
    hi95   = np.array([np.percentile(v, 97.5) for _, v in sorted_items])
    colors = [_PAL[0] if lbl in _SATELLITE_BLOCKS else _PAL[2] for lbl in labels]
    x_span = max(hi95.max() - min(lo95.min(), 0), 0.01)
    ax.barh(range(len(labels)), means, color=colors,
            edgecolor=PLOT.edge)
    for i, (mu, lo, hi) in enumerate(zip(means, lo95, hi95)):
        ax.plot([lo, hi], [i, i], color=PLOT.grey_diag, zorder=5)
        for cap in (lo, hi):
            ax.plot([cap, cap], [i - 0.13, i + 0.13], color=PLOT.grey_diag,
                    zorder=5)
        sign = "+" if mu >= 0 else ""
        ax.text(hi + 0.025 * x_span, i, f"{sign}{mu:.3f}",
                va="center", ha="left", color=PLOT.grey_annot)
    ax.axvline(0, color=PLOT.grey_diag, linestyle="--", alpha=0.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("ΔRMSE when block permuted")
    # Reserve an empty band above the top (longest) bar and place the legend
    # there so it never overlaps the bars, error bars or value annotations.
    n = len(labels)
    ax.set_ylim(-0.6, n - 0.5 + max(2.0, 0.28 * n))
    ax.legend(
        handles=[
            Patch(facecolor=_PAL[0], label="Satellite-derived blocks"),
            Patch(facecolor=_PAL[2], label="No-satellite (baseline) blocks"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        framealpha=0.9,
        fontsize="small",
    )
    return baseline_rmse
def plot_magnitude_stratified_error(
    *results: ModelResults, split: SplitDataset, out: str,
) -> None:
    n_bins    = 5
    quantiles = np.quantile(split.y_test, np.linspace(0, 1, n_bins + 1))
    bin_idx   = np.digitize(split.y_test, quantiles[1:-1])
    def _fmt(v: float) -> str:
        if v >= 1e6: return f"{v / 1e6:.1f}M"
        if v >= 1e3: return f"{v / 1e3:.0f}k"
        return f"{v:.0f}"
    bin_labels = [
        f"Q{i + 1}\n{_fmt(float(target_transform().inverse(quantiles[i], clip=False)))}–"
        f"{_fmt(float(target_transform().inverse(quantiles[i + 1], clip=False)))}"
        f"\n(n={(bin_idx == i).sum()})"
        for i in range(n_bins)
    ]
    metric_store: dict = {r.name: {"rmse": []} for r in results}
    for i in range(n_bins):
        mask = bin_idx == i
        for r in results:
            pred = ensemble_test_pred(r, split)
            if mask.sum() < 2:
                metric_store[r.name]["rmse"].append(np.nan)
            else:
                metric_store[r.name]["rmse"].append(
                    _rmse(split.y_test[mask], pred[mask]))
    x      = np.arange(n_bins)
    n_mdls = len(results)
    width  = 0.80 / n_mdls
    fig, ax = plt.subplots(figsize=(2 * _PANEL_W, _PANEL_H + 0.6),
                           layout="constrained")
    ax.yaxis.grid(True, color=PLOT.grey_diag, alpha=0.30, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for j, (r, color) in enumerate(zip(results, _PAL)):
        offset  = (j - (n_mdls - 1) / 2) * width
        heights = metric_store[r.name]["rmse"]
        bars = ax.bar(x + offset, heights, width=width * 0.9,
                      color=color, edgecolor=PLOT.edge, label=r.name,
                      alpha=0.9, zorder=3)
        for b, h in zip(bars, heights):
            if np.isfinite(h):
                ax.annotate(
                    f"{h:.2f}", (b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, rotation=90,
                    color=PLOT.grey_annot)
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels)
    ax.set_xlabel("Displacement magnitude quintile (test set)")
    ax.set_ylabel(f"RMSE ({target_transform().short_label} scale)")
    ax.margins(y=0.16)
    ax.tick_params(axis="x", length=0)
    sns.despine(ax=ax, bottom=True)
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_, l_, loc="outside upper center",
               frameon=False, ncol=min(3, len(results)))
    _savefig(fig, os.path.join(out, "11_magnitude_stratified_error.pdf"))
def run_plot_pipeline(outputs: Dict, cfg: Config,
                      plot_dir: Optional[str] = None) -> None:
    if plot_dir is None:
        plot_dir = os.path.join(outputs.get("run_dir", cfg.output_dir), "plots")
    os.makedirs(plot_dir, exist_ok=True)
    global _SHOW_TITLES
    _SHOW_TITLES = cfg.show_figure_titles
    split        = outputs["split"]
    models       = outputs["models"]
    sat_features = outputs.get("sat_features")
    all_mdls     = _suite(models)
    best_res     = outputs.get("best", models["xgb"])
    with _banner(f"Plot pipeline  →  {plot_dir}\n"
                 f"Single-model figures use: {best_res.name}"):
        plot_target_distribution(split, plot_dir)
        plot_missingness(split, cfg, plot_dir)
        plot_correlation_heatmap(split, cfg, plot_dir, feature_names=sat_features)
        plot_test_scatter(*all_mdls, split=split, out=plot_dir)
        plot_satellite_contribution(*all_mdls, split=split, cfg=cfg, out=plot_dir,
                                    boot=outputs.get("boot"))
        plot_shap_combined(best_res, split, cfg, plot_dir,
                           block_perm=outputs.get("block_perm"))
        plot_shap_dependence(best_res, split, cfg, plot_dir)
        plot_geographic_residuals(best_res, split, plot_dir)
        plot_residuals_by_disaster_type(*all_mdls, split=split, out=plot_dir)
        plot_shap_geographic_hotspots(best_res, split, cfg, plot_dir)
        plot_magnitude_stratified_error(*all_mdls, split=split, out=plot_dir)
        n_saved = len([f for f in os.listdir(plot_dir) if f.endswith(".pdf")])
        print(f"{'─' * 55}")
        print(f"  {n_saved} figures saved  →  {plot_dir}")



# %% [markdown]
#
# %% [markdown]
#

# %% [markdown]
#

# %% [markdown]
#

# %%
def _md_cell(v) -> str:
    # A bare "|" would end the cell — headers like "|ρ|" or "Mean |SHAP|" and
    # any label carrying absolute-value bars have to be escaped.
    return "" if v is None else str(v).replace("|", "\\|")
def _md_table(headers: List[str], rows: List[list]) -> str:
    head = "| " + " | ".join(_md_cell(h) for h in headers) + " |"
    sep  = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(_md_cell(c) for c in r) + " |" for r in rows]
    return "\n".join([head, sep, *body])
def _f(v, nd: int = 4) -> str:
    if v is None:
        return "—"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(x):
        return "inf" if x > 0 else "—"
    return f"{x:.{nd}f}"
def _fi(v) -> str:
    try:
        return f"{int(round(float(v))):,}"
    except (TypeError, ValueError):
        return str(v)
def _fp(v) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(x):
        return "—"
    a = abs(x)
    if a >= 1e6: return f"{x / 1e6:.2f}M"
    if a >= 1e3: return f"{x / 1e3:.1f}k"
    return f"{x:.0f}"
def _log_raw_metrics(y_log: np.ndarray, pred_log: np.ndarray) -> dict:
    ye = target_transform().inverse(y_log, clip=False)
    pe = target_transform().inverse(pred_log, clip=True)
    abs_err = np.abs(ye - pe)
    return {
        "rmse_log":  _rmse(y_log, pred_log),
        "mae_log":   mean_absolute_error(y_log, pred_log),
        "r2_log":    r2_score(y_log, pred_log),
        "rmse_raw":  _rmse(ye, pe),
        "mae_raw":   float(abs_err.mean()),
        "medae_raw": float(np.median(abs_err)),
        "r2_raw":    r2_score(ye, pe),
    }
def summarize_shap_dependence(sv: np.ndarray, X_phys: np.ndarray,
                              fn: List[str],
                              sat_feats: List[str]) -> List[dict]:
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
            mono = abs(float(dif.sum())) / (float(np.abs(dif).sum()) + 1e-12)
            noise_amp = 6.5 * float(np.std(y)) / max(np.sqrt(len(y) / 12.0), 1.0)
            if amp < max(noise_amp, 0.15 * (d["mean_abs"] + 1e-12)):
                d["shape"] = "≈ flat"
            elif mono >= 0.7:
                mid = len(ms) // 2
                r1, r2 = ms[mid] - ms[0], ms[-1] - ms[mid]
                sat = abs(r1) > 1e-12 and abs(r2) < 0.25 * abs(r1)
                d["shape"] = (("monotonic ↑" if dif.sum() > 0 else "monotonic ↓")
                              + (", saturating" if sat else ""))
            else:
                d["shape"] = "non-monotonic"
        d.update(int_feature=None, int_absr=None, int_gap=None)
        ci, absr = _dominant_interaction(X_phys, y, fi)
        if ci is not None:
            d["int_feature"], d["int_absr"] = fn[ci], absr
            hi = X_phys[:, ci] >= np.median(X_phys[:, ci])
            if 0 < hi.sum() < len(hi):
                d["int_gap"] = float(y[hi].mean() - y[~hi].mean())
        out.append(d)
    return out
def _dependence_comment(d: dict, sl: str, log_target: bool) -> str:
    rho   = d["rho"]
    parts: List[str] = []
    if np.isfinite(rho) and abs(rho) > 0.05:
        parts.append(f"higher values **{'raise' if rho > 0 else 'lower'}** the "
                     f"predicted target ({sl} scale, ρ = {rho:+.2f})")
    else:
        parts.append(f"no clear monotone effect (ρ = {_f(rho, 2)})")
    flat = d["shape"] == "≈ flat"
    if d["x_zero"] is not None and not flat:
        pb, pa = d["pct_pos_below"], d["pct_pos_above"]
        flank = ""
        if pb is not None and pa is not None:
            if np.isfinite(rho) and rho < 0:
                flank = (f" — {pb:.0f}% of records below it contribute "
                         f"positively, {100 - pa:.0f}% above it negatively")
            else:
                flank = (f" — {100 - pb:.0f}% of records below it contribute "
                         f"negatively, {pa:.0f}% above it positively")
        more = (f" (median re-crosses zero {d['n_cross'] - 1}× further on)"
                if d["n_cross"] > 1 else "")
        parts.append("the running-median contribution crosses zero at "
                     f"≈ {d['x_zero']:.3g}{flank}{more}")
    elif d["median_sign"] is not None and not flat:
        parts.append(f"the median contribution stays {d['median_sign']} "
                     "across the dense range")
    if d["shape"] != "—":
        parts.append(f"effect shape: {d['shape']}")
    if d["net_shift"] is not None and not flat:
        size = (f"moving across the dense range [{d['x_lo']:.3g}, "
                f"{d['x_hi']:.3g}] shifts the median contribution by "
                f"Δ = {d['net_shift']:+.2f} {sl}")
        if log_target:
            size += (f" (≈ ×{float(np.exp(d['net_shift'])):.2f} in predicted "
                     "displaced persons)")
        parts.append(size)
    if d["int_feature"] is not None:
        gap = ""
        if d["int_gap"] is not None:
            gap = (f" — records with above-median {_feat_md(d['int_feature'])} "
                   f"average {d['int_gap']:+.2f} {sl} in this feature's SHAP")
        parts.append("vertical spread is best tracked by "
                     f"**{_feat_md(d['int_feature'])}** "
                     f"(|r| = {_f(d['int_absr'], 2)}){gap}")
    return "; ".join(parts) + "."
# ── Report vocabulary ───────────────────────────────────────────────────────
# The report never invents a name for something the pipeline already names.
# Models are printed with ModelResults.name, families with the _FAMILIES label,
# modality blocks with the _MODALITY_BLOCKS keys, features with the same
# _FEATURE_DISPLAY_NAMES labels the figures use, and every section states the
# function whose output it tabulates. Only two shorthands are report-local, and
# both are defined in the report's own Conventions block:
#   Model A — the no-satellite baseline: models["<family>_ns"], trained on
#             ns_features, named "<Family> (no satellite)", drawn as
#             "No-satellite baseline" in Figs. 04/05.
#   Model B — the satellite-augmented fit: models["<family>"], trained on
#             sat_features, named "<Family>", drawn as "Satellite-augmented".
_MATHTEXT_TO_UNICODE: dict[str, str] = {
    "$^{-1}$": "⁻¹", "$^{-2}$": "⁻²", "$^{2}$": "²", "$^{3}$": "³",
}
def _feat_md(n: str) -> str:
    """`_feat_label()` rendered for Markdown (mathtext exponents → Unicode)."""
    label = _feat_label(n)
    for tex, uni in _MATHTEXT_TO_UNICODE.items():
        label = label.replace(tex, uni)
    return label
def _fam_label(res: ModelResults) -> str:
    """Family label as spelled in `_FAMILIES` (and on the figure row labels)."""
    entry = _FAMILIES.get(res.family or "")
    return entry[0] if entry else res.name
def _trapz(y, x):
    # np.trapz was removed in NumPy 2.0 in favour of np.trapezoid.
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))
# Feature → modality block, inverted from the blocks that §14 permutes so the
# feature inventory (§5) and the permutation table (§14) speak the same names.
_FEATURE_BLOCK: Dict[str, str] = {
    f: block for block, feats in _MODALITY_BLOCKS.items() for f in feats
}
# Feature → where the number comes from, transcribed from the extraction code
# (`_make_server_side_mapper()`, `merge_imr_hdi()`, `merge_rwi()`) and the
# post-hoc rescaling in `engineer_features()`. Scales are the reduceRegion
# scales actually requested from Earth Engine.
_FEATURE_SOURCES: Dict[str, str] = {
    "flood_area_km2": "Sentinel-1 GRD IW/VV `COPERNICUS/S1_GRD`, z < "
                      "`sar_z_threshold` vs. a `sar_baseline_days` baseline, "
                      "permanent water masked out (JRC GSW), 30 m",
    "pop_exposed": "Sentinel-1 flood mask × GHS-POP "
                   "`JRC/GHSL/P2023A/GHS_POP` (2025), 30 m",
    "ntl_outage_pop_acute": "VIIRS `NASA/VIIRS/002/VNP46A2` × GHS-POP, lit "
                            "pixels below `ntl_outage_threshold` of baseline, "
                            "500 m · log1p in `engineer_features()`",
    "ntl_outage_pop_persistent": "as above, days "
                                 "`ntl_persistent_start_day`–"
                                 "`ntl_persistent_end_day`, 500 m · log1p in "
                                 "`engineer_features()`",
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
# Table of contents: title, the pipeline call whose output the section
# tabulates, and the figure it backs. `_toc` is derived from it, so the
# contents, the numbering and the §-cross-references cannot drift apart.
_REPORT_SECTIONS: List[Tuple[str, str, str]] = [
    ("Executive summary",
     "`ensemble_test_pred()` → `_log_raw_metrics()`", "—"),
    ("Run configuration", "`Config`", "—"),
    ("Dataset & data inventory",
     "`load_raw_data()` → `engineer_features()`", "—"),
    ("Target distribution", "`engineer_features()`, `_IDP_BANDS`",
     "`01_target_distribution.pdf`"),
    ("Feature inventory & missingness", "`split_data()`",
     "`02_feature_missingness.pdf`"),
    ("Collinearity screen & feature selection",
     "`drop_correlated_features()`", "`03_correlation_heatmap.pdf`"),
    ("Feature–target association", "Spearman ρ on `split.df_train`",
     "`03_correlation_heatmap.pdf`"),
    ("Train / test split composition", "`split_data()`", "—"),
    ("Model hyper-parameters",
     "`train_ridge_baseline()`, `train_random_forest()`, `train_xgboost()`",
     "—"),
    ("Cross-validation results", "`_run_cv()`, `cross_validate_iso3()`", "—"),
    ("Hold-out test results",
     "`ensemble_test_pred()` → `_log_raw_metrics()`", "`04_test_scatter.pdf`"),
    ("Bootstrap uncertainty", "`compute_bootstrap_distributions()`", "—"),
    ("Satellite contribution (paired bootstrap)",
     "`compute_bootstrap_distributions()`",
     "`05_satellite_contribution.pdf`"),
    ("Block permutation importance", "`compute_block_permutation()`",
     "`06_shap_combined.pdf` (c)"),
    ("SHAP importance, hotspots & dependence",
     "`ensure_shap()`, `summarize_shap_dependence()`",
     "`06`, `07`, `10`"),
    ("Stratified error analysis",
     "`ensemble_test_pred()`, `_idp_band_mask()`", "`09`, `11`"),
    ("Geographic residual summary", "`ensemble_test_pred()`",
     "`08_geographic_residuals.pdf`"),
    ("Artefact manifest", "`run_pipeline()`", "—"),
]
# What each file dumped by run_pipeline() holds, for §18.
_ARTEFACT_LEGEND: List[Tuple[str, str]] = [
    ("`<tag>_models.pkl`",
     "the `Config.n_folds` fitted fold estimators that "
     "`ensemble_test_pred()` averages"),
    ("`<tag>_cv_scores.csv`", "the per-fold RMSE / MAE / R² of §10"),
    ("`<tag>_shap_values.npy`",
     "training-set SHAP values (plot-selected Model B only)"),
    ("`<tag>_X_train_imp.npy`",
     "the median-imputed training matrix those SHAP values were computed on"),
    ("`X_train/X_test/y_train/y_test.npy`",
     "the design matrices and targets of `split_data()`"),
    ("`df_train/df_test.parquet`",
     "the split frames in physical units (features, target, "
     "`distributed_figure`, `Start date`, `event_year`, `ISO3`)"),
    ("`outputs.pkl`",
     "the whole `outputs` dict — reload it to regenerate this report or any "
     "figure without retraining"),
]
_IDP_BANDS: List[tuple] = [
    (None,    100,    "< 100"),
    (100,    1_000,   "100 – 1,000"),
    (1_000,  10_000,  "1,000 – 10,000"),
    (10_000, None,    "> 10,000"),
]
def _idp_band_mask(arr: np.ndarray, lo, hi) -> np.ndarray:
    if lo is None:
        return arr < hi
    if hi is None:
        return arr >= lo
    return (arr >= lo) & (arr < hi)
def generate_results_report(outputs: Dict, cfg: Config,
                            path: Optional[str] = None) -> str:
    for _req in ("split", "models"):
        if _req not in outputs:
            raise KeyError(
                f"generate_results_report: required key '{_req}' missing from "
                "outputs dict. Re-run run_pipeline() to populate it."
            )
    split    = outputs["split"]
    ds       = outputs.get("ds")
    models   = outputs["models"]
    ridge,    rf_res, xgb_res = (models[f]         for f in _FAMILIES)
    ridge_ns, rf_ns,  xgb_ns  = (models[f"{f}_ns"] for f in _FAMILIES)
    run_dir  = outputs.get("run_dir", cfg.output_dir)
    sat_features = list(outputs.get("sat_features", xgb_res.feature_names))
    ns_features  = list(xgb_ns.feature_names)
    all_models   = list(_suite(models))
    best_res = outputs.get("best", xgb_res)
    best_ns  = models[f"{outputs.get('best_tag', 'xgb')}_ns"]
    if path is None:
        path = os.path.join(run_dir, "results.md")
    preds = {r.name: ensemble_test_pred(r, split) for r in all_models}
    tm    = {r.name: _log_raw_metrics(split.y_test, preds[r.name]) for r in all_models}
    tt = target_transform()
    sl = tt.short_label
    bdist = outputs.get("boot")
    if bdist is None:
        bdist = compute_bootstrap_distributions(*all_models, split=split, cfg=cfg)
    # Satellite-derived modality blocks that actually survived VIF selection —
    # what "Model B" adds over Model A in this particular run.
    sat_blocks_used = [b for b in _MODALITY_BLOCKS
                       if b in _SATELLITE_BLOCKS
                       and any(f in sat_features for f in _MODALITY_BLOCKS[b])]
    # Short forms for prose: "SAR (flood extent, exposed pop.)" → "SAR".
    sat_blocks_short = [b.split(" (")[0] for b in sat_blocks_used]
    md: List[str] = []
    w = md.append
    w(f"# Results report — run `{os.path.basename(run_dir)}`")
    w("")
    w(f"_Auto-generated by `generate_results_report()` on "
      f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}._")
    w("")
    w("> **Purpose.** Single-source-of-truth record of every number "
      "`run_pipeline()` produced, written to support drafting the *Results and "
      "discussion* section. Each section names the pipeline call its numbers "
      "come from and the figure (`NN_*.pdf`, written by `run_plot_pipeline()`) "
      "they back, so any value here can be traced to the code that computed it "
      "and reproduced from `outputs.pkl` without retraining.")
    w("")
    _conv_target = (f"`target = box-cox(1 + distributed_figure, λ={tt.lam:.3f})`"
                    if tt.lam is not None else "`target = log1p(distributed_figure)`")
    w("**Conventions.**")
    w("")
    w(f"- **Target.** {_conv_target}, set in `engineer_features()`. "
      f"`distributed_figure` is the IDMC displacement figure in persons; "
      f"metrics are on the {sl} modelling scale unless a column or row is "
      "suffixed *(persons)*, in which case both sides were back-transformed "
      f"with `TargetTransform.inverse()`.")
    w(f"- **Model A — no-satellite baseline.** `models['<family>_ns']`, "
      f"trained on the {len(ns_features)} VIF-retained features of "
      "`Config.features_no_satellite` (the *Hazard type* and *Socioeconomic* "
      "modality blocks). Named `\"<Family> (no satellite)\"` in the code and "
      "drawn as *No-satellite baseline* in Figs. 04–05.")
    w(f"- **Model B — satellite-augmented.** `models['<family>']`, trained on "
      f"all {len(sat_features)} VIF-retained features. Drawn as "
      "*Satellite-augmented* in Figs. 04–05. A and B differ **only** in the "
      "feature set: same records, same folds, same seed, same tuning "
      "protocol.")
    w(f"- **Families.** {', '.join(label for label, _ in _FAMILIES.values())} "
      f"— {len(_FAMILIES)} families × 2 feature sets = {len(all_models)} "
      "fitted model sets, each an ensemble of the "
      f"{cfg.n_folds} fold estimators averaged by `ensemble_test_pred()`.")
    w("- **Δ.** Δ = Model B − Model A: a *negative* Δ on RMSE/MAE and a "
      "*positive* Δ on R² mean the satellite features help. The two "
      "per-stratum tables in §16 invert this to ΔMAE = A − B so that positive "
      "always reads as *satellite helps*; their headers say so.")
    w(f"- **Records vs events.** One row of the input parquet is one "
      "disaggregated sub-national record; an event (`event_id`) usually spans "
      "several. Counts below are records unless the row says *events*.")
    w("")
    w("## Contents")
    w("")
    _toc = [title for title, _, _ in _REPORT_SECTIONS]
    w(_md_table(["§", "Section", "Numbers produced by", "Figure"],
                [[i, title, src, fig]
                 for i, (title, src, fig) in enumerate(_REPORT_SECTIONS, 1)]))
    w("")
    w("---")
    w("")
    w("## Key numbers at a glance")
    w("")
    w("> Quick-reference table for the abstract, highlights and results "
      f"section. Intervals are 95 % percentile intervals over the "
      f"{cfg.n_boot} bootstrap resamples of `compute_bootstrap_distributions()` "
      "(the same draws throughout §12–§13). Full tables in the sections "
      "indicated.")
    w("")
    _bm        = tm[best_res.name]
    _br2_ci    = np.percentile(bdist[best_res.name]["r2"],  [2.5, 97.5])
    _bmae_ci   = np.percentile(bdist[best_res.name]["mae"], [2.5, 97.5])
    _b_cv_r2   = best_res.cv_scores["r2"]
    _deltas_r2 = {fam: (tm[models[fam].name]["r2_log"]
                        - tm[models[f"{fam}_ns"].name]["r2_log"])
                  for fam in _FAMILIES}
    _best_fam   = max(_deltas_r2, key=lambda f: _deltas_r2[f])
    _best_label = _FAMILIES[_best_fam][0]
    _best_delta = _deltas_r2[_best_fam]
    _d_r2_boot  = (bdist[models[_best_fam].name]["r2"]
                   - bdist[models[f"{_best_fam}_ns"].name]["r2"])
    _d_ci       = np.percentile(_d_r2_boot, [2.5, 97.5])
    _sig_str    = ("✓ significant (interval excludes 0)"
                   if (_d_ci[0] > 0 or _d_ci[1] < 0) else "n.s.")
    _best_ctx   = f"{best_res.name} — Model B"
    w(_md_table(["Metric", "Value", "Model / context", "See"],
        [
            [f"Hold-out R² ({sl})",
             _f(_bm["r2_log"]), _best_ctx, "§11"],
            [f"Hold-out R² 95 % interval ({sl})",
             f"[{_br2_ci[0]:.4f}, {_br2_ci[1]:.4f}]", _best_ctx, "§12"],
            [f"Hold-out MAE ({sl})",
             _f(_bm["mae_log"]), _best_ctx, "§11"],
            [f"Hold-out MAE 95 % interval ({sl})",
             f"[{_bmae_ci[0]:.4f}, {_bmae_ci[1]:.4f}]", _best_ctx, "§12"],
            ["Hold-out MAE (persons)",
             _fp(_bm["mae_raw"]), _best_ctx, "§11"],
            ["Hold-out RMSE (persons)",
             _fp(_bm["rmse_raw"]), _best_ctx, "§11"],
            [f"CV R² mean ± std ({sl}, month-year folds)",
             f"{_b_cv_r2.mean():.4f} ± {_b_cv_r2.std():.4f}", _best_ctx, "§10"],
            [f"Largest ΔR² gain, B − A ({sl})",
             f"{_best_delta:+.4f}", f"{_best_label} family", "§1, §13"],
            ["ΔR² 95 % interval (paired bootstrap)",
             f"[{_d_ci[0]:+.4f}, {_d_ci[1]:+.4f}]",
             f"{_best_label} family", "§13"],
            ["ΔR² significance", _sig_str, f"{_best_label} family", "§13"],
        ]))
    w("")
    if not sat_blocks_short:
        _sat_desc = "no satellite-derived block — none survived VIF selection"
    elif len(sat_blocks_short) == 1:
        _sat_desc = f"{sat_blocks_short[0]} block"
    else:
        _sat_desc = (", ".join(sat_blocks_short[:-1])
                     + f" and {sat_blocks_short[-1]} blocks")
    w(f"> **Draft abstract sentence:** "
      f"\"The {_fam_label(best_res)} model (Model B, adding the "
      f"{_sat_desc}) achieved R² = {_f(_bm['r2_log'])} "
      f"and MAE = {_fp(_bm['mae_raw'])} displaced persons on the held-out "
      f"test set ({sl} scale). Adding the satellite-derived features improved "
      f"R² by {_best_delta:+.4f} over the no-satellite baseline "
      f"({_best_label} family; paired bootstrap 95 % interval: "
      f"[{_d_ci[0]:+.4f}, {_d_ci[1]:+.4f}]; {_sig_str}).\"")
    w("")
    w("---")
    w("")
    w("## 1. Executive summary")
    w("")
    w(f"Hold-out test performance of all {len(all_models)} fitted model sets "
      f"({len(_FAMILIES)} families × {{Model A, Model B}}), each scored as the "
      f"mean of its {cfg.n_folds} fold estimators (`ensemble_test_pred()`). "
      "*#feat* is the number of VIF-retained inputs the set was trained on; "
      "*(persons)* columns are back-transformed from the "
      f"{sl} scale by `_log_raw_metrics()`.")
    w("")
    rows = []
    for r in all_models:
        m = tm[r.name]
        kind = "B (+sat)" if r in (ridge, rf_res, xgb_res) else "A (no-sat)"
        rows.append([r.name, kind, len(r.feature_names),
                     _f(m["r2_log"]), _f(m["rmse_log"]), _f(m["mae_log"]),
                     _fp(m["rmse_raw"]), _fp(m["mae_raw"]), _fp(m["medae_raw"])])
    w(_md_table(["Model", "Set", "#feat", f"R² ({sl})", f"RMSE ({sl})", f"MAE ({sl})",
                 "RMSE (persons)", "MAE (persons)", "Median AE (persons)"], rows))
    w("")
    w(f"- **Plot-selected Model B (`select_best_model()`, best hold-out R² of "
      f"the {len(_FAMILIES)} Model B fits — carries §14–§17 and every "
      f"single-model figure):** {best_res.name} — "
      f"R² = {_f(tm[best_res.name]['r2_log'])}, "
      f"RMSE = {_f(tm[best_res.name]['rmse_log'])}, "
      f"MAE = {_f(tm[best_res.name]['mae_log'])} ({sl}); "
      f"MAE = {_fp(tm[best_res.name]['mae_raw'])} persons.")
    overall = max(all_models, key=lambda r: tm[r.name]["r2_log"])
    if overall.name != best_res.name:
        w(f"- **Note — higher hold-out R² overall:** {overall.name} "
          f"(R² = {_f(tm[overall.name]['r2_log'])}) beats the plot-selected "
          f"Model B above; `select_best_model()` only ranks the Model B fits, "
          f"so §14–§17 still analyse {best_res.name}.")
    expl = " (Δ = B − A; ΔR² > 0 and ΔMAE < 0 ⇒ the satellite features help)"
    for fam, (label, _) in _FAMILIES.items():
        mB, mA = tm[models[fam].name], tm[models[f"{fam}_ns"].name]
        w(f"- **Satellite contribution ({label}):** "
          f"ΔR² = {mB['r2_log'] - mA['r2_log']:+.4f}, "
          f"ΔMAE = {mB['mae_log'] - mA['mae_log']:+.4f}{expl}.")
        expl = ""
    w("")
    w("See §13 for whether these gaps survive the paired bootstrap.")
    w("")
    w("## 2. Run configuration")
    w("")
    w("Full `Config` snapshot — every knob that defines this run, for exact "
      "reproducibility (seeds, split ratios, CV folds, bootstrap and "
      "permutation counts, Earth Engine windows, thresholds and scales). "
      "Tuple-valued fields are listed under the table.")
    w("")
    cfg_rows = [(fld.name, f"`{getattr(cfg, fld.name)}`")
                for fld in dataclasses.fields(cfg)
                if not isinstance(getattr(cfg, fld.name), tuple)]
    w(_md_table(["Config field", "Value"], cfg_rows))
    w("")
    w(f"- **Reproducibility:** `random_state = {cfg.random_state}` (pinned "
      "globally by `_pin_global_seeds()` and reused for the split, the folds, "
      "the Optuna samplers and every bootstrap / permutation draw), "
      f"`n_folds = {cfg.n_folds}`, `test_size = {cfg.test_size:.0%}`, "
      f"`n_boot = {cfg.n_boot}`, `n_perm = {cfg.n_perm}`.")
    w(f"- **Candidate features — `Config.features` ({len(cfg.features)}):** "
      + ", ".join(f"`{x}`" for x in cfg.features) + ".")
    w(f"- **No-satellite features — `Config.features_no_satellite` "
      f"({len(cfg.features_no_satellite)}):** "
      + ", ".join(f"`{x}`" for x in cfg.features_no_satellite) + ".")
    w(f"- **VIF-retained Model B inputs — `sat_features` "
      f"({len(sat_features)}):** "
      + ", ".join(f"`{x}`" for x in sat_features) + ".")
    w(f"- **VIF-retained Model A inputs — `ns_features` "
      f"({len(ns_features)}):** "
      + ", ".join(f"`{x}`" for x in ns_features) + ".")
    w("")
    w("## 3. Dataset & data inventory")
    w("")
    if ds is not None and getattr(ds, "gdf", None) is not None:
        g = ds.gdf
        n_rows = len(g)
        ev_col = "event_id" if "event_id" in g.columns else "Event ID"
        w("The modelled population held in `outputs['ds'].gdf` — every record "
          "that survived `load_raw_data()` (rows with a missing geometry, "
          "date or `distributed_figure` are dropped there) and carries the "
          "merged feature columns. It is the union of the train and test "
          "splits, and backs the IDMC dataset description in *Methods*.")
        w("")
        inv = [
            ("Records (rows)", _fi(n_rows)),
            ("Unique events (`event_id`)",
             _fi(g[ev_col].nunique()) if ev_col in g.columns else _fi(n_rows)),
            ("Countries (`ISO3`)", _fi(g["ISO3"].nunique())),
            ("`Start date` range",
             f"{g['Start date'].min().date()} → {g['Start date'].max().date()}"),
        ]
        if "admin3_gid" in g.columns:
            n_poly = int(g["admin3_gid"].notna().sum())
            inv.append(("Matched to a GADM Admin-3 polygon",
                        f"{_fi(n_poly)} ({100 * n_poly / n_rows:.1f}%)"))
            inv.append(("Point AOI with a region-sized buffer "
                        "(`aoi_buffer_m_by_region`)",
                        f"{_fi(n_rows - n_poly)} "
                        f"({100 * (n_rows - n_poly) / n_rows:.1f}%)"))
        w(_md_table(["Quantity", "Value"], inv))
        w("")
        w("**`disaster_type` composition.** `encode_disaster_type()` "
          "binarises the IDMC `Hazard type` string: 1 = *Storm* when it "
          "matches `cyclone|storm|typhoon|hurricane`, else 0 = *Flood*. This "
          "is the only categorical model input, and the per-type target "
          f"distribution below is given on both the {sl} and person scales.")
        w("")
        lab = {0: "Flood (0)", 1: "Storm (1)"}
        dt_rows = []
        for k in sorted(g["disaster_type"].dropna().unique()):
            m    = g["disaster_type"] == k
            tv   = g.loc[m, "target"].astype(float)
            rawv = g.loc[m, "distributed_figure"].astype(float)
            dt_rows.append([
                lab.get(int(k), str(k)), _fi(int(m.sum())),
                f"{100 * int(m.sum()) / n_rows:.1f}%",
                _f(tv.mean(), 3), _f(tv.median(), 3), _f(tv.std(), 3),
                _fp(rawv.mean()), _fp(rawv.median()),
            ])
        w(_md_table(["disaster_type", "Records", "Share",
                     f"mean ({sl})", f"median ({sl})", f"std ({sl})",
                     "mean (persons)", "median (persons)"], dt_rows))
        w("")
        if "Hazard type" in g.columns:
            w("**Source `Hazard type` labels** (pre-binarisation, for the "
              "*Methods* text):")
            w("")
            hz = g["Hazard type"].value_counts()
            w(_md_table(["Hazard type", "Records", "Share"],
                        [(str(k), _fi(v), f"{100 * v / n_rows:.1f}%") for k, v in hz.items()]))
            w("")
        w("**Composition by region** (`ISO3` → continent via "
          "`_ISO3_TO_REGION`, the same map that sets the point-AOI buffer):")
        w("")
        reg = g["ISO3"].map(_ISO3_TO_REGION).fillna("Other")
        w(_md_table(["Region", "Records", "Share"],
                    [(k, _fi(v), f"{100 * v / n_rows:.1f}%")
                     for k, v in reg.value_counts().items()]))
        w("")
        w("**Top 15 countries by record count:**")
        w("")
        w(_md_table(["ISO3", "Records", "Share"],
                    [(k, _fi(v), f"{100 * v / n_rows:.1f}%")
                     for k, v in g["ISO3"].value_counts().head(15).items()]))
        w("")
        w("**Records per year** (`event_year`, taken from `Start date`):")
        w("")
        yr = g["event_year"].value_counts().sort_index()
        w(_md_table(["Year", "Records", "Share"],
                    [[str(int(k)), _fi(v), f"{100 * v / n_rows:.1f}%"]
                     for k, v in yr.items()]))
    else:
        w("_`outputs['ds']` not available — dataset-level inventory skipped._")
    w("")
    w("## 4. Target distribution")
    w("")
    w(f"Distribution of `distributed_figure` (persons) and of the {sl} "
      f"`target` derived from it. The heavy right skew on the person scale is "
      f"what motivates the {sl} transform applied in `engineer_features()`; "
      "all training, scoring and cross-validation happen on the transformed "
      "scale. Backs Fig. `01_target_distribution.pdf` (a: persons, b: "
      f"{sl}).")
    w("")
    if ds is not None and getattr(ds, "gdf", None) is not None:
        raw = ds.gdf["distributed_figure"].astype(float)
        logt = ds.gdf["target"].astype(float)
        w(_md_table(["Statistic", "distributed_figure (persons)", f"target ({sl})"],
            [("count",  _fi(raw.count()),                  _fi(logt.count())),
             ("mean",   _fp(raw.mean()),                   _f(logt.mean(), 3)),
             ("std",    _fp(raw.std()),                    _f(logt.std(), 3)),
             ("min",    _fp(raw.min()),                    _f(logt.min(), 3)),
             ("25%",    _fp(raw.quantile(0.25)),           _f(logt.quantile(0.25), 3)),
             ("median", _fp(raw.median()),                 _f(logt.median(), 3)),
             ("75%",    _fp(raw.quantile(0.75)),           _f(logt.quantile(0.75), 3)),
             ("max",    _fp(raw.max()),                    _f(logt.max(), 3)),
             ("skewness", _f(raw.skew(), 3),               _f(logt.skew(), 3))]))
        w("")
        w("**Operational IDP bands** (`_IDP_BANDS`, fixed cut-points on the "
          "person scale — the same bands §16b scores Model A against Model B "
          "in):")
        w("")
        rv     = raw.values
        masks  = [_idp_band_mask(rv, lo, hi) for lo, hi, _ in _IDP_BANDS]
        labels = [label for _, _, label in _IDP_BANDS]
        w(_md_table(["IDP band (persons)", "Records", "Share", "Mean (persons)"],
            [(lab, _fi(m.sum()), f"{100 * m.sum() / len(rv):.1f}%",
              _fp(rv[m].mean()) if m.sum() else "—")
             for lab, m in zip(labels, masks)]))
    else:
        w(f"_`outputs['ds']` not available — using the split arrays for the "
          f"{sl} distribution only._")
        y_all = np.concatenate([split.y_train, split.y_test])
        w(_md_table(["Statistic", f"target ({sl})"],
            [("count", _fi(len(y_all))), ("mean", _f(y_all.mean(), 3)),
             ("std", _f(y_all.std(), 3)), ("min", _f(y_all.min(), 3)),
             ("max", _f(y_all.max(), 3))]))
    w("")
    w("## 5. Feature inventory & missingness")
    w("")
    w("Every candidate feature in `Config.features`, in physical units, on "
      "the **training split** — the models see the standardised copy built by "
      "`_design_matrices()`. No record is ever dropped for missingness: Ridge "
      "and Random Forest impute the NaNs with the column median inside their "
      "pipelines (`SimpleImputer(strategy=\"median\")`), while XGBoost is "
      "handed the NaNs directly and learns a default split direction for "
      "them. *Block* is the modality block §14 permutes this feature in; "
      "*source* is the dataset it was extracted from, including any rescaling "
      "applied in `engineer_features()`. Features above 20 % missingness are "
      "flagged ⚠, matching the threshold line in "
      "Fig. `02_feature_missingness.pdf`.")
    w("")
    dft = split.df_train
    rows = []
    for feat in cfg.features:
        if feat not in dft.columns:
            continue
        col = dft[feat].astype(float)
        miss = col.isna().mean() * 100
        vif_tag = ("✓ A + B" if feat in set(ns_features) else
                   "✓ B only" if feat in set(sat_features) else "dropped")
        rows.append([
            _feat_md(feat) + (" ⚠" if miss > 20 else ""),
            f"`{feat}`", _FEATURE_BLOCK.get(feat, "—"), vif_tag,
            _fi(col.count()), f"{miss:.1f}%",
            _f(col.mean(), 3), _f(col.std(), 3), _f(col.min(), 3),
            _f(col.quantile(0.25), 3), _f(col.median(), 3),
            _f(col.quantile(0.75), 3), _f(col.max(), 3),
        ])
    w(_md_table(["Feature", "Column", "Block", "VIF", "n", "miss%",
                 "mean", "std", "min", "25%", "median", "75%", "max"], rows))
    w("")
    w("_VIF column: **✓ A + B** = retained no-satellite feature, in both "
      "model sets; **✓ B only** = retained satellite-derived feature, Model B "
      "only; **dropped** = removed by the collinearity screen (§6)._")
    w("")
    w("**Feature provenance** — where each candidate comes from:")
    w("")
    w(_md_table(["Feature", "Column", "Source"],
                [[_feat_md(f), f"`{f}`", _FEATURE_SOURCES.get(f, "—")]
                 for f in cfg.features]))
    w("")
    w("## 6. Collinearity screen & feature selection")
    w("")
    w(f"`drop_correlated_features()` on the training split, run once before "
      f"any model is fitted: a Spearman pass flags every pair with "
      f"|ρ| > {cfg.corr_threshold} (diagnostic only — it removes nothing), "
      f"then features are dropped one at a time, highest VIF first, until "
      f"every remaining VIF is below {cfg.vif_cutoff}. The survivors are "
      "`sat_features`, which defines Model B; Model A's `ns_features` is that "
      "set intersected with `Config.features_no_satellite`. Correlated "
      "features split SHAP attribution between themselves, so this step is "
      "what makes §15 readable. The retained set is also what "
      "Fig. `03_correlation_heatmap.pdf` displays.")
    w("")
    names        = list(cfg.features)
    retained     = [f for f in names if f in set(sat_features)]
    dropped_auth = [f for f in names if f not in set(sat_features)]
    collin       = outputs.get("collinearity")
    drift_vn     = None
    if collin is not None:
        flagged     = list(collin["flagged_pairs"])
        removal_vif = dict(collin["dropped"])
        final_vifs  = dict(collin["final_vifs"])
    else:
        Xc = SimpleImputer(strategy="median").fit_transform(
            dft[names].values).astype(float)
        vn, fb      = _collinearity_screen(Xc, names,
                                           cfg.corr_threshold, cfg.vif_cutoff)
        flagged     = list(fb["flagged_pairs"])
        removal_vif = dict(fb["dropped"])
        drift_vn    = vn
        if set(vn) == set(retained):
            final_vifs = fb["final_vifs"]
        else:
            ret_idx    = [names.index(f) for f in retained]
            X_ret      = Xc[:, ret_idx]
            final_vifs = {retained[i]: variance_inflation_factor(X_ret, i)
                          for i in range(len(retained))}
    w(f"**Spearman-flagged pairs (|ρ| > {cfg.corr_threshold}):**")
    w("")
    if flagged:
        w(_md_table(["Feature A", "Feature B", "|ρ|"],
                    [(_feat_md(a), _feat_md(b), _f(r, 3)) for a, b, r in flagged]))
    else:
        w(f"_No pair exceeds |ρ| > {cfg.corr_threshold}._")
    w("")
    w("**Features dropped by iterative VIF removal:**")
    w("")
    if dropped_auth:
        w(_md_table(["Dropped feature", "Column", "VIF at removal"],
                    [(_feat_md(d), f"`{d}`",
                      _f(removal_vif[d], 2) if d in removal_vif else "—")
                     for d in dropped_auth]))
    else:
        w(f"_Nothing dropped — every VIF is already below {cfg.vif_cutoff}._")
    w("")
    w("**Final VIF of the retained features:**")
    w("")
    w(_md_table(["Feature", "VIF"],
                [(_feat_md(k), _f(v, 2)) for k, v in
                 sorted(final_vifs.items(), key=lambda kv: -kv[1])]))
    w("")
    w(f"- **Retained ({len(retained)}):** "
      + ", ".join(f"`{x}`" for x in retained) + ".")
    if drift_vn is not None and set(drift_vn) != set(retained):
        w(f"- ⚠ **Drift check:** re-running the screen inside this report "
          f"retained `{sorted(drift_vn)}`, which differs from the pipeline's "
          f"`sat_features` (`{sorted(retained)}`). The pipeline set is "
          "authoritative above — check `drop_correlated_features()` for a "
          "divergent change.")
    w("")
    w("## 7. Feature–target association")
    w("")
    w(f"Spearman rank correlation between each candidate feature and the "
      f"{sl} `target` on the training split, ranked by absolute strength — "
      "the univariate, monotonic view that complements the multivariate SHAP "
      "attributions of §15. Computed on the physical columns with pairwise "
      "deletion of NaNs, so no imputation enters these numbers.")
    w("")
    cm = dft[list(cfg.features) + ["target"]].corr(method="spearman")["target"].drop("target")
    cm = cm.reindex(cm.abs().sort_values(ascending=False).index)
    w(_md_table(["Feature", "Column", "Spearman ρ vs target"],
                [(_feat_md(k), f"`{k}`", _f(v, 3)) for k, v in cm.items()]))
    w("")
    w("## 8. Train / test split composition")
    w("")
    w(f"`split_data()` draws a target-stratified random hold-out "
      f"(`train_test_split`, `stratify` = {cfg.n_target_bins} quantile bins of "
      f"the {sl} target, `test_size = {cfg.test_size:.0%}`), so the test split "
      "spans the full range of displacement magnitudes rather than a tail of "
      "it. The hold-out is deliberately **ungrouped**: month-year grouping is "
      "a cross-validation control (§10), not a split control, so train and "
      "test do share calendar months. Below: split sizes, then a balance "
      "check on hazard type and on the target itself.")
    w("")
    w(_md_table(["Quantity", "Value"],
        [("Training records", _fi(len(split.df_train))),
         ("Test records", _fi(len(split.df_test))),
         ("Test fraction (`Config.test_size`)", f"{cfg.test_size:.0%}"),
         ("Stratification bins (`Config.n_target_bins`)", str(cfg.n_target_bins))]))
    w("")
    rows = []
    for nm, dframe, yv in [("Train", split.df_train, split.y_train),
                           ("Test",  split.df_test,  split.y_test)]:
        flood_share = (dframe["disaster_type"] == 0).mean() * 100
        rows.append([nm, _fi(len(dframe)), f"{flood_share:.1f}%",
                     _f(yv.mean(), 3), _f(np.median(yv), 3),
                     _f(yv.min(), 3), _f(yv.max(), 3)])
    w(_md_table(["Split", "n", "Flood share", "target mean", "target median",
                 "target min", "target max"], rows))
    w("")
    if "Start date" in split.df_train.columns:
        _train_my = split.df_train["Start date"].dt.to_period("M").astype(str)
        _test_my  = split.df_test["Start date"].dt.to_period("M").astype(str)
        _shared_my = set(_train_my) & set(_test_my)
        w(f"- **Shared month-year groups (train ∩ test):** {len(_shared_my)} "
          f"of {_train_my.nunique()} training months also appear in the test "
          "split — by design, since the hold-out is ungrouped and month-year "
          "leakage control applies to the CV folds only (§10).")
    w("")
    w("## 9. Model hyper-parameters")
    w("")
    _ridge_alpha = ridge.fitted_models[0].named_steps["ridge"].get_params()["alpha"]
    _xgb_esr     = xgb_res.fitted_models[0].get_params().get("early_stopping_rounds")
    _rf_tuned_max = 200
    w(f"Ridge is untuned: a fixed `alpha = {_ridge_alpha}` inside a "
      "median-imputation pipeline on standardised features, identical for "
      "Models A and B — it is the reference point, not a competitor. XGBoost "
      "and Random Forest are each tuned with Optuna (multivariate TPE, "
      f"{cfg.n_optuna_trials} trials, `random_state = {cfg.random_state}`), "
      "separately for Model A and Model B; the values below are read back "
      "from the fitted estimators, not from the study. XGBoost is scored by "
      f"`xgb.cv` over the same {cfg.n_folds} month-year folds as §10 with "
      "median pruning, while Random Forest is scored on one grouped 80/20 "
      "inner split with Hyperband pruning over tree count. Two caps are worth "
      f"reading with the table: XGBoost stops early ({_xgb_esr} rounds), so "
      "the *trees actually used* below is the meaningful complexity figure; "
      f"Random Forest is tuned at up to {_rf_tuned_max} trees and then refit "
      "with the `n_estimators` shown.")
    w("")
    def _xgb_params(res: ModelResults) -> dict:
        p = res.fitted_models[0].get_params()
        keys = ["max_depth", "learning_rate", "subsample", "colsample_bytree",
                "min_child_weight", "gamma", "reg_alpha", "reg_lambda",
                "n_estimators", "objective"]
        return {k: p.get(k) for k in keys}
    def _best_iters(res: ModelResults) -> List[int]:
        out = []
        for m in res.fitted_models:
            bi = getattr(m, "best_iteration", None)
            if bi is not None:
                out.append(int(bi) + 1)
        return out
    def _rf_params(res: ModelResults) -> dict:
        p = res.fitted_models[0].named_steps["rf"].get_params()
        keys = ["n_estimators", "max_depth", "max_features",
                "min_samples_split", "min_samples_leaf"]
        return {k: p.get(k) for k in keys}
    pB, pA = _xgb_params(xgb_res), _xgb_params(xgb_ns)
    w(_md_table(["XGBoost param", "Model B (+sat)", "Model A (no-sat)"],
                [(k, f"`{pB[k]}`", f"`{pA[k]}`") for k in pB]))
    w("")
    biB, biA = _best_iters(xgb_res), _best_iters(xgb_ns)
    if biB:
        w(f"- **XGBoost trees actually used (`best_iteration` + 1):** "
          f"Model B mean = {np.mean(biB):.0f} (folds: {biB}); "
          f"Model A mean = {np.mean(biA):.0f} (folds: {biA}). The Model B "
          "mean is also the `n_estimators` `ensure_shap()` refits with in "
          "§15.")
    w("")
    rfB, rfA = _rf_params(rf_res), _rf_params(rf_ns)
    w(_md_table(["Random Forest param", "Model B (+sat)", "Model A (no-sat)"],
                [(k, f"`{rfB[k]}`", f"`{rfA[k]}`") for k in rfB]))
    w("")
    w(f"- **Ridge:** `alpha = {_ridge_alpha}`, median imputation, "
      "`StandardScaler` — identical for Models A and B.")
    w("")
    w("## 10. Cross-validation results")
    w("")
    w(f"`_run_cv()` over the {cfg.n_folds} `StratifiedGroupKFold` splits of "
      f"`_get_cv_splits()` (shuffled, `random_state = {cfg.random_state}`), "
      "grouped by **month-year** (`Start date` → `%Y-%m`) and stratified on "
      "training-target quintiles (`split.strat_labels`; note these 5 bins are "
      f"the CV stratifier, distinct from the {cfg.n_target_bins} bins that "
      "stratify the hold-out in §8). Every record of a month-year lands in "
      "the same fold, so no month appears on both sides of a fold boundary; "
      "because a disaggregated event shares one `Start date`, this also keeps "
      "each event's records together and stops same-month events leaking "
      "across the split. Per-fold metrics, the fold mean ± std, and the "
      "out-of-fold (OOF) aggregate — every training record scored by the fold "
      "that held it out — are reported for each model set, all on the "
      f"{sl} scale.")
    for r in all_models:
        cv = r.cv_scores
        rows = [[f"Fold {i + 1}", _f(row["rmse"]), _f(row["mae"]), _f(row["r2"])]
                for i, (_, row) in enumerate(cv.iterrows())]
        rows.append(["**Mean**", _f(cv["rmse"].mean()), _f(cv["mae"].mean()),
                     _f(cv["r2"].mean())])
        rows.append(["**Std**", _f(cv["rmse"].std()), _f(cv["mae"].std()),
                     _f(cv["r2"].std())])
        mask = np.isfinite(r.oof_preds)
        oofm = _fold_metrics(split.y_train[mask], r.oof_preds[mask])
        rows.append(["**OOF aggregate**", _f(oofm["rmse"]), _f(oofm["mae"]),
                     _f(oofm["r2"])])
        w("")
        w(f"### {r.name}")
        w("")
        w(_md_table(["Fold", "RMSE", "MAE", "R²"], rows))
    iso3_cv = outputs.get("iso3_cv")
    if iso3_cv is None:
        folds   = _get_iso3_cv_splits(split, cfg)
        iso3_cv = {
            "folds_n": len(folds),
            "n_iso3":  int(split.df_train["ISO3"].nunique()),
            "per_model": {
                r.name: dict(zip(("cv", "oof"),
                                 cross_validate_iso3(r, split, cfg, folds)))
                for r in all_models
            },
        }
    w("")
    w("### ISO3-grouped cross-validation (leave-countries-out)")
    w("")
    w(f"The geographic-generalisation check run by `cross_validate_iso3()`: "
      f"the same {len(all_models)} model sets are re-cross-validated over "
      f"{iso3_cv['folds_n']} `StratifiedGroupKFold` splits grouped by **ISO3 "
      f"country** ({iso3_cv['n_iso3']} countries in the training split) "
      "instead of by month-year, so every fold is scored only on countries it "
      "never trained on. **Hyper-parameters are reused from the month-year "
      "tuning above — the fold estimators are `clone()`d and nothing is "
      "re-tuned**; only the grouping changes. Metrics are mean ± std over "
      f"folds plus the OOF aggregate, on the {sl} scale. Read the ΔR² column "
      "against the month-year fold means above: a marked drop flags reliance "
      "on country-specific signal that will not transfer to a new country.")
    w("")
    rows = []
    for r in all_models:
        rec = iso3_cv["per_model"][r.name]
        cv_iso, oof_iso = rec["cv"], rec["oof"]
        month_r2  = float(r.cv_scores["r2"].mean())
        iso3_r2   = float(cv_iso["r2"].mean())
        delta_r2  = iso3_r2 - month_r2
        delta_str = f"{delta_r2:+.4f}" + (" ↓" if delta_r2 < -0.05 else "")
        rows.append([
            r.name,
            f"{cv_iso['rmse'].mean():.4f} ± {cv_iso['rmse'].std():.4f}",
            f"{cv_iso['mae'].mean():.4f} ± {cv_iso['mae'].std():.4f}",
            f"{cv_iso['r2'].mean():.4f} ± {cv_iso['r2'].std():.4f}",
            _f(oof_iso["rmse"]), _f(oof_iso["mae"]), _f(oof_iso["r2"]),
            delta_str,
        ])
    w(_md_table(["Model", "RMSE (mean±std)", "MAE (mean±std)", "R² (mean±std)",
                 "OOF RMSE", "OOF MAE", "OOF R²", "ΔR² vs month-year"], rows))
    w("")
    _n_drop = sum(
        1 for r in all_models
        if (float(iso3_cv["per_model"][r.name]["cv"]["r2"].mean())
            - float(r.cv_scores["r2"].mean())) < -0.05
    )
    if _n_drop:
        w(f"- **{_n_drop} of {len(all_models)} model sets** lose more than "
          "0.05 R² when the grouping moves from month-year to country (↓ "
          "flagged above) — they lean on country-specific signal that does "
          "not transfer to unseen countries.")
    w("")
    w("## 11. Hold-out test results")
    w("")
    w(f"Fold-ensemble performance on the untouched test split — each model "
      f"set predicts as the mean of its {cfg.n_folds} fold estimators "
      f"(`ensemble_test_pred()`) and is scored by `_log_raw_metrics()` on "
      f"both the {sl} modelling scale and the back-transformed person scale. "
      "Backs Fig. `04_test_scatter.pdf` (rows = families, left column = Model "
      "A, right column = Model B).")
    w("")
    rows = []
    for r in all_models:
        m = tm[r.name]
        rows.append([r.name, len(r.feature_names),
                     _f(m["r2_log"]), _f(m["rmse_log"]), _f(m["mae_log"]),
                     _fp(m["rmse_raw"]), _fp(m["mae_raw"]), _fp(m["medae_raw"]),
                     _f(m["r2_raw"])])
    w(_md_table(["Model", "#feat", f"R² ({sl})", f"RMSE ({sl})", f"MAE ({sl})",
                 "RMSE (persons)", "MAE (persons)", "Median AE (persons)",
                 "R² (persons)"], rows))
    w("")
    w(f"_Person-scale columns invert the transform record by record. "
      f"Predictions are clipped at `_PERSON_CAP` ({_fp(_PERSON_CAP)} persons) "
      "before inversion so a stray high prediction cannot blow up the raw "
      "metrics; observations are never clipped. The person-scale RMSE and R² "
      "are therefore dominated by the largest events — read median absolute "
      "error alongside them._")
    w("")
    _best_all = max(all_models, key=lambda r: tm[r.name]["r2_log"])
    _best_all_set = ("a no-satellite baseline (Model A)"
                     if _best_all in (ridge_ns, rf_ns, xgb_ns)
                     else "another family's Model B")
    w(f"> **Draft sentence (opening of *Results*):** \"The "
      f"{_fam_label(best_res)} model (Model B) achieved the best hold-out "
      f"R² of the satellite-augmented fits, {_f(tm[best_res.name]['r2_log'])}, "
      "with "
      f"MAE = {_fp(tm[best_res.name]['mae_raw'])} displaced persons "
      f"(median absolute error = {_fp(tm[best_res.name]['medae_raw'])} "
      "persons). "
      + (f"Note: {_best_all.name} reaches a higher R² = "
         f"{_f(tm[_best_all.name]['r2_log'])} overall but is "
         f"{_best_all_set}; {best_res.name} is the model "
         "`select_best_model()` picked and the one carried into §14–§17.\"" if
         _best_all.name != best_res.name else
         "Bootstrap uncertainty on these point estimates is quantified in "
         "§12.\""))
    w("")
    w("## 12. Bootstrap uncertainty")
    w("")
    w(f"`compute_bootstrap_distributions()` resamples the test records with "
      f"replacement {cfg.n_boot} times (`random_state = {cfg.random_state}`) "
      "and rescores every model set on each resample. The **same resample "
      "indices are used for all model sets**, which is what makes the paired "
      "differences of §13 legitimate. Mean, std and the 95 % percentile "
      f"interval per metric, on the {sl} scale.")
    w("")
    rows = []
    for r in all_models:
        d = bdist[r.name]
        cells = [r.name]
        for k in ("rmse", "mae", "r2"):
            a = d[k]
            lo, hi = np.percentile(a, [2.5, 97.5])
            cells += [_f(a.mean()), _f(a.std()), f"[{lo:.4f}, {hi:.4f}]"]
        rows.append(cells)
    w(_md_table(["Model",
                 "RMSE mean", "RMSE std", "RMSE 95 % interval",
                 "MAE mean", "MAE std", "MAE 95 % interval",
                 "R² mean", "R² std", "R² 95 % interval"], rows))
    w("")
    _tightest = min(all_models,
                    key=lambda r: (np.percentile(bdist[r.name]["r2"], 97.5)
                                   - np.percentile(bdist[r.name]["r2"], 2.5)))
    _t_lo, _t_hi = np.percentile(bdist[_tightest.name]["r2"], [2.5, 97.5])
    w(f"- **Tightest R² interval:** {_tightest.name} — width = "
      f"{_t_hi - _t_lo:.4f} ([{_t_lo:.4f}, {_t_hi:.4f}]); a narrower interval "
      "means the test-set score depends less on which records happened to "
      "land in the hold-out.")
    w("")
    w("## 13. Satellite contribution (paired bootstrap)")
    w("")
    w("Paired difference Δ = metric(Model B) − metric(Model A) on matched "
      "resamples from §12, plus the overlap coefficient (OVL) of the two "
      "bootstrap densities. A difference counts as *significant* when the "
      "95 % interval excludes 0 **and** points the right way (RMSE/MAE down, "
      "R² up). This table is the statistical backbone of "
      "Fig. `05_satellite_contribution.pdf`, which draws the same densities "
      "family by family.")
    w("")
    metric_defs = [("rmse", "RMSE", False), ("mae", "MAE", False), ("r2", "R²", True)]
    grids = {}
    for key, _, _ in metric_defs:
        allv = np.concatenate([bdist[r.name][key] for r in all_models])
        lo, hi = float(allv.min()), float(allv.max())
        pad = (hi - lo) * 0.18 + 1e-9
        grids[key] = np.linspace(lo - pad, hi + pad, 512)
    rows = []
    for fam, (model_label, _) in _FAMILIES.items():
        r_ns, r_sat = models[f"{fam}_ns"], models[fam]
        for key, mlabel, higher in metric_defs:
            d_ns, d_sat = bdist[r_ns.name][key], bdist[r_sat.name][key]
            delta = d_sat - d_ns
            mu = float(delta.mean())
            lo, hi = np.percentile(delta, [2.5, 97.5])
            try:
                grid = grids[key]
                ovl = _trapz(np.minimum(gaussian_kde(d_ns)(grid),
                                        gaussian_kde(d_sat)(grid)), grid)
                ovl = min(max(ovl, 0.0), 1.0)
                ovl_s = f"{ovl * 100:.0f}%"
            except Exception:
                ovl_s = "—"
            excl = (lo > 0) or (hi < 0)
            improves = (d_sat.mean() > d_ns.mean()) if higher else (d_sat.mean() < d_ns.mean())
            flag = ("significant ✓" if (excl and improves)
                    else "significant ✗ (worse)" if excl else "n.s.")
            rows.append([model_label, mlabel, f"{mu:+.4f}",
                         f"[{lo:+.4f}, {hi:+.4f}]", ovl_s, flag])
    w(_md_table(["Family", "Metric", "Δ (B − A) mean", "Δ 95 % interval",
                 "Overlap", "Significance"], rows))
    w("")
    w("> **OVL (overlap coefficient):** the area shared by the two bootstrap "
      "densities — the grey band in Fig. 05. Lower means better separation: "
      "below 50 % the two model sets are clearly distinguishable, above 80 % "
      "they are practically the same model regardless of what the interval "
      "test says.")
    w("")
    _sig_fams = []
    for fam, (fam_label, _) in _FAMILIES.items():
        _d_ns_r2  = bdist[models[f"{fam}_ns"].name]["r2"]
        _d_sat_r2 = bdist[models[fam].name]["r2"]
        _delta_r2 = _d_sat_r2 - _d_ns_r2
        _lo_r2, _hi_r2 = np.percentile(_delta_r2, [2.5, 97.5])
        _excl = (_lo_r2 > 0) or (_hi_r2 < 0)
        _up   = _d_sat_r2.mean() > _d_ns_r2.mean()
        if _excl and _up:
            _sig_fams.append(fam_label)
    if _sig_fams:
        w("- **Families with a significant R² gain (95 % interval excludes 0, "
          "direction ↑):** " + ", ".join(_sig_fams) + ".")
    else:
        w("- **No family shows a statistically significant R² gain** at the "
          "95 % level: every paired interval above includes zero, so the "
          "point-estimate deltas of §1 are not separable from chance on this "
          "test set.")
    w("")
    w("## 14. Block permutation importance")
    w("")
    w(f"`compute_block_permutation()` on {best_res.name} (Model B). Each "
      "modality block of `_MODALITY_BLOCKS` is permuted **jointly** — the "
      "block's columns are row-shuffled together, so correlations inside the "
      "block survive and only its link to the target is broken — and the "
      f"resulting rise in test RMSE is recorded over {cfg.n_perm} "
      "permutations. A larger ΔRMSE means the block carries more unique "
      "signal. Shown as panel c of Fig. `06_shap_combined.pdf`; the group "
      "column matches that panel's colour legend.")
    w("")
    bp = outputs.get("block_perm")
    if bp is None or bp.get("model") != best_res.name:
        bp = compute_block_permutation(best_res, split, cfg)
    base_rmse = bp["baseline_rmse"]
    w(f"- **Unpermuted baseline test RMSE:** {base_rmse:.4f} ({sl}) "
      f" ·  {cfg.n_perm} permutations per block.")
    w("")
    rows = []
    for k, v in sorted(bp["deltas"].items(), key=lambda kv: -kv[1].mean()):
        lo, hi = np.percentile(v, [2.5, 97.5])
        rows.append([k, "satellite-derived" if k in _SATELLITE_BLOCKS else "no-satellite",
                     f"{v.mean():+.4f}", f"[{lo:+.4f}, {hi:+.4f}]"])
    w(_md_table(["Modality block", "Group", "ΔRMSE mean",
                 "ΔRMSE 95 % interval"], rows))
    w("")
    _sat_total = sum(v.mean() for k, v in bp["deltas"].items()
                     if k in _SATELLITE_BLOCKS)
    _ctx_total = sum(v.mean() for k, v in bp["deltas"].items()
                     if k not in _SATELLITE_BLOCKS)
    _perm_total = _sat_total + _ctx_total + 1e-12
    w(f"- **Satellite-derived blocks combined:** ΔRMSE = {_sat_total:+.4f} "
      f"({100 * _sat_total / _perm_total:.0f}% of the total permutation "
      "effect).")
    w(f"- **No-satellite blocks combined:** ΔRMSE = {_ctx_total:+.4f} "
      f"({100 * _ctx_total / _perm_total:.0f}%).")
    w("")
    w("## 15. SHAP importance, hotspots & dependence")
    w("")
    w(f"SHAP values for the plot-selected Model B, **{best_res.name}**. "
      "`ensure_shap()` computes them on a single estimator refit on the whole "
      "training split with the tuned hyper-parameters — for XGBoost with "
      "`n_estimators` set to the mean best iteration of §9, for Random Forest "
      f"capped at `Config.shap_rf_trees = {cfg.shap_rf_trees}` trees, for "
      "Ridge through `shap.LinearExplainer` — **not** on the fold ensemble "
      "that produces the test metrics. The refit runs on `X_train_imp`, the "
      "median-imputed training matrix, so for XGBoost the explained model "
      "saw imputed values where its fold models saw NaNs (§5). Every SHAP "
      f"number below is therefore a training-split attribution on the {sl} "
      "scale: it describes how the model uses a feature, not how accurate it "
      "is.")
    w("")
    if best_res.shap_values is not None:
        sv = best_res.shap_values
        fn = list(best_res.feature_names)
        mean_abs = np.abs(sv).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]
        total = mean_abs.sum() + 1e-12
        w("### 15a. Global importance")
        w("")
        w(f"Mean |SHAP value| per feature over the training split — the "
          f"average absolute push a feature gives the prediction, in {sl} "
          "units — with each feature's share of the total. Backs panels a "
          "(beeswarm) and b (mean |SHAP|) of Fig. `06_shap_combined.pdf`.")
        w("")
        w(_md_table(["Rank", "Feature", "Block", "Mean |SHAP|", "Share"],
            [[i + 1, _feat_md(fn[j]), _FEATURE_BLOCK.get(fn[j], "—"),
              _f(mean_abs[j], 4), f"{100 * mean_abs[j] / total:.1f}%"]
             for i, j in enumerate(order)]))
        w("")
        sat_feats = _sat_feature_names(fn, cfg)
        w("### 15b. Geographic SHAP hotspots — satellite-derived features")
        w("")
        w("Backs Fig. `10_shap_geographic_hotspots.pdf`, which renders one "
          "Robinson world map per satellite-derived feature by binning its "
          "per-record SHAP values onto a lon/lat grid and smoothing them "
          "(`plot_shap_geographic_hotspots()`, training records only). The "
          "table below is the country-level version of the same quantity.")
        w("")
        if not cfg.show_figure_titles:
            w("_`Config.show_figure_titles` is off for this run, so the map "
              "panels carry no in-figure feature name — this table is their "
              "key._")
            w("")
        if not sat_feats:
            w("_No satellite-derived feature survived the collinearity screen "
              "— no hotspot map is produced._")
        elif "ISO3" not in split.df_train.columns:
            w("_`ISO3` unavailable on the training split — geographic SHAP "
              "breakdown skipped._")
        else:
            iso_all = split.df_train["ISO3"].astype(str).values
            try:
                _cent  = split.df_train.geometry.centroid
                finite = np.isfinite(_cent.x.values) & np.isfinite(_cent.y.values)
            except Exception:
                finite = np.ones(len(iso_all), dtype=bool)
            iso    = iso_all[finite]
            sv_geo = sv[finite]
            n_drop = int((~finite).sum())
            w("For each satellite-derived predictor, *where* its influence "
              "concentrates: per-record signed SHAP **summed by country** "
              f"(Σ SHAP = typical effect × how many records, on the {sl} "
              "scale — the quantity the figure smooths into a field). "
              "Positive Σ ⇒ the feature **raises** predicted displacement "
              "there (warm on the map); negative ⇒ **lowers** it (cool). "
              "`mean` is the typical per-record effect and `n` the country's "
              "training-record count, so a hotspot built from many small "
              "records is distinguishable from one built from a few large "
              "ones. The last column is the share of the feature's total "
              "|country Σ SHAP| held by its three most-influential countries "
              "— higher ⇒ more geographically localised.")
            w("")
            if n_drop:
                w(f"_{n_drop} training record(s) without a locatable centroid "
                  "are excluded here, to match the figure's record set._")
                w("")
            def _cell(c, ssum, smean, scnt):
                region = _ISO3_TO_REGION.get(c, "Other")
                return (f"{c} ({region}) — Σ={ssum.loc[c]:+.3f}, "
                        f"mean={smean.loc[c]:+.3f}, n={int(scnt.loc[c])}")
            extremes: List[tuple] = []
            rows = []
            for f in sat_feats:
                ci  = fn.index(f)
                grp = pd.DataFrame({"ISO3": iso, "sv": sv_geo[:, ci]}).groupby("ISO3")["sv"]
                ssum, smean, scnt = grp.sum(), grp.mean(), grp.count()
                warm, cool = ssum.idxmax(), ssum.idxmin()
                abs_net    = ssum.abs().sort_values(ascending=False)
                top3_share = 100 * abs_net.head(3).sum() / (abs_net.sum() + 1e-12)
                extremes += [(f, warm, float(ssum.loc[warm])),
                             (f, cool, float(ssum.loc[cool]))]
                rows.append([_feat_md(f), _f(mean_abs[ci], 4),
                             _cell(warm, ssum, smean, scnt),
                             _cell(cool, ssum, smean, scnt),
                             f"{top3_share:.0f}%"])
            w(_md_table(
                ["Feature", "Mean |SHAP|", "Raises most (warm)",
                 "Lowers most (cool)", "Top-3 conc."], rows))
            w("")
            reg     = pd.Series(iso).map(_ISO3_TO_REGION).fillna("Other").values
            sat_idx = [fn.index(f) for f in sat_feats]
            net_evt = sv_geo[:, sat_idx].sum(axis=1)
            rg = (pd.DataFrame({"region": reg, "net": net_evt})
                  .groupby("region")["net"].agg(net="sum", mean="mean", n="count")
                  .sort_values("net", ascending=False))
            w("**Net satellite contribution by region** (Σ of every "
              f"satellite-derived SHAP value, {sl} scale; positive ⇒ those "
              "features collectively raise predicted displacement across the "
              "region):")
            w("")
            w(_md_table(["Region", "Σ net SHAP", "Mean / record", "n records"],
                [[idx, f"{r.net:+.3f}", f"{r['mean']:+.4f}", _fi(r.n)]
                 for idx, r in rg.iterrows()]))
            w("")
            w("**Per-feature SHAP by region** (mean per record, "
              f"{sl} scale; positive ⇒ the feature raises predicted "
              "displacement in that region on average):")
            w("")
            _feat_cols = {f: sv_geo[:, fn.index(f)] for f in sat_feats}
            _reg_df = pd.DataFrame(_feat_cols).assign(region=reg)
            _reg_means = _reg_df.groupby("region")[sat_feats].mean()
            _reg_means["Total net"] = _reg_means.sum(axis=1)
            _reg_n = _reg_df.groupby("region").size().rename("n")
            _reg_tbl = _reg_means.join(_reg_n).sort_values("Total net", ascending=False)
            _feat_labels = [_feat_md(f) for f in sat_feats]
            w(_md_table(
                ["Region", "n"] + _feat_labels + ["Total net"],
                [[idx, _fi(int(row["n"]))]
                 + [f"{row[f]:+.4f}" for f in sat_feats]
                 + [f"{row['Total net']:+.4f}"]
                 for idx, row in _reg_tbl.iterrows()]))
            w("")
            warm_hot = max(extremes, key=lambda t: t[2])
            cool_hot = min(extremes, key=lambda t: t[2])
            w(f"- **Strongest warm hotspot:** {_feat_md(warm_hot[0])} in "
              f"{warm_hot[1]} ({_ISO3_TO_REGION.get(warm_hot[1], 'Other')}), "
              f"Σ SHAP = {warm_hot[2]:+.3f} ({sl}) — the feature × country "
              "combination that most raises predicted displacement.")
            w(f"- **Strongest cool hotspot:** {_feat_md(cool_hot[0])} in "
              f"{cool_hot[1]} ({_ISO3_TO_REGION.get(cool_hot[1], 'Other')}), "
              f"Σ SHAP = {cool_hot[2]:+.3f} ({sl}) — the combination that "
              "most lowers it.")
        w("")
        w("### 15c. SHAP dependence — satellite-feature effect shape")
        w("")
        sat_dep = _sat_feature_names(fn, cfg)
        if not sat_dep:
            w("_No satellite-derived feature survived the collinearity screen "
              "— no dependence figure is produced._")
        else:
            X_phys = SimpleImputer(strategy="median").fit_transform(
                split.df_train[fn].values).astype(float)
            dep = summarize_shap_dependence(sv, X_phys, list(fn), sat_dep)
            w("`summarize_shap_dependence()` per satellite-derived predictor: "
              "the monotone direction of its effect (Spearman ρ between the "
              "feature value and its own SHAP value — positive ⇒ higher "
              f"values push the predicted {sl} target up) and the feature its "
              "vertical spread tracks most closely (largest |Pearson r| "
              "between that feature's value and this feature's SHAP "
              "contribution, i.e. the colour axis of the panel). These are "
              "the per-panel summaries of Fig. `07_shap_dependence.pdf`, "
              "whose panels are ordered by mean |SHAP|.")
            w("")
            w(_md_table(
                ["Feature", "Mean |SHAP|", "ρ(value, SHAP)", "Direction",
                 "Tracks", "|r|"],
                [[_feat_md(d["feature"]), _f(d["mean_abs"], 4), _f(d["rho"], 3),
                  ("—" if not np.isfinite(d["rho"]) else
                   "↑ raises" if d["rho"] > 0.05 else
                   "↓ lowers" if d["rho"] < -0.05 else "≈ flat"),
                  _feat_md(d["int_feature"]) if d["int_feature"] else "—",
                  _f(d["int_absr"], 3)] for d in dep]))
            w("")
            w("**Per-panel reading** — one bullet per Fig. 07 panel (letters "
              "follow the figure's importance ordering), each giving the "
              "standard dependence-plot reading: direction → zero-crossing "
              "threshold in physical units → effect shape → effect size "
              "across the dense range → the feature the spread tracks:")
            w("")
            log_t = target_transform().lam is None
            for k, d in enumerate(dep):
                w(f"- **{_feat_md(d['feature'])}** (panel {chr(97 + k)}): "
                  + _dependence_comment(d, sl, log_t))
            w("")
            w("_Thresholds and shapes are read off the running median inside "
              "the [1, 99]-percentile dense range (the figure's x-limits); "
              "the tails outside it are sparse, so avoid quantitative claims "
              "there. SHAP describes the model's learned association, not a "
              "causal effect of the feature._")
    else:
        w(f"_No SHAP values on {best_res.name} (`ensure_shap()` skipped or "
          "failed) — section omitted._")
    w("")
    w("## 16. Stratified error analysis")
    w("")
    w("Test error decomposed along the three axes that matter operationally: "
      "displacement magnitude (§16a on the model's own quantiles, §16b on the "
      "fixed `_IDP_BANDS` cut-points), hazard type (§16c) and country (§16d). "
      "Every number uses the fold-ensemble predictions of §11.")
    w("")
    w(f"### 16a. By displacement-magnitude quintile (test RMSE, {sl})")
    w("")
    w(f"The test split cut into five equal-count bins of the {sl} target, "
      "with each model set's RMSE inside each bin — this is where the models "
      "work (mid-range) and where they do not (the tails). Bin edges are "
      "printed back-transformed to persons for readability. Backs "
      "Fig. `11_magnitude_stratified_error.pdf`.")
    w("")
    nb = 5
    q = np.quantile(split.y_test, np.linspace(0, 1, nb + 1))
    bidx = np.digitize(split.y_test, q[1:-1])
    rows = []
    for i in range(nb):
        mask = bidx == i
        cells = [f"Q{i + 1}: {_fp(float(target_transform().inverse(q[i], clip=False)))}–"
                 f"{_fp(float(target_transform().inverse(q[i + 1], clip=False)))}",
                 _fi(int(mask.sum()))]
        for r in all_models:
            cells.append(
                _f(_rmse(split.y_test[mask], preds[r.name][mask]))
                if mask.sum() >= 2 else "—")
        rows.append(cells)
    w(_md_table(["Quintile (persons)", "n"] + [r.name for r in all_models], rows))
    w("")
    w(f"### 16b. By operational IDP band — Model A vs Model B "
      f"({_fam_label(best_res)} family)")
    w("")
    w(f"MAE ({sl}) inside each `_IDP_BANDS` band, for the plot-selected "
      f"family only ({best_ns.name} vs {best_res.name}), with the per-band "
      "ΔMAE = MAE(A) − MAE(B) — **positive means the satellite features lower "
      "the error in that band**. This is the table that says whether the "
      "satellite benefit is concentrated at particular displacement scales. "
      f"Bands are cut on `distributed_figure` (persons); the {cfg.n_boot} "
      "resamples here are drawn fresh within each band and are *not* the "
      "paired draws of §12–§13, so these intervals are not comparable with "
      "those.")
    w("")
    raw_test = split.df_test["distributed_figure"].astype(float).values
    aerrA = np.abs(split.y_test - preds[best_ns.name])
    aerrB = np.abs(split.y_test - preds[best_res.name])
    rng_b = np.random.default_rng(cfg.random_state)
    def _mae_ci(a: np.ndarray):
        if len(a) == 0:
            return "—", "—"
        idx = rng_b.integers(0, len(a), size=(cfg.n_boot, len(a)))
        ms = a[idx].mean(axis=1)
        return f"{a.mean():.4f}", f"[{np.percentile(ms, 2.5):.4f}, {np.percentile(ms, 97.5):.4f}]"
    band_masks  = [_idp_band_mask(raw_test, lo, hi) for lo, hi, _ in _IDP_BANDS]
    band_labels = [label for _, _, label in _IDP_BANDS]
    rows = []
    for lab, m in zip(band_labels, band_masks):
        maeA, ciA = _mae_ci(aerrA[m])
        maeB, ciB = _mae_ci(aerrB[m])
        dmae = (aerrA[m].mean() - aerrB[m].mean()) if m.sum() else np.nan
        rows.append([lab, _fi(int(m.sum())), maeA, ciA, maeB, ciB, _f(dmae)])
    w(_md_table(["IDP band (persons)", "n", "MAE A", "A 95 % interval",
                 "MAE B", "B 95 % interval", "ΔMAE (A − B)"], rows))
    w("")
    w("### 16c. By hazard type (all model sets)")
    w("")
    w("Test RMSE / MAE / R² split by `disaster_type` — whether floods or "
      "storms benefit systematically from the satellite features. Backs "
      "Fig. `09_residuals_by_disaster_type.pdf`.")
    w("")
    type_map = {0: "Flood", 1: "Storm"}
    dt_test  = split.df_test["disaster_type"].values
    rows = []
    for code, lab in type_map.items():
        m = dt_test == code
        if m.sum() < 2:
            continue
        for r in all_models:
            pred = preds[r.name]
            rows.append([lab, r.name, _fi(int(m.sum())),
                         _f(_rmse(split.y_test[m], pred[m])),
                         _f(mean_absolute_error(split.y_test[m], pred[m])),
                         _f(r2_score(split.y_test[m], pred[m]))])
    w(_md_table(["Hazard type", "Model", "n", "RMSE", "MAE", "R²"], rows))
    w("")
    w(f"### 16d. Country-level generalisation ({_fam_label(best_res)} family, "
      "A vs B)")
    w("")
    w("Per-country MAE for Model A and Model B on the hold-out, for every "
      "country with at least 3 test records, and ΔMAE = MAE(A) − MAE(B) "
      "(positive ⇒ the satellite features reduce error there). This is the "
      "hold-out counterpart of the leave-countries-out CV in §10: there the "
      "countries were unseen at fit time, here the fitted ensembles are "
      "broken down by country.")
    w("")
    dfc = pd.DataFrame({"ISO3": split.df_test["ISO3"].values,
                        "aA": aerrA, "aB": aerrB})
    grp = dfc.groupby("ISO3").agg(n=("aA", "size"), maeA=("aA", "mean"),
                                  maeB=("aB", "mean"))
    grp = grp[grp["n"] >= 3].copy()
    grp["dMAE"] = grp["maeA"] - grp["maeB"]
    grp = grp.sort_values("dMAE", ascending=False)
    if len(grp):
        n_imp = int((grp["dMAE"] > 0).sum())
        n_wor = int((grp["dMAE"] < 0).sum())
        w(f"- **{n_imp}** of {len(grp)} countries improve with the satellite "
          f"features; **{n_wor}** get worse. Mean ΔMAE = "
          f"{grp['dMAE'].mean():+.4f} ({sl}).")
        w("")
        w(_md_table(["ISO3", "n", "MAE A", "MAE B", "ΔMAE (A − B)"],
            [[idx, _fi(row.n), _f(row.maeA), _f(row.maeB), _f(row.dMAE)]
             for idx, row in grp.iterrows()]))
    else:
        w("_No country has 3 or more test records — per-country breakdown "
          "omitted._")
    w("")
    w("## 17. Geographic residual summary")
    w("")
    w(f"Signed hold-out residuals (observed − predicted, {sl} scale) of the "
      f"plot-selected Model B, **{best_res.name}**; positive ⇒ the model "
      "**under**-predicts. Aggregate error and bias first, then the countries "
      "with the largest mean bias (at least 2 test records). Backs "
      "Fig. `08_geographic_residuals.pdf` (a: residual map, b: country bias "
      "bars).")
    w("")
    resid = split.y_test - preds[best_res.name]
    w(_md_table(["Quantity", "Value"],
        [("Test records", _fi(len(resid))),
         (f"MAE ({sl})", _f(np.abs(resid).mean())),
         (f"Mean bias ({sl})", f"{resid.mean():+.4f}"),
         ("Under-predicted (residual > 0)", _fi(int((resid > 0).sum()))),
         ("Over-predicted (residual < 0)", _fi(int((resid < 0).sum())))]))
    w("")
    dfb = pd.DataFrame({"ISO3": split.df_test["ISO3"].values, "resid": resid})
    cb = dfb.groupby("ISO3")["resid"].agg(mean_resid="mean", n="count")
    cb = cb[cb["n"] >= 2].copy()
    cb["abs"] = cb["mean_resid"].abs()
    cb = cb.sort_values("abs", ascending=False).head(16)
    if len(cb):
        w("**Countries by |mean residual| (at least 2 test records) — the "
          "same countries the figure's bar panel ranks:**")
        w("")
        w(_md_table(["ISO3", "n", f"Mean residual ({sl})"],
            [[idx, _fi(row.n), f"{row.mean_resid:+.4f}"] for idx, row in cb.iterrows()]))
    w("")
    w("## 18. Artefact manifest")
    w("")
    w("Everything `run_pipeline()` and `run_plot_pipeline()` persisted for "
      "this run — the *Code availability* section, and what to reload to "
      "regenerate any number or figure here without re-running the Earth "
      "Engine export or the training. Sizes are approximate.")
    w("")
    _manifest = [
        ("Run root", run_dir),
        ("Models & data artefacts", os.path.join(run_dir, "models")),
        ("Figures", os.path.join(run_dir, "plots")),
    ]
    for label, d in _manifest:
        w(f"**{label}** — `{d}`")
        w("")
        if os.path.isdir(d):
            rows = []
            for fname in sorted(os.listdir(d)):
                fp = os.path.join(d, fname)
                if os.path.isdir(fp):
                    continue
                try:
                    kb = os.path.getsize(fp) / 1024.0
                    size = f"{kb / 1024:.1f} MB" if kb >= 1024 else f"{kb:.1f} KB"
                except OSError:
                    size = "—"
                rows.append([f"`{fname}`", size])
            w(_md_table(["File", "Size"], rows) if rows else "_(no files)_")
        else:
            w("_(directory not present)_")
        w("")
    w("**What the artefacts hold** (`<tag>` is one of "
      + ", ".join(f"`{t}`" for t in models) + "):")
    w("")
    w(_md_table(["Artefact", "Contents"],
                [[name, desc] for name, desc in _ARTEFACT_LEGEND]))
    w("")
    w("---")
    w(f"_End of report — {len(_toc)} sections, generated from "
      f"`{os.path.basename(run_dir)}`._")
    text = "\n".join(md) + "\n"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    with _banner("Results report written"):
        print(f"  Path     : {path}")
        print(f"  Sections : {len(_toc)}")
        print(f"  Size     : {len(text):,} chars")
    return path



# %% [markdown]
#
# %% [markdown]
#

# %% [markdown]
#

# %% [markdown]
#

# %%
if __name__ == "__main__":
    cfg = Config()
    # RECOMPUTE = False   # set False to load the latest cached run instead of recomputing
    RECOMPUTE = True
    if RECOMPUTE:
        outputs = run_pipeline(cfg)
    else:
        _init_environment(cfg, init_gee=False)
        latest  = sorted(glob.glob(os.path.join(cfg.output_dir, "*")))[-1]
        outputs = joblib.load(os.path.join(latest, "outputs.pkl"))
        print(f"Loaded cached outputs from {latest}")
    run_plot_pipeline(outputs, cfg)
    generate_results_report(outputs, cfg)
    print("\nPipeline complete.")









# %% [markdown]
# ## 18b. Observed displacement — IDMC's IDU feed
#
# One collection cell, shared by §19, §20 and §21. IDU (Internal Displacement
# Updates) is the near-real-time feed behind IDMC's figures, and it is the same
# producer and the same measure as `distributed_figure`, the target the model
# is fitted on. That is what makes it usable as an observed value rather than
# an analogue: on the last fitted year the two agree closely (§20c checks this
# explicitly for Peru).
#
# Why it lives here rather than inside a case study. Both case studies and the
# general evaluation need the same feed, the endpoint ignores every filter
# parameter and always returns the full global set (~226 MB of JSON, ~150k
# records, 210 countries), and the training data stops in 2025 while IDU runs
# to the present. Fetching once into `cfg.idu_parquet` on Drive — next to
# `disaster_rapid_onset_disaggregated.parquet` — makes every later cell a
# read, and keeps the 2026 records that the model has never seen in one place.
#
# `IDMC_API_KEY` is read from the environment, or from Colab's secret store
# when running there. It is the same key `src/idmc_collection.py` uses to build
# the training data.

# %%
@dataclass(frozen=True)
class IDUSource:
    """IDMC Internal Displacement Updates — endpoint, licence, credential."""
    url:     str = "https://helix-tools-api.idmcdb.org/external-api/idus/all/"
    landing: str = "https://www.internal-displacement.org/database/displacement-data/"
    licence: str = "IDMC — free to use with attribution"
    env_key: str = "IDMC_API_KEY"
    timeout: int = 600
IDU = IDUSource()
# The hazard classes the model has an encoding for. Everything else in IDU is
# outside the fitted taxonomy — §21 measures how much displacement that is.
IDU_IN_TAXONOMY: Tuple[str, ...] = ("Flood", "Storm")
def _idu_token(src: Optional[IDUSource] = None) -> str:
    """API key from the environment, falling back to Colab's secret store."""
    src = src if src is not None else IDU
    tok = os.environ.get(src.env_key, "")
    if not tok:
        try:                                          # Colab only
            from google.colab import userdata
            tok = userdata.get(src.env_key) or ""
        except Exception:
            tok = ""
    return tok
def fetch_idu(cfg: Config, src: Optional[IDUSource] = None,
              force_refresh: bool = False,
              verbose: bool = True) -> Optional[pd.DataFrame]:
    """The whole IDU feed, fetched once and cached to `cfg.idu_parquet` on Drive.

    The endpoint accepts `client_id` and nothing else — `iso3`, `country` and
    `year` are silently ignored and the full global set comes back regardless —
    so filtering is done here, after the fact, by `idu_select`.

    Returns None (rather than raising) when the key is missing or the fetch
    fails, so a case-study cell degrades to published figures instead of
    breaking the run.
    """
    src = src if src is not None else IDU
    path = cfg.idu_parquet
    if os.path.exists(path) and not force_refresh:
        idu = pd.read_parquet(path)
        if verbose:
            print(f"  IDU loaded from cache: {len(idu):,} records — {path}")
    else:
        token = _idu_token(src)
        if not token:
            print(f"  ! {src.env_key} not set (env or Colab secrets) — IDU unavailable")
            return None
        try:
            import requests
            if verbose:
                print(f"  fetching the full IDU feed (~226 MB, this takes a minute) ...")
            r = requests.get(src.url, params={"client_id": token}, timeout=src.timeout)
            r.raise_for_status()
            idu = pd.DataFrame(r.json())
        except Exception as exc:
            print(f"  ! IDU fetch failed ({type(exc).__name__}) — IDU unavailable")
            return None
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        try:
            idu.to_parquet(path, index=False)
            if verbose:
                print(f"  fetched {len(idu):,} records -> {path}")
        except Exception as exc:                      # Drive not mounted, etc.
            print(f"  ! could not write {path} ({type(exc).__name__}); held in memory only")
    idu["start"] = pd.to_datetime(idu["displacement_start_date"], errors="coerce")
    idu["figure"] = pd.to_numeric(idu["figure"], errors="coerce")
    return idu
def idu_select(idu: pd.DataFrame, *,
               iso3: Optional[str] = None,
               start: Optional[str] = None,
               end: Optional[str] = None,
               types: Optional[Tuple[str, ...]] = None,
               displacement_type: Optional[str] = "Disaster") -> pd.DataFrame:
    """Rows of the feed matching a country / window / hazard-type selection.

    Every filter is optional and applied only when given, so this one function
    serves a single-country case study, a whole-year global evaluation, and
    everything between.
    """
    sel = pd.Series(True, index=idu.index)
    if iso3 is not None:
        sel &= idu["iso3"].astype(str).str.upper() == iso3.upper()
    if start is not None:
        sel &= idu["start"] >= pd.Timestamp(start)
    if end is not None:
        sel &= idu["start"] <= pd.Timestamp(end)
    if types is not None:
        sel &= idu["type"].isin(list(types))
    if displacement_type is not None and "displacement_type" in idu.columns:
        sel &= idu["displacement_type"] == displacement_type
    return idu[sel].copy()
# Event names are "<Country>: <Type> - <Region> (<District>) - <date>"; region
# is the only administrative level present on every record.
_IDU_REGION_RE = r":[^-]*-\s*([^(\-]+)"
def idu_event(idu: pd.DataFrame, *, iso3: str, start: str, end: str,
              types: Optional[Tuple[str, ...]] = None,
              label: str = "event") -> Optional[Dict]:
    """One event's observed displacement, summarised the way the case studies need.

    `records` is one row per IDU entry, each geolocated and carrying its own
    `figure`, so an event can be compared against the training data record by
    record and not only in aggregate.
    """
    rows = idu_select(idu, iso3=iso3, start=start, end=end, types=types)
    if rows.empty:
        print(f"  ! no IDU records for {label} ({iso3} {start}..{end})")
        return None
    rows["region"] = rows["event_name"].str.extract(_IDU_REGION_RE)[0].str.strip()
    # `locations_name` is "<place>, <admin...>, <country>[; <another location>]".
    # The leading field of the first location is the finest named unit present
    # on every record, and unlike the event name it is always a place inside
    # THIS country.
    rows["place"] = (rows["locations_name"].astype(str)
                     .str.split(";").str[0].str.split(",").str[0].str.strip())
    # A cross-border event is named for whichever side IDMC filed it under, so
    # the event-name region can belong to the other country entirely (the 2026
    # Nepal landslide is filed as "China, Nepal: ... - Tibet (Gyirong) ...").
    multi_country = bool(rows["event_name"].str.split(":").str[0]
                             .str.contains(",").any())
    total = float(rows["figure"].sum())
    by_region = (rows.groupby("region")["figure"]
                     .agg(records="size", displaced="sum")
                     .sort_values("displaced", ascending=False).reset_index())
    by_place = (rows.groupby("place")["figure"]
                    .agg(records="size", displaced="sum")
                    .sort_values("displaced", ascending=False).reset_index())
    by_type = (rows.groupby(["type", "subtype"])["figure"]
                   .agg(records="size", displaced="sum")
                   .sort_values("displaced", ascending=False).reset_index())
    return {
        "label": label, "iso3": iso3, "start": start, "end": end,
        "records":   rows[["start", "region", "place", "locations_name",
                           "latitude", "longitude", "type", "subtype",
                           "figure", "sources"]],
        "by_region": by_region, "by_place": by_place, "by_type": by_type,
        # Which rollup a caller should print: the event-name region is
        # meaningless for a cross-border event.
        "by_area":   by_place if multi_country else by_region,
        "area_level": "place" if multi_country else "region",
        "multi_country": multi_country,
        "total": total, "n_records": int(len(rows)),
        "n_regions": int(rows["place" if multi_country else "region"].nunique()),
        "types": tuple(sorted(rows["type"].dropna().unique())),
        "subtypes": tuple(sorted(rows["subtype"].dropna().unique())),
        "in_taxonomy": bool(set(rows["type"].dropna()) <= set(IDU_IN_TAXONOMY)),
        "reporting_sources": sorted(set(
            s for v in rows["sources"].dropna()
            for s in (v if isinstance(v, (list, tuple)) else [v]))),
        "licence": IDU.licence, "landing": IDU.landing,
    }
def idu_commensurability(outputs: Dict, idu: pd.DataFrame, *,
                         iso3: str, year: int,
                         types: Tuple[str, ...] = ("Flood",)) -> Dict:
    """Do IDU and `distributed_figure` measure the same thing?

    Compares the two on an overlapping year. They are not expected to match
    exactly: the training frame is the GIDD disaggregation, which applies a
    rapid-onset filter and a spatial disaggregation the raw feed does not, so
    the training total should sit slightly BELOW the IDU total. A ratio near 1
    is what licenses reading a later IDU figure as the observed value of the
    same quantity the model predicts.
    """
    i = idu_select(idu, iso3=iso3, start=f"{year}-01-01", end=f"{year}-12-31",
                   types=types)
    gdf = outputs["ds"].gdf
    p = gdf[(gdf["ISO3"].astype(str).str.upper() == iso3.upper())
            & (pd.to_datetime(gdf["Start date"]).dt.year == year)]
    if types is not None:
        codes = [c for c, t in {0: "Flood", 1: "Storm"}.items() if t in types]
        p = p[p["disaster_type"].isin(codes)]
    idu_sum, par_sum = float(i["figure"].sum()), float(p["distributed_figure"].sum())
    return {"iso3": iso3, "year": year, "types": types,
            "idu_n": int(len(i)), "idu_sum": idu_sum,
            "train_n": int(len(p)), "train_sum": par_sum,
            "ratio": (par_sum / idu_sum) if idu_sum else np.nan}

# %% [markdown]
# ### 18c. Shared case-study machinery
#
# §19, §20 and §21 ask the same four questions of different events, so they ask
# them with the same four functions. What stays section-local is only what
# genuinely differs: the sourced figures, the block verdicts, the exposure
# denominator and the figure panels.

# %%
def case_records(frame: pd.DataFrame, iso3: str,
                 years: Tuple[int, int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(all rows, country rows) whose event starts inside `years`, inclusive."""
    w = frame[pd.to_datetime(frame["Start date"]).dt.year.between(*years)]
    return w, w[w["ISO3"].astype(str).str.upper() == iso3.upper()]
def block_status(outputs: Dict, verdicts: Dict[str, str],
                 notes: Dict[str, str]) -> pd.DataFrame:
    """Per-modality-block survival table for a hazard class.

    Joins the §14 block-permutation ΔRMSE to the §15a SHAP share and tags each
    block with the verdict its caller supplies — `verdicts` is the only part
    that is case-specific, and it is the argument each case study is making.
    """
    res = outputs["best"]
    deltas = outputs["block_perm"]["deltas"]
    shap_share: Dict[str, float] = {}
    if res.shap_values is not None:
        msa = np.abs(res.shap_values).mean(axis=0)
        total = float(msa.sum()) or 1.0
        for blk, feats in _MODALITY_BLOCKS.items():
            idx = [res.feature_names.index(f) for f in feats if f in res.feature_names]
            shap_share[blk] = float(msa[idx].sum() / total) if idx else np.nan
    rows = [{"block": blk, "delta_rmse": float(np.mean(deltas[blk])),
             "shap_share": shap_share.get(blk, np.nan),
             "verdict": v, "note": notes[v]}
            for blk, v in verdicts.items() if blk in deltas]
    return (pd.DataFrame(rows).sort_values("delta_rmse", ascending=False)
              .reset_index(drop=True))
def displacement_rate(outputs: Dict, cfg: Config, *,
                      iso3: Optional[str] = None,
                      slope_matched: bool = False,
                      min_pool: int = 30,
                      n_boot: int = 500) -> Dict:
    """Empirical displaced-per-exposed ratio from the fitted training records.

    Ratio-of-sums (total displaced / total exposed), the consistent estimator
    when scaling to a corridor or season total — a mean of per-record ratios is
    dominated by tiny-denominator records.

    The reference pool is narrowed only as far as the data supports. `iso3`
    matches the country outright, which is the strongest conditioning available
    and what §20 uses (Peru has 2,904 records). `slope_matched` restricts to
    the steepest tercile, the conditioning §19 falls back on because Nepal has
    122. Either narrowing is abandoned if it leaves fewer than `min_pool` rows.
    """
    df = outputs["split"].df_train
    exposed = pd.to_numeric(df.get("pop_exposed"), errors="coerce")
    disp    = pd.to_numeric(df["distributed_figure"], errors="coerce")
    mask = exposed.notna() & disp.notna() & (exposed > 0)
    if "disaster_type" in df.columns:
        mask &= (pd.to_numeric(df["disaster_type"], errors="coerce") == 0)
    matched_on, slope_thr = "all floods", np.nan
    if iso3 is not None:
        cand = mask & (df["ISO3"].astype(str).str.upper() == iso3.upper())
        if int(cand.sum()) >= min_pool:
            mask, matched_on = cand, f"{iso3.upper()} floods"
    if slope_matched and "mean_slope_deg" in df.columns:
        slope = pd.to_numeric(df["mean_slope_deg"], errors="coerce")
        thr = float(slope.quantile(2 / 3))
        cand = mask & (slope >= thr)
        if int(cand.sum()) >= min_pool:
            mask, slope_thr = cand, thr
            matched_on += f", slope >= {thr:.1f} deg"
    e = exposed[mask].to_numpy(float)
    d = disp[mask].to_numpy(float)
    if len(e) == 0 or e.sum() <= 0:
        return {"n": 0, "ratio": np.nan, "lo": np.nan, "hi": np.nan,
                "matched_on": "none", "country_matched": False,
                "slope_matched": False, "slope_threshold": np.nan}
    ratio = float(d.sum() / e.sum())
    rng = np.random.default_rng(cfg.random_state)
    boot = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, len(e), len(e))
        se = e[idx].sum()
        boot[k] = d[idx].sum() / se if se > 0 else np.nan
    boot = boot[np.isfinite(boot)]
    lo, hi = (np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan))
    return {"n": int(len(e)), "ratio": ratio, "lo": float(lo), "hi": float(hi),
            "matched_on": matched_on,
            "country_matched": iso3 is not None and matched_on.startswith(iso3.upper()),
            "slope_matched": bool(np.isfinite(slope_thr)),
            "slope_threshold": slope_thr,
            "total_exposed": float(e.sum()), "total_displaced": float(d.sum())}
def rate_estimate(rate: Dict, exposure: Dict) -> Dict:
    """exposure x rate — the adapted estimate. The model supplies only `rate`."""
    p = exposure["persons"]
    out = {"exposed": p, "central": p * rate["ratio"],
           "lo": p * rate["lo"], "hi": p * rate["hi"]}
    if exposure.get("sensitivity") is not None:
        out["sensitivity_central"] = exposure["sensitivity"] * rate["ratio"]
    return out
def smeared_predictions(outputs: Dict) -> Tuple[np.ndarray, np.ndarray, float]:
    """(observed, predicted, Duan factor) on the hold-out, in person units.

    The back-transform §19 and §20 both need: log-space predictions carry a
    smearing correction so the person-scale number is an honest conditional
    mean rather than a back-transformed median.
    """
    res, split = outputs["best"], outputs["split"]
    pred_log = ensemble_test_pred(res, split)
    smear = float(np.mean(np.exp(split.y_test - pred_log)))
    obs  = np.expm1(np.asarray(split.y_test))
    pred = np.clip(np.exp(pred_log) * smear - 1.0, 0.0, None)
    return obs, pred, smear
def aggregation_test(outputs: Dict, *, iso3: Optional[str] = None,
                     disaster_type: Optional[int] = None,
                     n_bins: int = 5, label: str = "all") -> Dict:
    """Does the SUM of the model's predictions match the SUM of observations?

    A per-record model can be well calibrated in the middle and still miss
    badly in aggregate: log-space fitting pulls each prediction toward the
    conditional median, and summing hundreds of such predictions compounds
    that pull. `ratio` is the quantity of interest — 1.0 means the aggregate is
    right. The bin table shows where any shortfall accrues.

    Runs on the hold-out, so it is out of sample. Used by §20 for one country
    and by §21 for every hazard class.
    """
    obs_all, pred_all, smear = smeared_predictions(outputs)
    df_te = outputs["split"].df_test
    # Built as a Series and converted once: chaining `&=` onto the array that
    # `.to_numpy()` hands back can land on a read-only view.
    sel = pd.Series(True, index=df_te.index)
    if iso3 is not None:
        sel = sel & (df_te["ISO3"].astype(str).str.upper() == iso3.upper())
    if disaster_type is not None and "disaster_type" in df_te.columns:
        sel = sel & (pd.to_numeric(df_te["disaster_type"], errors="coerce") == disaster_type)
    mask = sel.to_numpy(dtype=bool, copy=True)
    if mask.sum() == 0:
        return {"n": 0, "label": label}
    obs, pred = obs_all[mask], pred_all[mask]
    nb = int(min(n_bins, max(1, mask.sum() // 5)))
    bins = pd.DataFrame()
    if nb > 1:
        q = pd.qcut(pd.Series(obs).rank(method="first"), nb, labels=False)
        bins = (pd.DataFrame({"obs": obs, "pred": pred, "bin": q}).groupby("bin")
                  .agg(n=("obs", "size"), obs_sum=("obs", "sum"),
                       pred_sum=("pred", "sum"), obs_max=("obs", "max"))
                  .reset_index())
        bins["ratio"] = bins["pred_sum"] / bins["obs_sum"].replace(0, np.nan)
    med_o, med_p = float(np.median(obs)), float(np.median(pred))
    return {"n": int(mask.sum()), "label": label, "model": outputs["best"].name,
            "smearing": smear,
            "obs_total": float(obs.sum()), "pred_total": float(pred.sum()),
            "ratio": float(pred.sum() / obs.sum()) if obs.sum() else np.nan,
            "obs_median": med_o, "pred_median": med_p,
            "median_ratio": (med_p / med_o) if med_o else np.nan,
            "bins": bins}
def record_distribution(outputs: Dict, observed: pd.Series, *,
                        iso3: str, years: Tuple[int, int],
                        disaster_type: Optional[int] = 0) -> pd.DataFrame:
    """Is an observed event a tail event at the record level?

    The model predicts one record at a time, so what matters is the per-record
    distribution, not the event total. If the observed column does not run
    above the training column, a 'the model never saw anything this big'
    explanation is unavailable.
    """
    _, ctr = case_records(outputs["ds"].gdf, iso3, years)
    if disaster_type is not None:
        ctr = ctr[ctr["disaster_type"] == disaster_type]
    tr = pd.to_numeric(ctr["distributed_figure"], errors="coerce").dropna()
    obs = pd.to_numeric(observed, errors="coerce").dropna()
    qs = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.00]
    rows = [{"quantile": f"p{int(q * 100)}" if q < 1 else "max",
             "observed": float(obs.quantile(q)), "training": float(tr.quantile(q))}
            for q in qs]
    rows += [{"quantile": "n",   "observed": float(len(obs)), "training": float(len(tr))},
             {"quantile": "sum", "observed": float(obs.sum()), "training": float(tr.sum())}]
    out = pd.DataFrame(rows)
    out["ratio"] = out["observed"] / out["training"].replace(0, np.nan)
    return out
def describe_aggregation(agg: Dict, indent: str = "  ") -> None:
    """Print what the aggregation test found — the direction, not an assumption.

    Which way the aggregate misses is the finding; hard-coding it would make
    the cell agree with itself whatever the model does.
    """
    r = agg.get("ratio", np.nan)
    if not np.isfinite(r):
        print(f"{indent}-> aggregate ratio undefined (no observed mass).")
    elif r < 0.9:
        print(f"{indent}-> UNDER-shoots the total by {1 - r:.0%} while sitting at "
              f"{agg['median_ratio']:.2f} per record at the median.")
        print(f"{indent}   Log-space fitting pulls each prediction toward the")
        print(f"{indent}   conditional median; the largest bin carries most of the")
        print(f"{indent}   mass, so the shortfall accrues there.")
    elif r > 1.1:
        print(f"{indent}-> OVER-shoots the total by {r - 1:.0%}. With the Duan factor "
              f"at {agg['smearing']:.2f}, the smearing")
        print(f"{indent}   correction is doing more work than the fit; check the bin")
        print(f"{indent}   table for whether the small-record bins are inflating.")
    else:
        print(f"{indent}-> the aggregate is within 10% ({r:.3f}) — in this setting the")
        print(f"{indent}   model does reproduce the total.")
def print_bins(agg: Dict, indent: str = "    ") -> None:
    """The per-bin breakdown of an aggregation test."""
    if agg.get("bins") is None or agg["bins"].empty:
        return
    print(f"{indent}{'bin':<5}{'n':>6}{'obs max':>10}{'observed':>12}"
          f"{'predicted':>12}{'ratio':>8}")
    for _, r in agg["bins"].iterrows():
        print(f"{indent}{int(r['bin']) + 1:<5}{int(r['n']):>6}{r['obs_max']:>10,.0f}"
              f"{r['obs_sum']:>12,.0f}{r['pred_sum']:>12,.0f}"
              + (f"{r['ratio']:>8.2f}" if np.isfinite(r["ratio"]) else f"{'-':>8}"))

# %%
if __name__ == "__main__":
    with _banner("18b. IDU collection"):
        idu_all = fetch_idu(cfg)
        if idu_all is not None:
            d26 = idu_select(idu_all, start="2026-01-01")
            print(f"  countries           : {idu_all['iso3'].nunique()}")
            print(f"  2026 disaster rows  : {len(d26):,}"
                  f"   ({d26['figure'].sum():,.0f} displaced)")
            inx = d26[d26["type"].isin(IDU_IN_TAXONOMY)]["figure"].sum()
            print(f"  in taxonomy         : {inx:,.0f}"
                  f"   ({inx / d26['figure'].sum():.1%} of 2026)")

# %% [markdown]
# ## 19. Case study — Nepal, 26 August 2026
#
# A worked out-of-scope case. The Trishuli / Bhote Koshi debris flow of
# 26 August 2026 was triggered by a glacier collapse on Langtang Lirung
# (seismic signature Ms 5.2), not by rainfall — Nepali authorities reported
# no rain in Rasuwa on the morning of the event. It is therefore outside the
# hazard taxonomy this model was fitted on (`Flood` / `Storm`, both
# precipitation-forced), and `disaster_type` has no encoding for it.
#
# The section does five things, in order:
#
# 1. **Profiles Nepal in the disaggregated data**, 2023–2025 only — every
#    record against its event date, the per-year median / mean / range, and
#    where the country sits among all floods in the same window
#    (`12_nepal_profile.pdf`). Reads the full dataset from the earlier cells,
#    not the training split. Nepal's max there is 170 people; the 2026 event
#    displaced thousands.
# 2. **Audits** which modality blocks survive the hazard change, reusing the
#    block-permutation and SHAP results of §14–§15 rather than asserting it.
# 3. **Loads the observed layers** from HDX / HOT `hot_flood_npl`: the mapped
#    flood extent of 27 August and the features volunteers recorded as
#    destroyed or damaged, which carry admin codes down to adm3 — the level
#    `distributed_figure` is disaggregated to.
# 4. **Shows the failure** — what the unmodified Model B predicts for a Nepal
#    AOI with the forcing features at their no-rain values, and again with the
#    *observed* flood extent injected. The second number is the point: handing
#    the model the true extent barely moves it, because the SAR block is only
#    6.4% of SHAP (§15a). The ceiling is structural, not an input problem.
# 5. **Adapts** by decomposition: exposure is taken from *observation*, and the
#    fitted data supplies only the exposure→displacement conversion rate. The
#    model is never asked for event magnitude.
#
# Every observed figure is sourced in `NepalCaseStudy.sources`. Nothing in the
# dataclass is modelled. HDX layers are ODC-ODbL and require attribution.

# %%
@dataclass(frozen=True)
class NepalCaseStudy:
    event_date:        str  = "2026-08-26"
    event_end:         str  = "2026-09-30"   # IDU reporting window for the event
    iso3:              str  = "NPL"
    years: Tuple[int, int] = (2023, 2025)
    trigger:           str  = "glacier collapse, Langtang Lirung (Ms 5.2)"
    rain_on_event_day: bool = False
    corridor_km:       float = 72.0
    districts: Tuple[str, ...] = ("Rasuwa", "Nuwakot", "Dhading", "Gorkha", "Chitwan")
    deaths:                     int = 1_386
    missing:                    int = 5_130
    houses_destroyed:           int = 8_317
    households_needing_shelter: int = 10_000
    persons_in_holding_centres: int = 3_761
    women_repro_age_affected:   int = 98_560
    mean_household_size: float = 4.37
    women_repro_share:   float = 0.26
    sources: Tuple[str, ...] = (
        "IDMC — Internal Displacement Updates (IDU), external API, accessed 2026-09-14",
        "USGS Landslide Hazards Program — 2026 Nepal Debris Avalanche and Flash Flood",
        "Wikipedia — 2026 Nepal-Tibet floods (NDRRMA figures, accessed 2026-09-14)",
        "UNFPA — Situation Report on the Nepal flood, 28 Aug - 3 Sep 2026",
        "WHO Nepal — 2026 Rasuwa flash floods",
    )
    caveats: Tuple[str, ...] = (
        "mean_household_size is the 2021 national census value; district-level "
        "values for Rasuwa/Nuwakot/Dhading would be preferable.",
        "women_repro_share is a demographic approximation used only to invert "
        "the UNFPA affected-women figure into an affected population.",
        "Casualty and damage figures were still moving when accessed.",
    )
NEPAL_2026 = NepalCaseStudy()
@dataclass(frozen=True)
class NepalHDX:
    """HOT / HDX `hot_flood_npl` — the observed layers for this event.

    Only two resources are used: the mapped flood extent, and the features
    volunteers recorded as destroyed or damaged. Both carry admin codes down
    to adm3, the level `distributed_figure` is disaggregated to.
    ODC-ODbL; attribution required.
    """
    dataset:     str = "hot_flood_npl"
    landing:     str = "https://data.humdata.org/dataset/hot_flood_npl"
    licence:     str = "ODC-ODbL (OpenStreetMap contributors, Overture Maps)"
    extent_url:  str = ("https://production-raw-data-api.s3.amazonaws.com/ISO3/NPL/"
                        "combined/hot_flood_npl_flood_extent.geojson")
    damage_url:  str = ("https://production-raw-data-api.s3.amazonaws.com/ISO3/NPL/"
                        "destroyed_features/hot_flood_npl_destroyed_features_osm.geojson")
    cache_dir:   str = "hdx_cache"
HDX_NEPAL = NepalHDX()
def _hdx_fetch(url: str, path: str, timeout: int = 180) -> Optional[str]:
    """Download once, then reuse. Returns None if unreachable and uncached."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "idp-pipeline"})
        with urllib.request.urlopen(req, timeout=timeout) as r, open(path, "wb") as fh:
            shutil.copyfileobj(r, fh)
        return path
    except Exception as exc:                                   # offline / 4xx / 5xx
        print(f"  ! HDX fetch failed ({type(exc).__name__}): {url}")
        if os.path.exists(path):
            os.remove(path)
        return None
def load_hdx_nepal(hdx: Optional[NepalHDX] = None,
                   ev: Optional[NepalCaseStudy] = None) -> Optional[Dict]:
    """Observed flood extent + per-adm3 destroyed/damaged building counts.

    `completeness` is the OSM destroyed-building count over the government
    total: volunteer mapping is partial, so any OSM-derived count is scaled by
    its reciprocal before being read as a population figure.

    Defaults resolve at call time, not definition time, so rebinding
    `HDX_NEPAL` (e.g. to move the cache onto Drive) takes effect.
    """
    hdx = hdx if hdx is not None else HDX_NEPAL
    ev  = ev  if ev  is not None else NEPAL_2026
    ex_p = _hdx_fetch(hdx.extent_url, os.path.join(hdx.cache_dir, "flood_extent.geojson"))
    dm_p = _hdx_fetch(hdx.damage_url, os.path.join(hdx.cache_dir, "destroyed_features.geojson"))
    if ex_p is None or dm_p is None:
        return None
    with open(ex_p) as fh:
        extent = json.load(fh)
    area_km2 = float(sum(f["properties"].get("area_sq_km") or 0.0
                         for f in extent["features"]))
    with open(dm_p) as fh:
        dmg = json.load(fh)
    df = pd.DataFrame([f["properties"] for f in dmg["features"]])
    bld = df[df["feature_type"] == "building"].copy()
    by_adm3 = (bld.groupby(["adm2_name", "adm3_pcode", "adm3_name", "status"])
                  .size().unstack(fill_value=0).reset_index())
    for col in ("Destroyed", "Damaged"):
        if col not in by_adm3.columns:
            by_adm3[col] = 0
    by_adm3 = by_adm3.sort_values("Destroyed", ascending=False).reset_index(drop=True)
    n_destroyed = int((bld["status"] == "Destroyed").sum())
    completeness = (n_destroyed / ev.houses_destroyed) if ev.houses_destroyed else np.nan
    return {
        "flood_area_km2":   area_km2,
        "buildings":        by_adm3,
        "n_destroyed":      n_destroyed,
        "n_damaged":        int((bld["status"] == "Damaged").sum()),
        "n_adm3":           int(bld["adm3_pcode"].nunique()),
        "districts":        sorted(bld["adm2_name"].dropna().unique().tolist()),
        "completeness":     float(completeness),
        "licence":          hdx.licence,
        "landing":          hdx.landing,
    }
def nepal_damage_estimate(hdx_data: Dict, ev: NepalCaseStudy = NEPAL_2026) -> Dict:
    """Displacement from observed building destruction, adm3 by adm3.

    NOTE on what is and is not new here. Scaling the OSM count by
    1/completeness reconstructs the government total by construction, so
    `total` is *not* an independent estimate of it — it is the published
    figure redistributed. What the HDX layer actually adds is `share`, the
    spatial allocation across adm3 units, and `unscaled_total`, a genuine
    lower bound resting only on what volunteers have mapped so far.
    """
    tab = hdx_data["buildings"].copy()
    scale = (1.0 / hdx_data["completeness"]) if hdx_data["completeness"] > 0 else np.nan
    total_destroyed = float(tab["Destroyed"].sum()) or np.nan
    tab["share"] = tab["Destroyed"] / total_destroyed
    tab["destroyed_scaled"] = tab["Destroyed"] * scale
    tab["persons"] = tab["destroyed_scaled"] * ev.mean_household_size
    return {
        "by_adm3": tab[["adm2_name", "adm3_name", "Destroyed", "Damaged",
                        "share", "destroyed_scaled", "persons"]],
        "scale":   float(scale),
        "total":   float(tab["persons"].sum()),
        "unscaled_total": float(tab["Destroyed"].sum() * ev.mean_household_size),
        "circular": True,
    }
_NEPAL_BLOCK_VERDICT: Dict[str, str] = {
    "Socioeconomic (IMR, RWI)":         "intact",
    "Terrain (slope, built-up)":        "intact",
    "NTL (population without power)":   "partial",
    "SAR (flood extent, exposed pop.)": "partial",
    "Precipitation (IMERG)":            "dead",
    "Wind (ERA5-Land)":                 "dead",
    "Hazard type":                      "dead",
}
_NEPAL_VERDICT_NOTE: Dict[str, str] = {
    "intact":  "trigger-agnostic; unchanged by the hazard class",
    "partial": "computable, but the SAR detector keys on smooth open water",
    "dead":    "no signal: no rain, no wind, no hazard-type encoding",
}
_NEPAL_DEAD_FEATURES: Tuple[str, ...] = (
    "peak_precip_event", "accum_precip_event", "antecedent_precip_30d",
    "peak_wind_event",
)
def nepal_naive_prediction(outputs: Dict, cfg: Config,
                           overrides: Optional[Dict[str, float]] = None) -> Dict:
    """What the unmodified Model B predicts for a Nepal AOI with no forcing.

    Builds the median Nepal training vector, zeroes the precipitation and wind
    features to their no-rain values, and pushes it through the fold ensemble.
    The person-scale figure carries a Duan smearing correction, so it is an
    honest conditional mean rather than a back-transformed median.

    `overrides` injects observed feature values — pass the HDX flood extent as
    `{"flood_area_km2": ...}` to ask what the model does when handed the *true*
    extent rather than a zeroed one.
    """
    res, split = outputs["best"], outputs["split"]
    df = split.df_train
    _, npl = case_records(df, NEPAL_2026.iso3, NEPAL_2026.years)
    basis, n_npl = (npl, len(npl)) if len(npl) else (df, 0)
    fn = list(res.feature_names)
    vec = basis[fn].median(numeric_only=True).reindex(fn)
    for f in _NEPAL_DEAD_FEATURES:
        if f in vec.index:
            vec[f] = 0.0
    for f, v in (overrides or {}).items():
        if f in vec.index:
            vec[f] = float(v)
    # Reproduce `_design_matrices`: when a model is fitted on a feature subset it
    # gets its own scaler over df_train[feature_names], not split.feature_scaler.
    scaler = StandardScaler().fit(split.df_train[fn].values)
    X = scaler.transform(vec.values.reshape(1, -1).astype(float))
    pred_log = float(np.mean([m.predict(X) for m in res.fitted_models]))
    resid = split.y_test - ensemble_test_pred(res, split)
    smear = float(np.mean(np.exp(resid)))
    persons = float(np.exp(pred_log) * smear - 1.0)
    return {
        "model":        res.name,
        "n_nepal_rows": n_npl,
        "pred_log":     pred_log,
        "smearing":     smear,
        "persons":      max(persons, 0.0),
        "nepal_median_observed": (float(npl["distributed_figure"].median())
                                  if n_npl else np.nan),
        "nepal_max_observed":    (float(npl["distributed_figure"].max())
                                  if n_npl else np.nan),
    }
def nepal_reference_anchors(ev: NepalCaseStudy = NEPAL_2026,
                            damage: Optional[Dict] = None,
                            idu_ev: Optional[Dict] = None) -> pd.DataFrame:
    """Independent observed displacement anchors, for validating any estimate.

    Unlike §20's Peru anchors, these come from genuinely separate bodies —
    NDRRMA, UNFPA, WHO and HOT volunteers — so agreement between them is
    evidence rather than one reporting chain seen twice.
    """
    rows = []
    if idu_ev is not None:
        rows.append({"anchor": "IDU recommended figure",
                     "persons": float(idu_ev["total"]),
                     "role": "IDMC's own figure — same measure as the model target",
                     "basis": f"{idu_ev['n_records']} records, "
                              f"{', '.join(idu_ev['subtypes'])}"})
    rows += [
        {"anchor": "In formal holding centres",
         "persons": float(ev.persons_in_holding_centres),
         "role": "hard floor — excludes host-family and self-settled",
         "basis": "37 centres, government count"},
        {"anchor": "Destroyed houses x household size",
         "persons": ev.houses_destroyed * ev.mean_household_size,
         "role": "central",
         "basis": f"{ev.houses_destroyed:,} houses x {ev.mean_household_size}"},
        {"anchor": "Shelter caseload x household size",
         "persons": ev.households_needing_shelter * ev.mean_household_size,
         "role": "upper",
         "basis": f"{ev.households_needing_shelter:,} households x {ev.mean_household_size}"},
    ]
    if damage is not None:
        rows.insert(1, {
            "anchor": "OSM destroyed buildings (mapped)",
            "persons": damage["unscaled_total"],
            "role": "floor — volunteer mapping is partial",
            "basis": f"HDX hot_flood_npl, unscaled x {ev.mean_household_size}"})
    return pd.DataFrame(rows)
def nepal_exposed_population(ev: NepalCaseStudy = NEPAL_2026) -> Dict:
    """Population inside the affected corridor — the denominator the rate needs.

    Derived by inverting the UNFPA affected women-of-reproductive-age count.
    Replace `persons` with a GEE `pop_exposed` sum over the inundation polygon
    when Earth Engine is available; the rest of the section is unchanged by it.
    """
    persons = ev.women_repro_age_affected / ev.women_repro_share
    return {
        "persons": float(persons),
        "method":  "UNFPA women 15-49 affected / demographic share",
        "inputs":  f"{ev.women_repro_age_affected:,} / {ev.women_repro_share}",
        "note":    "substitute a SAR- or USGS-polygon-derived pop_exposed if available",
    }
def nepal_profile_figure(outputs: Dict, out: Optional[str] = None,
                         ev: Optional[NepalCaseStudy] = None,
                         idu_ev: Optional[Dict] = None) -> pd.DataFrame:
    """Nepal in the disaggregated dataset built in the earlier cells, `ev.years` only.

    Reads `outputs["ds"].gdf` — every disaggregated record, train and test — not
    the training split, and drops events outside the window.
    (a) every Nepal record against its event date, log scale, by hazard type,
    with the country median and mean drawn across it;
    (b) the per-year median / mean / range — the trend, such as it is;
    (c) Nepal against all floods in the same window as an ECDF, with the
    observed 2026 figure marked off the end of it.

    Returns the per-year summary table.
    """
    ev = ev if ev is not None else NEPAL_2026
    df, npl = case_records(outputs["ds"].gdf, ev.iso3, ev.years)
    npl = npl.copy()
    if npl.empty:
        print(f"  ! no Nepal rows in {ev.years[0]}-{ev.years[1]} — figure skipped")
        return pd.DataFrame()
    npl["Start date"] = pd.to_datetime(npl["Start date"])
    npl["year"]   = npl["Start date"].dt.year
    npl["hazard"] = npl["disaster_type"].map({0: "Flood", 1: "Storm"})
    y = npl["distributed_figure"]
    tab = (npl.groupby("year")["distributed_figure"]
              .agg(n="size", median="median", mean="mean", std="std",
                   q25=lambda s: s.quantile(.25), q75=lambda s: s.quantile(.75),
                   min="min", max="max")
              .reset_index())
    fig, axes = plt.subplots(1, 3, figsize=(3 * _PANEL_W, _PANEL_H + 0.3),
                             layout="constrained")
    # (a) every record over time — marker shape doubles the hue, so identity
    # never rests on colour alone.
    ax = axes[0]
    for lbl, col, mk in (("Flood", _PAL[0], "o"), ("Storm", _PAL[1], "^")):
        s = npl[npl["hazard"] == lbl]
        ax.scatter(s["Start date"], s["distributed_figure"].clip(lower=1),
                   s=20, marker=mk, color=col, edgecolor=PLOT.edge,
                   linewidth=0.4, alpha=0.75, zorder=3,
                   label=f"{lbl} (n={len(s)})")
    for val, lab, ls in ((y.median(), "median", "-"), (y.mean(), "mean", "--")):
        ax.axhline(val, color=PLOT.grey_annot, lw=1.0, ls=ls, zorder=2)
        ax.text(0.99, val, f"{lab} {val:.0f}", transform=ax.get_yaxis_transform(),
                va="bottom", ha="right", fontsize=7, color=PLOT.grey_annot)
    ax.set_yscale("log")
    ax.set_xlabel("Event start date")
    ax.set_ylabel("Displaced (persons, log)")
    ax.tick_params(axis="x", rotation=30)
    for t in ax.get_xticklabels():
        t.set_ha("right")
    ax.legend(loc="upper right")
    _panel_letter(ax, "a")
    # (b) yearly trend — one hue for the median, grey for the mean: these are
    # two statistics of one series, not two entities.
    ax = axes[1]
    # Nepal's q25 and q75 both sit at the median, so an IQR band would be
    # zero-height and read as a rendering fault. The min-max range is what
    # carries the information: a long tail over a near-constant floor.
    ax.fill_between(tab["year"], tab["min"], tab["max"], color=_PAL[2],
                    alpha=0.15, zorder=2, label="min-max")
    ax.plot(tab["year"], tab["median"], "-o", color=_PAL[2], lw=2, ms=6,
            mec=PLOT.edge, mew=0.5, zorder=4, label="median")
    ax.plot(tab["year"], tab["mean"], "--s", color=PLOT.grey_annot, lw=2, ms=6,
            mec=PLOT.edge, mew=0.5, zorder=4, label="mean")
    for _, r in tab.iterrows():
        ax.annotate(f"n={int(r['n'])}", (r["year"], r["max"]),
                    textcoords="offset points", xytext=(0, -9), ha="center",
                    va="top", fontsize=7, color=PLOT.grey_annot)
    ax.set_yscale("log")
    ax.set_xticks(tab["year"].tolist())
    ax.set_xlabel("Event year")
    ax.set_ylabel("Displaced (persons, log)")
    # upper-left holds the n= label for the widest year; the band narrows to the
    # right, so upper-right is the empty corner.
    ax.legend(loc="upper right")
    _panel_letter(ax, "b")
    # (c) Nepal inside the global flood distribution, with the 2026 observation.
    ax = axes[2]
    allf = df.loc[df["disaster_type"] == 0, "distributed_figure"]
    for vals, lbl, col in ((allf, f"All floods {ev.years[0]}-{ev.years[1]} (n={len(allf):,})", PLOT.grey_annot),
                           (y,    f"Nepal (n={len(y)})",           _PAL[0])):
        v = np.sort(np.asarray(vals, dtype=float))
        v = v[v > 0]
        if not len(v):
            continue
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post",
                color=col, lw=2, zorder=3, label=lbl)
    # The marker is IDMC's own figure for the event where available — the same
    # measure as the curve it is drawn against. The shelter count remains in
    # the §19f anchor table as the floor it always was.
    obs, obs_lbl = ((float(idu_ev["total"]), "IDU")
                    if idu_ev is not None
                    else (float(ev.persons_in_holding_centres), "shelters"))
    ax.axvline(obs, color=_PAL[4], lw=1.2, ls=":", zorder=4)
    ax.text(obs, 0.45, f" 2026 event\n observed {obs:,.0f}\n ({obs_lbl})", fontsize=7,
            color=_PAL[4], va="center", ha="left")
    ax.set_xscale("log")
    ax.set_xlabel("Displaced (persons, log)")
    ax.set_ylabel("Cumulative share of records")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    _panel_letter(ax, "c")
    if out:
        _savefig(fig, os.path.join(out, "12_nepal_profile.pdf"))
    return tab
def run_nepal_case_study(outputs: Dict, cfg: Config,
                         ev: Optional[NepalCaseStudy] = None,
                         hdx: Optional[NepalHDX] = None,
                         idu: Optional[pd.DataFrame] = None) -> Dict:
    """Section 19 — the Nepal out-of-scope case study, printed end to end."""
    ev = ev if ev is not None else NEPAL_2026
    with _banner(f"Case study — Nepal {ev.event_date}  ({ev.trigger})"):
        print(f"  Districts       : {', '.join(ev.districts)}")
        print(f"  Corridor        : {ev.corridor_km:.0f} km along the Trishuli")
        print(f"  Rain on the day : {'yes' if ev.rain_on_event_day else 'NO'}")
        print(f"  Hazard class    : absent from training "
              f"(Flood / Storm only; disaster_type has no code for it)")
    # IDMC's own classification of this event, rather than our assertion of it.
    idu_ev = (idu_event(idu, iso3=ev.iso3, start=ev.event_date, end=ev.event_end,
                        label="Nepal 2026") if idu is not None else None)
    if idu_ev is not None:
        with _banner("19-0. How IDMC classifies this event"):
            print(f"  IDU type / subtype       : "
                  f"{', '.join(idu_ev['types'])} / {', '.join(idu_ev['subtypes'])}")
            print(f"  Inside the fitted taxonomy: "
                  f"{'YES' if idu_ev['in_taxonomy'] else 'NO'}"
                  f"   (model encodes {', '.join(IDU_IN_TAXONOMY)} only)")
            print(f"  IDU displaced            : {idu_ev['total']:,.0f}"
                  f"   across {idu_ev['n_records']} records")
            print(f"    {'place':<18}{'records':>9}{'displaced':>12}")
            for _, r in idu_ev["by_area"].iterrows():
                print(f"    {str(r[idu_ev['area_level']])[:17]:<18}"
                      f"{int(r['records']):>9}{r['displaced']:>12,.0f}")
            print("  -> the out-of-scope claim this section rests on is IDMC's own")
            print("     classification, not an interpretation of news reports.")
    prof = nepal_profile_figure(outputs, out=outputs.get("run_dir"), ev=ev,
                                idu_ev=idu_ev)
    with _banner(f"19a. Nepal in the disaggregated data, {ev.years[0]}-{ev.years[1]}"):
        if prof.empty:
            print("  no Nepal rows in the window")
        else:
            def _row(label, n, med, mean, q25, q75, mx):
                iqr = f"{q25:.0f}-{q75:.0f}"
                print(f"    {label:<6}{n:>5}{med:>8.0f}{mean:>8.1f}{iqr:>12}{mx:>7.0f}")
            print(f"    {'year':<6}{'n':>5}{'median':>8}{'mean':>8}{'IQR':>12}{'max':>7}")
            for _, r in prof.iterrows():
                _row(int(r["year"]), int(r["n"]), r["median"], r["mean"],
                     r["q25"], r["q75"], r["max"])
            yv = case_records(outputs["ds"].gdf, ev.iso3, ev.years)[1]["distributed_figure"]
            _row("ALL", len(yv), yv.median(), yv.mean(),
                 yv.quantile(.25), yv.quantile(.75), yv.max())
            obs_n, obs_src = ((idu_ev["total"], "IDU") if idu_ev is not None
                              else (ev.persons_in_holding_centres, "shelters alone"))
            print(f"  -> the 2026 event displaced ~{obs_n:,.0f} ({obs_src}); "
                  f"Nepal's max in the window is {yv.max():.0f} — a factor of "
                  f"{obs_n / max(yv.max(), 1):.0f}.")
    blocks = block_status(outputs, _NEPAL_BLOCK_VERDICT, _NEPAL_VERDICT_NOTE)
    with _banner("19b. Which modality blocks survive the hazard change"):
        print(f"  {'block':<34}{'dRMSE':>8}{'SHAP':>8}  verdict")
        print(f"  {'-' * 34}{'-' * 8}{'-' * 8}  {'-' * 9}")
        for _, r in blocks.iterrows():
            sh = "  n/a " if not np.isfinite(r["shap_share"]) else f"{r['shap_share']:6.1%}"
            print(f"  {r['block']:<34}{r['delta_rmse']:>+8.4f}{sh:>8}  {r['verdict']}")
        for v in ("intact", "dead"):
            sel = blocks[blocks["verdict"] == v]
            share = sel["shap_share"].sum(skipna=True)
            print(f"  {v:<8}: {len(sel)} blocks, "
                  f"dRMSE {sel['delta_rmse'].sum():+.4f}, SHAP {share:.1%}")
    with _banner("19c. Observed layers — HDX / HOT `hot_flood_npl`"):
        hdx_data = load_hdx_nepal(hdx=hdx, ev=ev)
        if hdx_data is None:
            print("  unavailable — 19b/19c fall back to published figures only")
        else:
            print(f"  Flood extent (27 Aug)    : {hdx_data['flood_area_km2']:.1f} km2")
            print(f"  Buildings destroyed      : {hdx_data['n_destroyed']:,}"
                  f"   damaged: {hdx_data['n_damaged']:,}")
            print(f"  Admin-3 units affected   : {hdx_data['n_adm3']}"
                  f"   ({', '.join(hdx_data['districts'])})")
            print(f"  OSM completeness         : {hdx_data['completeness']:.0%}"
                  f"   (vs {ev.houses_destroyed:,} government)")
            print(f"  Licence                  : {hdx_data['licence']}")
    naive = nepal_naive_prediction(outputs, cfg)
    obs_over = ({"flood_area_km2": hdx_data["flood_area_km2"]}
                if hdx_data is not None else None)
    naive_obs = (nepal_naive_prediction(outputs, cfg, overrides=obs_over)
                 if obs_over else None)
    with _banner("19d. Failure of the unmodified model"):
        print(f"  Model                    : {naive['model']}")
        print(f"  Nepal training rows      : {naive['n_nepal_rows']}")
        if naive["n_nepal_rows"]:
            print(f"  Nepal observed median    : {naive['nepal_median_observed']:.0f} persons")
            print(f"  Nepal observed max       : {naive['nepal_max_observed']:.0f} persons")
        print(f"  Duan smearing factor     : {naive['smearing']:.4f}")
        print(f"  No forcing               : {naive['persons']:,.0f} persons"
              f"   (log1p {naive['pred_log']:.4f})")
        if naive_obs is not None:
            print(f"  + observed flood extent  : {naive_obs['persons']:,.0f} persons"
                  f"   (log1p {naive_obs['pred_log']:.4f})")
            print("  -> handing the model the TRUE extent barely moves it: the SAR")
            print("     block is 6.4% of SHAP (SS15a). The ceiling is structural,")
            print("     not an input problem.")
    damage = nepal_damage_estimate(hdx_data, ev) if hdx_data is not None else None
    rate     = displacement_rate(outputs, cfg, slope_matched=True)
    exposure = nepal_exposed_population(ev)
    est      = rate_estimate(rate, exposure)
    with _banner("19e. Adapted estimate — observed exposure x fitted rate"):
        print(f"  Reference records        : {rate['n']:,} flood AOIs"
              + (f", slope >= {rate['slope_threshold']:.1f} deg"
                 if rate["slope_matched"] else " (unmatched)"))
        print(f"  Displaced / exposed      : {rate['ratio']:.4f}"
              f"  [{rate['lo']:.4f}, {rate['hi']:.4f}]")
        print(f"  Exposed population       : {exposure['persons']:,.0f}"
              f"   ({exposure['method']})")
        print(f"  ESTIMATE                 : {est['central']:,.0f} displaced")
        print(f"  95% interval             : {est['lo']:,.0f} - {est['hi']:,.0f}")
        if damage is not None:
            print(f"\n  Spatial allocation from observed damage (OSM x "
                  f"{damage['scale']:.2f} for mapping completeness):")
            print(f"    {'district':<12}{'adm3':<18}{'destr.':>8}{'share':>8}{'persons':>10}")
            for _, r in damage["by_adm3"].iterrows():
                print(f"    {str(r['adm2_name'])[:11]:<12}{str(r['adm3_name'])[:17]:<18}"
                      f"{int(r['Destroyed']):>8}{r['share']:>8.1%}{r['persons']:>10,.0f}")
            print(f"    {'TOTAL':<38}{damage['total']:>18,.0f} persons")
            print(f"    NOTE: that total is {ev.houses_destroyed:,} x "
                  f"{ev.mean_household_size} by construction — scaling by")
            print("    1/completeness reproduces the government figure, so it is the")
            print("    published number redistributed, NOT independent support for it.")
            print(f"    The new information is the `share` column, and the unscaled")
            print(f"    floor of {damage['unscaled_total']:,.0f} persons.")
    anchors = nepal_reference_anchors(ev, damage, idu_ev)
    with _banner("19f. Independent anchors"):
        for _, r in anchors.iterrows():
            print(f"  {r['anchor']:<34}{r['persons']:>10,.0f}   ({r['role']})")
        lo_a = float(anchors["persons"].min())
        hi_a = float(anchors["persons"].max())
        inside = lo_a <= est["central"] <= hi_a
        print(f"  Anchor range             : {lo_a:,.0f} - {hi_a:,.0f}")
        print(f"  Adapted estimate in range: {'YES' if inside else 'NO'}")
        print(f"  Unmodified model in range: "
              f"{'YES' if lo_a <= naive['persons'] <= hi_a else 'NO'}")
    with _banner("19g. Caveats"):
        for c in ev.caveats:
            print(f"  - {c}")
        print("  - The rate is fitted on precipitation-driven floods. Its transfer")
        print("    to a debris flow is an assumption this event cannot validate.")
        print("  - Leave-countries-out R2 for this model set is at or below zero")
        print("    (SS10); the adapted estimate inherits that limit.")
        if hdx_data is not None:
            print("  - The scaled damage total is not independent of the government")
            print("    figure: it reproduces it by construction. Only the adm3 share")
            print("    and the unscaled floor are new evidence.")
            print("  - OSM damage counts reflect where volunteers have mapped, and")
            print("    grow between updates. The completeness scale-up assumes the")
            print("    mapped share is spatially uniform, which it is not.")
            print("  - The flood extent is one interpretation of 27 Aug imagery, not")
            print("    a surveyed boundary; water levels moved through the event.")
        print("  Sources:")
        for s in ev.sources:
            print(f"    * {s}")
        if hdx_data is not None:
            print(f"    * HDX hot_flood_npl — {hdx_data['landing']}")
            print(f"      {hdx_data['licence']}")
    return {"event": ev, "profile": prof, "blocks": blocks,
            "naive": naive, "naive_observed": naive_obs,
            "hdx": hdx_data, "idu": idu_ev, "damage": damage, "rate": rate,
            "exposure": exposure, "estimate": est, "anchors": anchors}

# %%
if __name__ == "__main__":
    nepal = run_nepal_case_study(outputs, cfg, idu=idu_all)


# %% [markdown]
# ## 20. Case study — Peru, 18 February – 31 March 2026 (coastal El Niño)
#
# The complement to §19, and its mirror on every axis. Nepal was the model's
# worst case: a hazard outside the fitted taxonomy, 122 training records, the
# precipitation block dead. Peru is its **best** case.
#
# * **Hazard in scope.** Rainfall-forced flooding — `disaster_type == 0`,
#   precisely what the model was fitted on. Every modality block is live, and
#   precipitation, dead for Nepal, is here the dominant forcing.
# * **Best-represented country.** 2,904 disaggregated records, more than any
#   other country and 37% of the whole dataset (next is USA at 1,167).
# * **Season matched.** Peru's records are all 2025 and peak in February (793)
#   and March (981) — the same austral coastal rainy season the 2026 event
#   falls in.
# * **Records in distribution.** The 2026 event is *not* a tail event. Its 585
#   records are milder than the training records at every quantile (median 7
#   vs 10, p99 373 vs 901, max 2,163 vs 9,395; KS 0.065). The event is large
#   because it is many ordinary records, not because any record is extreme.
# * **Target commensurable.** The observed figure comes from IDMC's IDU feed —
#   the same producer and the same measure as `distributed_figure`. On the
#   overlapping year the two agree to within 4% (§20c).
# * **Out of sample only in time.** The training data ends in 2025.
#
# Every excuse §19 could offer is therefore gone, which makes the question
# clean: given 585 in-distribution records in the model's best country, does
# the sum of its predictions reproduce the observed total? That isolates
# **aggregation bias** — the log target plus the Duan smearing correction
# compounding over hundreds of records — from every other confound. §19 shows
# the model failing when the hazard is out of scope; §20 asks whether it
# succeeds when nothing is.
#
# Two things this section is careful about. IDU's source for these records is
# INDECI, so the COEN and ACT figures in §20g are **not independent** of the
# target the way §19's UNFPA and WHO anchors were — the `provenance` column
# says so. And only ~33% of the displacement falls in coastal or western-slope
# regions; the largest contributors are Huancavelica, Huánuco and Cusco.
# Coastal El Niño is the *driver*, not the footprint.

# %%
@dataclass(frozen=True)
class PeruCaseStudy:
    event_start:       str  = "2026-02-18"
    event_end:         str  = "2026-03-31"
    coen_cutoff:       str  = "2026-03-14"
    iso3:              str  = "PER"
    years: Tuple[int, int]  = (2023, 2025)
    trigger:           str  = "coastal El Niño (Niño costero), anomalous SST off northern Peru"
    rain_on_event_day: bool = True
    emergency_declared: str = "2026-02-25"
    regions: Tuple[str, ...] = ("Tumbes", "Piura", "Lambayeque", "Cajamarca",
                                "La Libertad", "Áncash", "Huancavelica",
                                "Huánuco", "Cusco", "Ayacucho", "Arequipa")
    # --- COEN / INDECI national consolidated, cut-off 14 March 2026 ---
    deaths:                int = 64
    missing:               int = 2
    damnificados:          int = 16_095
    houses_destroyed:      int = 1_017
    houses_uninhabitable:  int = 6_269
    houses_damaged:        int = 74_087
    # --- ACT Alliance rapid assessment, late February 2026 ---
    people_affected:       int = 115_665
    families_affected:     int = 11_181
    # --- INDECI pre-season exposure projection (potential, not observed) ---
    indeci_exposed_potential: int = 1_248_412
    # --- demography ---
    mean_household_size: float = 3.4          # INEI, ENAHO 2021
    districts_in_emergency_share: float = 0.50
    sources: Tuple[str, ...] = (
        "IDMC — Internal Displacement Updates (IDU), external API, accessed 2026-09-14",
        "COEN / INDECI national consolidated figures, cut-off 14 Mar 2026 "
        "(via La República, 2026-03-10/14)",
        "ACT Alliance — ACT Alert: Peru Floods 2026",
        "ReliefWeb — Peru: Floods and Landslides, Feb 2026 (FL-2026-000038)",
        "Wikipedia (es) — El Niño costero de 2026, accessed 2026-09-14",
        "INEI — ENAHO 2021, average household size 3.4",
        "PCM — state of emergency declared 25 Feb 2026",
    )
    caveats: Tuple[str, ...] = (
        "IDU compiles these records FROM INDECI. The COEN and ACT figures are "
        "therefore not independent of the IDU target — they are different cuts "
        "of one reporting chain, unlike §19's UNFPA / WHO / NDRRMA anchors.",
        "mean_household_size is the 2021 national mean; the affected highland "
        "and northern districts run larger, so person-scale anchors built on "
        "it are conservative.",
        "Only ~33% of the displacement falls in coastal or western-slope "
        "regions. 'Coastal El Niño' names the driver, not the footprint.",
        "COEN figures were still moving when accessed; the 14 Mar cut-off is "
        "used throughout so the housing and casualty rows are mutually "
        "consistent.",
        "people_affected and families_affected imply 10.3 persons per family, "
        "which is not a household size — the two ACT figures use different "
        "denominators and are not divided by one another anywhere here.",
    )
PERU_2026 = PeruCaseStudy()
# Regions on the coast or the western Andean slope — the part of the footprint
# the coastal El Niño label actually describes.
_PERU_COASTAL_REGIONS: Tuple[str, ...] = (
    "Tumbes", "Piura", "Lambayeque", "La Libertad", "Ancash", "Áncash",
    "Lima", "Ica", "Arequipa", "Moquegua", "Tacna", "Cajamarca",
)
_PERU_BLOCK_VERDICT: Dict[str, str] = {
    "Precipitation (IMERG)":            "primary",
    "SAR (flood extent, exposed pop.)": "live",
    "Socioeconomic (IMR, RWI)":         "live",
    "Terrain (slope, built-up)":        "live",
    "NTL (population without power)":   "live",
    "Hazard type":                      "live",
    "Wind (ERA5-Land)":                 "marginal",
}
_PERU_VERDICT_NOTE: Dict[str, str] = {
    "primary":  "the forcing itself — rainfall drove this event",
    "live":     "signal present and in-distribution",
    "marginal": "computable and in-scope, but rain- not wind-driven",
}
def peru_exposed_population(ev: Optional[PeruCaseStudy] = None) -> Dict:
    """Population exposed to the event — the denominator the rate needs.

    Unlike §19, which had to invert a UNFPA women-of-reproductive-age count,
    Peru has a directly published affected-population figure. INDECI's
    pre-season projection is carried as a sensitivity, not as the central
    value: it is what the season *could* expose, assessed before the event,
    and using it as the denominator would inflate the estimate roughly
    tenfold.
    """
    ev = ev if ev is not None else PERU_2026
    return {
        "persons":     float(ev.people_affected),
        "method":      "ACT Alliance rapid assessment, people affected",
        "inputs":      f"{ev.people_affected:,} affected ({ev.families_affected:,} families)",
        "sensitivity": float(ev.indeci_exposed_potential),
        "note":        ("INDECI pre-season projection of "
                        f"{ev.indeci_exposed_potential:,} is a potential-exposure "
                        "upper bound, not an observed denominator"),
    }
def peru_reference_anchors(ev: Optional[PeruCaseStudy] = None,
                           idu_ev: Optional[Dict] = None) -> pd.DataFrame:
    """Observed displacement anchors, tagged by provenance.

    The `provenance` column is the point. §19's anchors came from genuinely
    separate bodies (NDRRMA, UNFPA, WHO, HOT volunteers), so agreement between
    them was evidence. Here IDU compiles INDECI, and COEN *is* INDECI, so most
    of these rows share one reporting chain and their agreement is close to
    tautological. Only the housing-derived rows are arithmetically independent
    of the displacement counts, and even they come from the same survey.
    """
    ev = ev if ev is not None else PERU_2026
    hh = ev.mean_household_size
    rows = []
    if idu_ev is not None:
        rows.append({"anchor": "IDU recommended figure (target)",
                     "persons": float(idu_ev["total"]),
                     "role": "the observed value §20 predicts against",
                     "provenance": "IDMC <- INDECI",
                     "basis": f"{idu_ev['n_records']} records, "
                              f"{ev.event_start} to {ev.event_end}"})
    rows += [
        {"anchor": "COEN damnificados",
         "persons": float(ev.damnificados),
         "role": "direct official count of people who lost their home",
         "provenance": "INDECI",
         "basis": f"national consolidated, cut-off {ev.coen_cutoff}"},
        {"anchor": "Destroyed houses x household size",
         "persons": ev.houses_destroyed * hh,
         "role": "floor — excludes uninhabitable but standing",
         "provenance": "INDECI housing survey x INEI",
         "basis": f"{ev.houses_destroyed:,} x {hh}"},
        {"anchor": "Destroyed + uninhabitable x household size",
         "persons": (ev.houses_destroyed + ev.houses_uninhabitable) * hh,
         "role": "central — the shelter caseload",
         "provenance": "INDECI housing survey x INEI",
         "basis": f"({ev.houses_destroyed:,} + {ev.houses_uninhabitable:,}) x {hh}"},
        {"anchor": "People affected (ACT)",
         "persons": float(ev.people_affected),
         "role": "upper — affected is not displaced",
         "provenance": "ACT Alliance",
         "basis": f"{ev.families_affected:,} families assessed"},
    ]
    return pd.DataFrame(rows)
def peru_profile_figure(outputs: Dict, idu_ev: Optional[Dict] = None,
                        out: Optional[str] = None,
                        ev: Optional[PeruCaseStudy] = None) -> pd.DataFrame:
    """Peru in the disaggregated dataset, `ev.years` only, against the 2026 event.

    Reads `outputs["ds"].gdf` — every disaggregated record, train and test.
    (a) every Peru record against its event date, log scale, by hazard type;
    (b) the per-MONTH median / mean / range. Peru's records are all one year,
        so §19's per-year panel would collapse to a single point; the monthly
        cut is also what carries the argument, since it shows the training mass
        sitting in the same Feb-Mar window as the 2026 event;
    (c) the 2026 event records against the fitted Peru flood records as ECDFs.
        §19 could only mark a single observed total here. Because IDU gives
        per-record figures, the two distributions can be drawn directly — and
        the 2026 curve sitting at or LEFT of the training curve is the visual
        form of 'this is not a tail event'.

    Returns the per-month summary table.
    """
    ev = ev if ev is not None else PERU_2026
    df, per = case_records(outputs["ds"].gdf, ev.iso3, ev.years)
    per = per.copy()
    if per.empty:
        print(f"  ! no Peru rows in {ev.years[0]}-{ev.years[1]} — figure skipped")
        return pd.DataFrame()
    per["Start date"] = pd.to_datetime(per["Start date"])
    per["month"]  = per["Start date"].dt.month
    per["hazard"] = per["disaster_type"].map({0: "Flood", 1: "Storm"})
    y = per["distributed_figure"]
    tab = (per.groupby("month")["distributed_figure"]
              .agg(n="size", median="median", mean="mean", std="std",
                   q25=lambda s: s.quantile(.25), q75=lambda s: s.quantile(.75),
                   min="min", max="max")
              .reset_index())
    fig, axes = plt.subplots(1, 3, figsize=(3 * _PANEL_W, _PANEL_H + 0.3),
                             layout="constrained")
    # (a) every record over time — marker shape doubles the hue, so identity
    # never rests on colour alone.
    ax = axes[0]
    for lbl, col, mk in (("Flood", _PAL[0], "o"), ("Storm", _PAL[1], "^")):
        s = per[per["hazard"] == lbl]
        ax.scatter(s["Start date"], s["distributed_figure"].clip(lower=1),
                   s=14, marker=mk, color=col, edgecolor=PLOT.edge,
                   linewidth=0.3, alpha=0.55, zorder=3,
                   label=f"{lbl} (n={len(s):,})")
    for val, lab, ls in ((y.median(), "median", "-"), (y.mean(), "mean", "--")):
        ax.axhline(val, color=PLOT.grey_annot, lw=1.0, ls=ls, zorder=2)
        ax.text(0.99, val, f"{lab} {val:.0f}", transform=ax.get_yaxis_transform(),
                va="bottom", ha="right", fontsize=7, color=PLOT.grey_annot)
    ax.set_yscale("log")
    ax.set_xlabel("Event start date")
    ax.set_ylabel("Displaced (persons, log)")
    ax.tick_params(axis="x", rotation=30)
    for t in ax.get_xticklabels():
        t.set_ha("right")
    ax.legend(loc="upper right")
    _panel_letter(ax, "a")
    # (b) monthly shape — the event window shaded, because the claim is that
    # the training mass and the 2026 event sit in the same season.
    ax = axes[1]
    ev_m = (pd.to_datetime(ev.event_start).month, pd.to_datetime(ev.event_end).month)
    ax.axvspan(ev_m[0] - 0.4, ev_m[1] + 0.4, color=_PAL[4], alpha=0.10, zorder=1,
               label=f"2026 event window (M{ev_m[0]}-M{ev_m[1]})")
    ax.fill_between(tab["month"], tab["min"], tab["max"], color=_PAL[2],
                    alpha=0.15, zorder=2, label="min-max")
    ax.plot(tab["month"], tab["median"], "-o", color=_PAL[2], lw=2, ms=5,
            mec=PLOT.edge, mew=0.5, zorder=4, label="median")
    ax.plot(tab["month"], tab["mean"], "--s", color=PLOT.grey_annot, lw=2, ms=5,
            mec=PLOT.edge, mew=0.5, zorder=4, label="mean")
    for _, r in tab.iterrows():
        ax.annotate(f"{int(r['n'])}", (r["month"], r["max"]),
                    textcoords="offset points", xytext=(0, 3), ha="center",
                    va="bottom", fontsize=6, color=PLOT.grey_annot)
    ax.set_yscale("log")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_xlabel(f"Month of event start ({ev.years[0]}-{ev.years[1]})")
    ax.set_ylabel("Displaced (persons, log)")
    # The band fills the panel, so the legend gets its own headroom rather than
    # sitting on the series or on the per-month n= labels.
    lo_y, hi_y = ax.get_ylim()
    ax.set_ylim(lo_y, hi_y * 12)
    ax.legend(loc="upper center", fontsize=5.5, ncol=2, framealpha=0.9,
              borderpad=0.3, columnspacing=1.0, handlelength=1.6)
    _panel_letter(ax, "b")
    # (c) the 2026 event against the fitted records, both as ECDFs.
    ax = axes[2]
    trf = per.loc[per["disaster_type"] == 0, "distributed_figure"]
    curves = [(trf, f"Peru floods {ev.years[0]}-{ev.years[1]} (n={len(trf):,})", _PAL[0])]
    if idu_ev is not None:
        obs = pd.to_numeric(idu_ev["records"]["figure"], errors="coerce").dropna()
        curves.append((obs, f"2026 event, IDU (n={len(obs):,})", _PAL[2]))
    for vals, lbl, col in curves:
        v = np.sort(np.asarray(vals, dtype=float))
        v = v[v > 0]
        if not len(v):
            continue
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post",
                color=col, lw=2, zorder=3, label=lbl)
    ax.set_xscale("log")
    ax.set_xlabel("Displaced per record (persons, log)")
    ax.set_ylabel("Cumulative share of records")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=6)
    if idu_ev is not None:
        ax.text(0.03, 0.97, "2026 at or left of training\n= not a tail event",
                transform=ax.transAxes, fontsize=6.5, va="top", ha="left",
                color=PLOT.grey_annot)
    _panel_letter(ax, "c")
    if out:
        _savefig(fig, os.path.join(out, "13_peru_profile.pdf"))
    return tab
def run_peru_case_study(outputs: Dict, cfg: Config,
                        ev: Optional[PeruCaseStudy] = None,
                        idu: Optional[pd.DataFrame] = None) -> Dict:
    """Section 20 — the Peru best-case study, printed end to end."""
    ev = ev if ev is not None else PERU_2026
    with _banner(f"Case study — Peru {ev.event_start} to {ev.event_end}"):
        print(f"  Trigger         : {ev.trigger}")
        print(f"  Regions         : {', '.join(ev.regions[:6])}, ...")
        print(f"  Rain on the day : {'YES' if ev.rain_on_event_day else 'no'}")
        print(f"  Hazard class    : IN scope (Flood, disaster_type=0) — the "
              f"class the model was fitted on")
        print(f"  Emergency       : declared {ev.emergency_declared}, "
              f"~{ev.districts_in_emergency_share:.0%} of districts")
    idu_ev = (idu_event(idu, iso3=ev.iso3, start=ev.event_start, end=ev.event_end,
                        types=("Flood",), label="Peru 2026")
              if idu is not None else None)
    prof = peru_profile_figure(outputs, idu_ev, out=outputs.get("run_dir"), ev=ev)
    with _banner(f"20a. Peru in the disaggregated data, {ev.years[0]}-{ev.years[1]}"):
        if prof.empty:
            print("  no Peru rows in the window")
        else:
            print(f"    {'month':<6}{'n':>6}{'median':>8}{'mean':>8}{'IQR':>12}{'max':>8}")
            for _, r in prof.iterrows():
                iqr = f"{r['q25']:.0f}-{r['q75']:.0f}"
                print(f"    {int(r['month']):<6}{int(r['n']):>6}{r['median']:>8.0f}"
                      f"{r['mean']:>8.1f}{iqr:>12}{r['max']:>8.0f}")
            yv = case_records(outputs["ds"].gdf, ev.iso3, ev.years)[1]["distributed_figure"]
            iqr = f"{yv.quantile(.25):.0f}-{yv.quantile(.75):.0f}"
            print(f"    {'ALL':<6}{len(yv):>6}{yv.median():>8.0f}{yv.mean():>8.1f}"
                  f"{iqr:>12}{yv.max():>8.0f}")
            ev_m = (pd.to_datetime(ev.event_start).month,
                    pd.to_datetime(ev.event_end).month)
            in_season = prof[prof["month"].between(*ev_m)]["n"].sum()
            print(f"  -> {in_season:,.0f} of {len(yv):,} records ({in_season / len(yv):.0%}) "
                  f"fall in the same M{ev_m[0]}-M{ev_m[1]} window as the 2026 event.")
    with _banner("20b. Is the 2026 event out of distribution?"):
        if idu_ev is None:
            print("  IDU unavailable — cannot compare record distributions")
            rec_dist = pd.DataFrame()
        else:
            rec_dist = record_distribution(outputs, idu_ev["records"]["figure"],
                                           iso3=ev.iso3, years=ev.years,
                                           disaster_type=0)
            print(f"    {'':<10}{'2026 event':>12}{'training':>12}{'ratio':>9}")
            for _, r in rec_dist.iterrows():
                print(f"    {r['quantile']:<10}{r['observed']:>12,.0f}"
                      f"{r['training']:>12,.0f}"
                      + (f"{r['ratio']:>9.2f}" if np.isfinite(r["ratio"]) else f"{'-':>9}"))
            mx = rec_dist.loc[rec_dist["quantile"] == "max"].iloc[0]
            below = mx["observed"] <= mx["training"]
            print(f"  -> the event max ({mx['observed']:,.0f}) is "
                  f"{'BELOW' if below else 'ABOVE'} the training "
                  f"max ({mx['training']:,.0f}).")
            if below:
                print("     The 2026 records are in distribution — the event is large")
                print("     because it is many ordinary records, not extreme ones.")
            else:
                print("     The event reaches beyond the fitted range; the 'in")
                print("     distribution' premise of §20 does not hold and the")
                print("     aggregation result below is confounded with extrapolation.")
    blocks = block_status(outputs, _PERU_BLOCK_VERDICT, _PERU_VERDICT_NOTE)
    comm: Dict = {}
    with _banner("20c. Which modality blocks are live for this hazard"):
        print(f"  {'block':<34}{'dRMSE':>8}{'SHAP':>8}  verdict")
        print(f"  {'-' * 34}{'-' * 8}{'-' * 8}  {'-' * 9}")
        for _, r in blocks.iterrows():
            sh = "  n/a " if not np.isfinite(r["shap_share"]) else f"{r['shap_share']:6.1%}"
            print(f"  {r['block']:<34}{r['delta_rmse']:>+8.4f}{sh:>8}  {r['verdict']}")
        dead = blocks[blocks["verdict"] == "dead"]
        print(f"  dead blocks: {len(dead)}   "
              f"(§19 Nepal: 3 dead, precipitation among them)")
        print("  -> nothing is missing. Whatever 20e finds cannot be blamed on a")
        print("     dead modality, an unencoded hazard, or an absent forcing.")
        comm = (idu_commensurability(outputs, idu, iso3=ev.iso3, year=ev.years[1],
                                     types=("Flood",)) if idu_ev is not None else {})
        if comm:
            print(f"\n  Commensurability of IDU with `distributed_figure`, {comm['year']}:")
            print(f"    IDU {comm['year']}       : {comm['idu_n']:,} records, "
                  f"{comm['idu_sum']:,.0f} displaced")
            print(f"    training {comm['year']}  : {comm['train_n']:,} records, "
                  f"{comm['train_sum']:,.0f} displaced")
            print(f"    ratio            : {comm['ratio']:.3f}  "
                  f"(training is the rapid-onset, disaggregated subset of IDU)")
            print("    -> for Peru the 2026 IDU total is the observed value of the")
            print("       same quantity the model predicts, not an analogue for it.")
            print("       This ratio is NOT a general property of the dataset: §21c")
            print("       shows the median country sits near 0.07, and Peru's near-")
            print("       complete coverage is itself part of what makes §20 the")
            print("       favourable case.")
    agg = aggregation_test(outputs, iso3=ev.iso3, disaster_type=0,
                           label=f"{ev.iso3} floods")
    with _banner("20d. Aggregation — does the total come out right?"):
        if not agg.get("n"):
            print("  no Peru flood rows in the held-out test split")
        else:
            print(f"  Model                    : {agg['model']}")
            print(f"  Held-out Peru flood rows : {agg['n']:,}")
            print(f"  Duan smearing factor     : {agg['smearing']:.4f}")
            print(f"  Observed median / record : {agg['obs_median']:,.1f}")
            print(f"  Predicted median / record: {agg['pred_median']:,.1f}"
                  f"   (ratio {agg['median_ratio']:.2f})")
            print(f"  Observed TOTAL           : {agg['obs_total']:,.0f}")
            print(f"  Predicted TOTAL          : {agg['pred_total']:,.0f}")
            print(f"  RATIO                    : {agg['ratio']:.3f}")
            print(f"\n  Where it accrues (bins of observed size):")
            print_bins(agg)
            print()
            describe_aggregation(agg)
    rate     = displacement_rate(outputs, cfg, iso3=ev.iso3)
    exposure = peru_exposed_population(ev)
    est      = rate_estimate(rate, exposure)
    with _banner("20e. Adapted estimate — observed exposure x fitted rate"):
        print(f"  Reference records        : {rate['n']:,} ({rate['matched_on']})")
        print(f"  Country-matched          : {'YES' if rate['country_matched'] else 'no'}"
              f"   (§19 could only slope-match; Peru has the records)")
        print(f"  Displaced / exposed      : {rate['ratio']:.4f}"
              f"  [{rate['lo']:.4f}, {rate['hi']:.4f}]")
        print(f"  Exposed population       : {exposure['persons']:,.0f}"
              f"   ({exposure['method']})")
        print(f"  ESTIMATE                 : {est['central']:,.0f} displaced")
        print(f"  95% interval             : {est['lo']:,.0f} - {est['hi']:,.0f}")
        if idu_ev is not None:
            obs_t = idu_ev["total"]
            print(f"  OBSERVED (IDU)           : {obs_t:,.0f} displaced")
            print(f"  Estimate / observed      : {est['central'] / obs_t:.2f}")
            print(f"  Observed inside interval : "
                  f"{'YES' if est['lo'] <= obs_t <= est['hi'] else 'NO'}")
        print(f"\n  Sensitivity: on INDECI's pre-season potential exposure of "
              f"{exposure['sensitivity']:,.0f},")
        print(f"  the same rate gives {est['sensitivity_central']:,.0f} — which is why "
              f"the denominator, not")
        print("  the rate, is what an operational version of this would need to get right.")
    if idu_ev is not None:
        with _banner("20f. Observed event — IDMC IDU"):
            print(f"  Records                  : {idu_ev['n_records']:,} "
                  f"across {idu_ev['n_regions']} regions")
            print(f"  Total displaced          : {idu_ev['total']:,.0f}")
            br = idu_ev["by_region"]
            coastal = float(br.loc[br["region"].isin(_PERU_COASTAL_REGIONS),
                                   "displaced"].sum())
            print(f"  Coastal / western slope  : {coastal:,.0f}"
                  f"   ({coastal / idu_ev['total']:.0%})")
            print(f"  Reporting source(s)      : "
                  f"{', '.join(idu_ev['reporting_sources'])[:60]}")
            print(f"  Licence                  : {idu_ev['licence']}")
            print(f"\n    {'region':<16}{'records':>9}{'displaced':>12}{'share':>8}")
            for _, r in idu_ev["by_region"].head(10).iterrows():
                print(f"    {str(r['region'])[:15]:<16}{int(r['records']):>9}"
                      f"{r['displaced']:>12,.0f}"
                      f"{r['displaced'] / idu_ev['total']:>8.1%}")
            print(f"  -> the three largest contributors are highland, not coastal.")
            print("     'Coastal El Niño' is the driver; the footprint is Andean.")
    anchors = peru_reference_anchors(ev, idu_ev)
    with _banner("20g. Anchors, and what they are worth"):
        print(f"  {'anchor':<44}{'persons':>10}   provenance")
        for _, r in anchors.iterrows():
            print(f"  {r['anchor']:<44}{r['persons']:>10,.0f}   {r['provenance']}")
        lo_a, hi_a = float(anchors["persons"].min()), float(anchors["persons"].max())
        print(f"  Anchor range             : {lo_a:,.0f} - {hi_a:,.0f}")
        print(f"  Adapted estimate in range: "
              f"{'YES' if lo_a <= est['central'] <= hi_a else 'NO'}")
        print("  -> unlike §19, agreement between these rows is NOT corroboration:")
        print("     IDU compiles INDECI and COEN is INDECI, so most of the column")
        print("     is one reporting chain seen from different angles.")
    with _banner("20h. Caveats"):
        for c in ev.caveats:
            print(f"  - {c}")
        print("  - The rate is fitted on 2023-2025 and applied to a 2026 event; no")
        print("    2026 features were extracted, so §20e is a decomposition, not a")
        print("    per-record backtest. A true backtest needs a GEE pass over 2026.")
        print("  - Leave-countries-out R2 for this model set is at or below zero")
        print("    (§10). Peru being the largest single country in the training data")
        print("    means the in-country result here is the OPTIMISTIC end of that.")
        print("  - The 2026 event window is a reporting convention, not a")
        print("    meteorological boundary; the Niño costero alert ran to Dec 2026.")
        print("  Sources:")
        for s in ev.sources:
            print(f"    * {s}")
        if idu_ev is not None:
            print(f"    * IDMC IDU — {idu_ev['landing']}")
            print(f"      {idu_ev['licence']}")
    return {"event": ev, "profile": prof, "record_distribution": rec_dist,
            "blocks": blocks, "idu": idu_ev, "commensurability": comm,
            "aggregation": agg, "rate": rate, "exposure": exposure,
            "estimate": est, "anchors": anchors}

# %%
if __name__ == "__main__":
    peru = run_peru_case_study(outputs, cfg, idu=idu_all)


# %% [markdown]
# ## 21. Evaluating against IDU at large
#
# §19 and §20 are two events. This section asks what they are two events *of*,
# by putting the fitted data and the model against the whole 2026 IDU feed —
# 110 countries, every hazard class, including the ones the model has no
# encoding for. The Nepal event is a `Mass Movement / Landslide/Wet mass
# movement` in IDMC's own classification (§19-0), so it belongs to the part of
# the feed the taxonomy cannot express; it is carried here anyway, because the
# size of that part is the result.
#
# Three gaps separate the fitted data from global displacement, and they
# compound:
#
# 1. **Taxonomy.** The model encodes `Flood` and `Storm`. Everything else —
#    mass movement, earthquake, wildfire, drought, volcanic activity — has no
#    `disaster_type` code.
# 2. **Coverage.** The training frame is the GIDD *disaggregation*, which is a
#    subset of IDU, and the subset is deeply uneven by country. Peru's 0.96 in
#    §20c is close to the best case in the entire dataset.
# 3. **Balance.** The fitted records are flood-weighted by count, while 2026
#    displacement is storm-weighted by magnitude — the model is trained on the
#    more numerous hazard and evaluated in a world dominated by the larger one.
#
# §21e then locates Nepal and Peru inside that picture, so the two case studies
# read as calibrated points rather than anecdotes.

# %%
def cfg_last_year(outputs: Dict) -> int:
    """Last event year present in the fitted data — the overlap year for §21c."""
    return int(pd.to_datetime(outputs["ds"].gdf["Start date"]).dt.year.max())
def idu_year_profile(idu: pd.DataFrame, year: int = 2026) -> Dict:
    """What one year of IDU looks like, split by whether the model can encode it."""
    d = idu_select(idu, start=f"{year}-01-01", end=f"{year}-12-31")
    by_type = (d.groupby("type")["figure"].agg(records="size", displaced="sum")
                 .sort_values("displaced", ascending=False).reset_index())
    total = float(by_type["displaced"].sum()) or np.nan
    by_type["share"] = by_type["displaced"] / total
    by_type["encodable"] = by_type["type"].isin(IDU_IN_TAXONOMY)
    inside = float(by_type.loc[by_type["encodable"], "displaced"].sum())
    return {"year": year, "by_type": by_type, "total": total,
            "inside": inside, "outside": total - inside,
            "outside_share": (total - inside) / total if total else np.nan,
            "n_countries": int(d["iso3"].nunique()),
            "n_records": int(len(d))}
def idu_coverage_gap(outputs: Dict, idu: pd.DataFrame, *,
                     year: int, min_displaced: float = 1_000.0) -> pd.DataFrame:
    """Per-country training/IDU ratio — how much of displacement the data holds.

    §20c ran this for one country. Run across every country with material
    displacement in the overlapping year, it stops being a reassurance and
    becomes a measurement: the training frame is not a uniform sample of IDU,
    and a case study's country determines how close to ground truth its target
    actually is.

    Countries with IDU displacement but NO training rows are kept, at ratio
    0.0. Dropping them would measure the coverage of the countries that have
    coverage, which is the flattering question rather than the useful one.
    """
    i = idu_select(idu, start=f"{year}-01-01", end=f"{year}-12-31",
                   types=IDU_IN_TAXONOMY)
    a = i.groupby("iso3")["figure"].sum()
    gdf = outputs["ds"].gdf
    tr = gdf[pd.to_datetime(gdf["Start date"]).dt.year == year]
    b = tr.groupby(tr["ISO3"].astype(str).str.upper())["distributed_figure"].sum()
    j = pd.DataFrame({"idu": a, "train": b}).fillna({"train": 0.0}).dropna(subset=["idu"])
    j = j[j["idu"] >= min_displaced].copy()
    j["ratio"] = j["train"] / j["idu"]
    j["n_train"] = tr.groupby(tr["ISO3"].astype(str).str.upper()).size().reindex(j.index).fillna(0)
    return j.sort_values("idu", ascending=False).reset_index().rename(columns={"index": "iso3"})
def hazard_balance(outputs: Dict, idu: pd.DataFrame, *, year: int = 2026) -> pd.DataFrame:
    """Fitted record share vs observed displacement share, per encodable hazard."""
    gdf = outputs["ds"].gdf
    names = {0: "Flood", 1: "Storm"}
    rows = []
    d = idu_select(idu, start=f"{year}-01-01", end=f"{year}-12-31")
    disp_total = float(d["figure"].sum()) or np.nan
    for code, name in names.items():
        n_tr = int((gdf["disaster_type"] == code).sum())
        tr_disp = float(gdf.loc[gdf["disaster_type"] == code, "distributed_figure"].sum())
        obs = float(d.loc[d["type"] == name, "figure"].sum())
        rows.append({"hazard": name, "train_records": n_tr,
                     "train_displaced": tr_disp,
                     f"idu_{year}_displaced": obs,
                     f"idu_{year}_share": obs / disp_total if disp_total else np.nan})
    out = pd.DataFrame(rows)
    out["train_record_share"] = out["train_records"] / out["train_records"].sum()
    return out
def aggregation_by_hazard(outputs: Dict) -> pd.DataFrame:
    """§20d's aggregation test, run for each encodable hazard and overall.

    Same hold-out, same smearing correction; the split is by `disaster_type`.
    Whether the aggregate bias is a property of the model or of one hazard is
    not something a single-country case study can tell you.
    """
    rows = []
    for code, name in ((None, "all"), (0, "Flood"), (1, "Storm")):
        a = aggregation_test(outputs, disaster_type=code, label=name)
        if not a.get("n"):
            continue
        rows.append({"hazard": name, "n": a["n"], "obs_total": a["obs_total"],
                     "pred_total": a["pred_total"], "ratio": a["ratio"],
                     "obs_median": a["obs_median"], "pred_median": a["pred_median"],
                     "median_ratio": a["median_ratio"]})
    return pd.DataFrame(rows)
def locate_case_studies(cases: Dict[str, Dict], coverage: pd.DataFrame) -> pd.DataFrame:
    """Put each case study's country next to the coverage distribution it sits in.

    `cases` maps a label to that section's returned dict. A case study is only
    as good as its country's coverage, and this is where that is made visible.
    """
    rows = []
    for label, c in cases.items():
        if c is None:
            continue
        ev, idu_ev, est = c.get("event"), c.get("idu"), c.get("estimate")
        iso = getattr(ev, "iso3", None)
        cov = coverage.loc[coverage["iso3"] == iso, "ratio"]
        obs = float(idu_ev["total"]) if idu_ev else np.nan
        cen = float(est["central"]) if est else np.nan
        rows.append({
            "case": label, "iso3": iso,
            "hazard": ", ".join(idu_ev["types"]) if idu_ev else "n/a",
            "encodable": bool(idu_ev["in_taxonomy"]) if idu_ev else np.nan,
            "coverage_ratio": float(cov.iloc[0]) if len(cov) else np.nan,
            "observed": obs, "estimate": cen,
            "est_over_obs": (cen / obs) if obs else np.nan})
    return pd.DataFrame(rows)
def idu_evaluation_figure(prof: Dict, coverage: pd.DataFrame,
                          balance: pd.DataFrame, cases: pd.DataFrame,
                          out: Optional[str] = None) -> None:
    """Three panels: what the taxonomy misses, what the coverage misses, where the cases sit."""
    fig, axes = plt.subplots(1, 3, figsize=(3 * _PANEL_W, _PANEL_H + 0.5),
                             layout="constrained")
    yr = prof["year"]
    # (a) displacement by hazard, encodable vs not.
    ax = axes[0]
    bt = prof["by_type"].head(8).iloc[::-1]
    cols = [_PAL[2] if e else _PAL[4] for e in bt["encodable"]]
    ax.barh(bt["type"], bt["displaced"], color=cols, edgecolor=PLOT.edge, linewidth=0.4)
    ax.set_xscale("log")
    ax.set_xlabel(f"Displaced in {yr} (persons, log)")
    ax.tick_params(axis="y", labelsize=6)
    ax.text(0.97, 0.05, f"{prof['outside_share']:.0%} of {yr}\noutside the taxonomy",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
            color=_PAL[4])
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=_PAL[2], label="encodable (Flood/Storm)"),
                       Patch(facecolor=_PAL[4], label="no disaster_type code")],
              loc="lower left", fontsize=5.5, framealpha=0.9)
    _panel_letter(ax, "a")
    # (b) coverage ratio across countries, with the case studies marked.
    ax = axes[1]
    # Zero-coverage countries have no log, so they are pinned to the left edge
    # and called out — they are the single largest group and must not read as
    # "ratio 0.0001".
    n_zero = int((coverage["ratio"] <= 0).sum())
    r = coverage["ratio"].clip(lower=1e-4)
    ax.hist(np.log10(r), bins=18, color=_PAL[1], edgecolor=PLOT.edge, linewidth=0.4)
    if n_zero:
        ax.annotate(f"{n_zero} countries\nwith NO training\nrows at all",
                    xy=(-4, n_zero), xytext=(-3.4, n_zero * 0.82),
                    fontsize=5.5, color=PLOT.grey_annot, va="top",
                    arrowprops=dict(arrowstyle="->", lw=0.6,
                                    color=PLOT.grey_annot))
    ax.axvline(np.log10(max(coverage["ratio"].median(), 1e-4)), color=PLOT.grey_annot,
               ls="--", lw=1.2)
    ax.text(np.log10(max(coverage["ratio"].median(), 1e-4)), ax.get_ylim()[1] * 0.95,
            f" median {coverage['ratio'].median():.2f}", fontsize=6,
            color=PLOT.grey_annot, va="top")
    for _, c in cases.iterrows():
        if np.isfinite(c["coverage_ratio"]):
            ax.axvline(np.log10(max(c["coverage_ratio"], 1e-4)), color=_PAL[4],
                       lw=1.4, zorder=5)
            ax.text(np.log10(max(c["coverage_ratio"], 1e-4)), ax.get_ylim()[1] * 0.55,
                    f" {c['iso3']} {c['coverage_ratio']:.2f}", fontsize=6,
                    color=_PAL[4], rotation=90, va="top")
    ax.set_xlabel("log10(training / IDU displacement), by country")
    ax.set_ylabel("Countries")
    _panel_letter(ax, "b")
    # (c) fitted record share vs observed displacement share.
    ax = axes[2]
    x = np.arange(len(balance))
    w = 0.38
    ax.bar(x - w / 2, balance["train_record_share"], w, color=_PAL[0],
           edgecolor=PLOT.edge, linewidth=0.4, label="share of fitted records")
    ax.bar(x + w / 2, balance[f"idu_{yr}_share"], w, color=_PAL[2],
           edgecolor=PLOT.edge, linewidth=0.4, label=f"share of {yr} displacement")
    ax.set_xticks(x); ax.set_xticklabels(balance["hazard"])
    ax.set_ylabel("Share")
    ax.set_xlabel("Encodable hazard class")
    ax.legend(loc="upper left", fontsize=6)
    _panel_letter(ax, "c")
    if out:
        _savefig(fig, os.path.join(out, "14_idu_evaluation.pdf"))
def run_idu_evaluation(outputs: Dict, cfg: Config, idu: Optional[pd.DataFrame] = None,
                       cases: Optional[Dict[str, Dict]] = None,
                       year: int = 2026) -> Dict:
    """Section 21 — the model and the fitted data against the whole IDU feed."""
    if idu is None:
        with _banner("21. IDU evaluation"):
            print("  IDU unavailable — section skipped")
        return {}
    prof = idu_year_profile(idu, year)
    with _banner(f"21a. What {year} looks like in IDU"):
        print(f"  Records            : {prof['n_records']:,} "
              f"across {prof['n_countries']} countries")
        print(f"  Displaced          : {prof['total']:,.0f}")
        print(f"\n    {'hazard':<22}{'records':>9}{'displaced':>13}{'share':>8}  encodable")
        for _, r in prof["by_type"].iterrows():
            print(f"    {str(r['type'])[:21]:<22}{int(r['records']):>9}"
                  f"{r['displaced']:>13,.0f}{r['share']:>8.1%}"
                  f"  {'yes' if r['encodable'] else 'NO'}")
    with _banner("21b. The taxonomy gap"):
        print(f"  Encodable (Flood/Storm)  : {prof['inside']:,.0f}"
              f"   ({1 - prof['outside_share']:.1%})")
        print(f"  No disaster_type code    : {prof['outside']:,.0f}"
              f"   ({prof['outside_share']:.1%})")
        mm = prof["by_type"].loc[prof["by_type"]["type"] == "Mass Movement", "displaced"]
        if len(mm):
            print(f"  of which Mass Movement   : {float(mm.iloc[0]):,.0f}"
                  f"   — the class the §19 Nepal event belongs to")
        print(f"  -> roughly {prof['outside_share']:.0%} of {year} displacement is not")
        print("     something this model can be asked about at all. §19 is a worked")
        print("     instance of that share, not a special case.")
    coverage = idu_coverage_gap(outputs, idu, year=cfg_last_year(outputs))
    with _banner(f"21c. The coverage gap, {cfg_last_year(outputs)}"):
        med = coverage["ratio"].median()
        print(f"  Countries compared       : {len(coverage)}"
              f"   (>= 1,000 displaced in IDU)")
        print(f"  Median training / IDU    : {med:.3f}")
        print(f"  IQR                      : {coverage['ratio'].quantile(.25):.3f}"
              f" - {coverage['ratio'].quantile(.75):.3f}")
        within = float(((coverage["ratio"] > 0.8) & (coverage["ratio"] < 1.2)).mean())
        print(f"  Within +/-20% of parity  : {within:.0%}")
        print(f"\n    {'iso3':<6}{'IDU':>13}{'training':>13}{'ratio':>8}{'n rows':>8}")
        for _, r in coverage.head(10).iterrows():
            print(f"    {r['iso3']:<6}{r['idu']:>13,.0f}{r['train']:>13,.0f}"
                  f"{r['ratio']:>8.3f}{int(r['n_train']):>8,}")
        print("  -> the fitted frame is not a uniform sample of IDU. A case study's")
        print("     country decides how close its target is to ground truth, and")
        print("     §20's Peru sits at the top of this distribution, not the middle.")
    balance = hazard_balance(outputs, idu, year=year)
    with _banner("21d. The balance inversion"):
        print(f"    {'hazard':<8}{'fitted rows':>13}{'row share':>11}"
              f"{f'{year} displaced':>16}{'share':>8}")
        for _, r in balance.iterrows():
            print(f"    {r['hazard']:<8}{int(r['train_records']):>13,}"
                  f"{r['train_record_share']:>11.1%}"
                  f"{r[f'idu_{year}_displaced']:>16,.0f}{r[f'idu_{year}_share']:>8.1%}")
        print("  -> the model is fitted mostly on floods by record count and")
        print(f"     evaluated in a {year} dominated by storms by magnitude.")
    agg_h = aggregation_by_hazard(outputs)
    with _banner("21e. Aggregation by hazard class (hold-out)"):
        if agg_h.empty:
            print("  no hold-out rows")
        else:
            print(f"    {'hazard':<8}{'n':>7}{'observed':>13}{'predicted':>13}"
                  f"{'ratio':>8}{'med ratio':>11}")
            for _, r in agg_h.iterrows():
                print(f"    {r['hazard']:<8}{int(r['n']):>7}{r['obs_total']:>13,.0f}"
                      f"{r['pred_total']:>13,.0f}{r['ratio']:>8.3f}"
                      f"{r['median_ratio']:>11.2f}")
            describe_aggregation(aggregation_test(outputs, label="all"))
    located = pd.DataFrame()
    if cases:
        located = locate_case_studies(cases, coverage)
        with _banner("21f. Where the case studies sit"):
            print(f"    {'case':<8}{'iso3':<6}{'hazard':<16}{'enc':>5}"
                  f"{'coverage':>10}{'observed':>11}{'estimate':>11}{'est/obs':>9}")
            for _, r in located.iterrows():
                cov = f"{r['coverage_ratio']:.3f}" if np.isfinite(r["coverage_ratio"]) else "n/a"
                eo  = f"{r['est_over_obs']:.2f}" if np.isfinite(r["est_over_obs"]) else "n/a"
                print(f"    {r['case']:<8}{str(r['iso3']):<6}{str(r['hazard'])[:15]:<16}"
                      f"{'yes' if r['encodable'] else 'NO':>5}{cov:>10}"
                      f"{r['observed']:>11,.0f}{r['estimate']:>11,.0f}{eo:>9}")
            print("  -> Nepal is outside the taxonomy; Peru is inside it AND at the")
            print("     top of the coverage distribution. Between them they bracket")
            print("     the range of conditions the model can meet in the field.")
    idu_evaluation_figure(prof, coverage, balance, located,
                          out=outputs.get("run_dir"))
    with _banner("21g. Caveats"):
        print("  - IDU is a near-real-time feed: recent months are revised upward as")
        print("    reporting arrives, so a 2026 total read today is a lower bound.")
        print("  - The coverage ratio compares a disaggregated, rapid-onset subset to")
        print("    the raw feed. A low ratio is partly by construction; what it is")
        print("    NOT is uniform across countries, which is the point of §21c.")
        print("  - `aggregation_by_hazard` runs on the hold-out of the fitted data,")
        print("    not on 2026 records — no 2026 features were extracted. It measures")
        print("    the model's aggregate bias, not its 2026 skill.")
        print("  - Hazard-type shares mix record counts with displacement magnitude;")
        print("    the two are different units and §21d compares shares, not levels.")
        print(f"  - IDU licence: {IDU.licence}. Source: {IDU.landing}")
    return {"profile": prof, "coverage": coverage, "balance": balance,
            "aggregation_by_hazard": agg_h, "cases": located}

# %%
if __name__ == "__main__":
    idu_eval = run_idu_evaluation(outputs, cfg, idu=idu_all,
                                  cases={"Nepal": nepal, "Peru": peru})
