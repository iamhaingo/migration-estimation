"""Sections 4–7: from local files to the modelling table (final_data.parquet + NTL deficit)."""

import glob
import hashlib
import json
import os
from typing import List, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import Config
from .core import RawDataset, _note

__all__ = ["ntl_export_path", "local_inputs", "check_local_inputs", "load_event_features", "NTL_EXPORT_COLUMNS", "ntl_deficit_from_export", "read_ntl_export", "attach_ntl_deficit", "build_dataset"]


# Version of the NTL export format. It is part of the file-name hash below, so it must stay equal to
# the value in the Colab notebook that wrote the export
_NTL_EXPORT_VERSION = 1


def _ntl_deficit_prefix(cfg: Config) -> str:
    """File-name stem of the NTL export: a hash of the settings that shaped it."""
    keys = ("ntl_collections", "ntl_band", "ntl_scale_f", "ntl_exclude_dates",
            "ntl_baseline_days", "ntl_baseline_gap_days", "ntl_acute_window_days",
            "ntl_persistent_start_day", "ntl_persistent_end_day",
            "ntl_placebo_offset_days", "ntl_min_valid_nights")
    # Changing any of these settings points to a different file, so an export made with other
    # settings is never read by mistake
    blob = json.dumps([_NTL_EXPORT_VERSION] + [getattr(cfg, k) for k in keys], default=list)
    return f"ntl_deficit_{hashlib.sha1(blob.encode()).hexdigest()[:8]}"


def ntl_export_path(cfg: Config) -> str:
    """Local path of the night-time-light export that matches the NTL settings in `cfg`."""
    return os.path.join(cfg.data_dir, f"{_ntl_deficit_prefix(cfg)}.parquet")


def _require_file(path: str, what: str) -> str:
    """Return `path`, or raise an error that names the file to copy and where to put it."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{what} not found at {path}. Copy {os.path.basename(path)} from "
            f"MyDrive/parquet/ (written by the Colab notebook) into {os.path.dirname(path)}.")
    return path


def local_inputs(cfg: Config) -> pd.DataFrame:
    """One row per input file: what it holds, whether a run needs it, and whether it is there."""
    # (key, path, required to retrain, contents). The IDU feed is optional: only the case studies
    # use it
    files = (
        ("final_data_parquet", cfg.final_data_parquet, True,
         "event features, IMR/HDI, RWI and target"),
        ("ntl_export", ntl_export_path(cfg), True,
         "night-time-light export (name set by the NTL settings)"),
        ("idu_parquet", cfg.idu_parquet, False,
         "IDMC IDU feed for sections 17–21"),
    )
    rows = []
    for key, path, required, holds in files:
        found = os.path.exists(path)
        rows.append({"input": key, "file": os.path.basename(path), "required": required,
                     "found": found,
                     "MB": round(os.path.getsize(path) / 2**20, 1) if found else None,
                     "holds": holds})
    return pd.DataFrame(rows)


def check_local_inputs(cfg: Config, *, need_features: bool = True) -> pd.DataFrame:
    """Print the input table; raise if a file needed to retrain the models is missing."""
    table = local_inputs(cfg)
    print(f"Inputs in {cfg.data_dir}")
    print(table.to_string(index=False))
    missing = table[table["required"] & ~table["found"]]
    if need_features and len(missing):
        # If other NTL exports are present, the NTL settings in Config probably differ from those
        # used in Colab: name the file these settings expect
        present = sorted(os.path.basename(p) for p in
                         glob.glob(os.path.join(cfg.data_dir, "ntl_deficit_*.parquet")))
        hint = (f" NTL exports present: {present}; the NTL settings in Config expect "
                f"{os.path.basename(ntl_export_path(cfg))}." if present else "")
        raise FileNotFoundError(
            f"Missing in {cfg.data_dir}: {', '.join(missing['file'])}. Copy "
            f"{'it' if len(missing) == 1 else 'them'} from MyDrive/parquet/ "
            "(written by the Colab notebook)." + hint)
    if not table.loc[table["input"] == "idu_parquet", "found"].item():
        print("  ! idu_all.parquet not found: sections 17–21 use published figures only")
    return table


_FINAL_DATA_COLUMNS: Tuple[str, ...] = (
    "aoi_id", "event_id", "ISO3", "Start date", "End date", "disaster_type",
    "distributed_figure", "target", "geometry",
)


def load_event_features(cfg: Config) -> RawDataset:
    """Read final_data.parquet: one row per record, every feature except the NTL deficit."""
    path = _require_file(cfg.final_data_parquet, "The feature table")
    gdf = gpd.read_parquet(path)
    # The NTL deficit features are not expected in this file: they are computed locally from the NTL
    # export
    expected = list(_FINAL_DATA_COLUMNS) + [f for f in cfg.features if not f.startswith("ntl_")]
    missing = [c for c in expected if c not in gdf.columns]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}; copy the final_data.parquet "
                         "written by the current Colab notebook.")
    return RawDataset(gdf=gdf)


# Column names of the NTL export: event/reference year (`placebo`) × window × statistic. The
# statistics are population-weighted sums: baseline light, light lost, population on valid pixels,
# and clean nights
_NTL_WINDOWS = ("acute", "persistent")
_NTL_PERIODS = (("", "event"), ("plc_", "placebo"))
_NTL_STATS   = ("light", "change", "popvalid", "nights")
NTL_EXPORT_COLUMNS = ["aoi_id", "pop_total"] + [
    f"{p}{w}_{s}" for p, _ in _NTL_PERIODS for w in _NTL_WINDOWS for s in _NTL_STATS]


def ntl_deficit_from_export(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Turn the raw NTL sums into coverage, nights and deficit columns."""
    num = lambda c: pd.to_numeric(raw[c], errors="coerce").to_numpy(float)
    out = pd.DataFrame({"aoi_id": raw["aoi_id"].astype(str).to_numpy()})
    pop = num("pop_total")
    for window in _NTL_WINDOWS:
        deficit = {}
        for prefix, period in _NTL_PERIODS:
            light, change, pv, nights = (num(f"{prefix}{window}_{s}") for s in _NTL_STATS)
            with np.errstate(divide="ignore", invalid="ignore"):
                # Coverage = share of the population with valid pixels. The deficit needs enough
                # coverage and enough baseline light
                cov       = np.where(pop > 0, pv / pop, np.nan)
                mean_base = np.where(pv > 0, light / pv, np.nan)
                ok = ((light > 0) & (cov >= cfg.ntl_min_coverage)
                      & (mean_base >= cfg.ntl_min_mean_radiance))
                deficit[period] = np.where(ok, change / light, np.nan)
                out[f"ntl_{period}_nights_{window}"] = np.where(pv > 0, nights / pv, np.nan)
            out[f"ntl_{period}_coverage_{window}"] = cov
            out[f"ntl_{period}_deficit_{window}"]  = deficit[period]
        # Subtracting the reference-year deficit removes seasonal changes
        out[f"ntl_deficit_{window}"] = deficit["event"] - deficit["placebo"]
    return out


def _ntl_placebo_overlap(gdf: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Flag records whose placebo window overlaps another record at the same place."""
    off   = cfg.ntl_placebo_offset_days
    start = pd.to_datetime(gdf["Start date"]).to_numpy("datetime64[D]")
    # Start and end of the whole reference period (baseline to persistent window, one year back)
    lo = start - np.timedelta64(off + cfg.ntl_baseline_gap_days + cfg.ntl_baseline_days, "D")
    hi = start - np.timedelta64(off - cfg.ntl_persistent_end_day, "D")
    loc = np.array([g.wkb_hex for g in gdf.geometry])
    hit = np.zeros(len(gdf), bool)
    for idx in pd.Series(np.arange(len(gdf))).groupby(loc).groups.values():
        idx = np.asarray(idx)
        if len(idx) < 2:
            continue
        s = start[idx]
        # inside[i, j] is True when event j starts within the reference period of event i
        inside = (s[None, :] >= lo[idx][:, None]) & (s[None, :] < hi[idx][:, None])
        hit[idx] = inside.any(axis=1)
    return hit


def read_ntl_export(cfg: Config, aoi_ids: pd.Series) -> pd.DataFrame:
    """Read the NTL export and check that it has a row for every AOI in the dataset."""
    path = _require_file(ntl_export_path(cfg), "The night-time-light export")
    raw = pd.read_parquet(path)
    raw["aoi_id"] = raw["aoi_id"].astype(str)
    absent = [c for c in NTL_EXPORT_COLUMNS if c not in raw.columns]
    if absent:
        raise ValueError(f"{path} lacks the columns {absent}")
    missing = set(aoi_ids.astype(str)) - set(raw["aoi_id"])
    if missing:
        raise ValueError(
            f"{path} has no row for {len(missing):,} of {aoi_ids.nunique():,} AOIs "
            f"(e.g. {sorted(missing)[:3]}). final_data.parquet and the NTL export must "
            "come from the same MyDrive/parquet/ folder; copy both again.")
    return raw


def attach_ntl_deficit(ds: RawDataset, cfg: Config) -> RawDataset:
    """Add the light deficit (event minus placebo year) for days 0–10 and 30–60."""
    gdf = ds.gdf.drop(columns=[c for c in ds.gdf.columns if str(c).startswith("ntl_")])
    raw = read_ntl_export(cfg, gdf["aoi_id"])
    feats = ntl_deficit_from_export(raw, cfg)
    gdf = gdf.merge(feats, on="aoi_id", how="left", validate="one_to_one")
    # A reference year that overlaps another event is unreliable, so set the deficit to missing
    overlap = _ntl_placebo_overlap(gdf, cfg)
    for window in _NTL_WINDOWS:
        gdf.loc[overlap, [f"ntl_placebo_deficit_{window}", f"ntl_deficit_{window}"]] = np.nan
    return RawDataset(gdf=gdf)


def build_dataset(cfg: Config, notes: List[dict]) -> Tuple[RawDataset, bool]:
    """Modelling table = final_data.parquet + NTL deficit. The flag is True: features came cached."""
    # The Earth Engine features, IMR/HDI and RWI were already merged into final_data.parquet by the
    # Colab notebook; only the NTL deficit is computed here
    ds = load_event_features(cfg)
    _note(notes, "info", "data", f"features loaded from {cfg.final_data_parquet} (local run)")
    return attach_ntl_deficit(ds, cfg), True
