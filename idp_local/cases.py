"""Section 18: stage cache and shared case-study measures."""

import hashlib
import os
from typing import Callable, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from .config import Config
from .core import _now
from .models import ensemble_test_pred
from .attribution import _MODALITY_BLOCKS, _current_block_labels

__all__ = ["cached_stage", "case_records", "block_status", "displacement_rate", "rate_estimate", "smeared_predictions", "aggregation_test", "record_distribution"]


def _idu_signature(idu: Optional[pd.DataFrame]) -> Optional[list]:
    """Short fingerprint of the IDU table, used in stage cache keys."""
    if idu is None:
        return None
    # Updating the feed changes at least one of row count, newest record and total displaced
    latest = str(idu["created_at"].max()) if "created_at" in idu else None
    return [int(len(idu)), latest, float(pd.to_numeric(idu["figure"], errors="coerce").sum())]


def _code_signature(fn: Optional[Callable]) -> Optional[str]:
    """Hash of a function's source, used in stage cache keys."""
    if fn is None:
        return None
    try:
        import inspect
        return hashlib.sha1(inspect.getsource(fn).encode()).hexdigest()
    except (OSError, TypeError):
        return None


def cached_stage(outputs: Dict, name: str, compute: Callable[[], Dict], *,
                 idu: Optional[pd.DataFrame] = None, deps: Tuple[str, ...] = (),
                 code: Optional[Callable] = None, refresh: bool = False) -> Dict:
    """Run a case-study stage, or reuse <run_dir>/stages/<name>.joblib if inputs and code match."""
    path = os.path.join(outputs["run_dir"], "stages", f"{name}.joblib")
    # A change in the IDU data, in a stage this one depends on, or in the source of the stage
    # function gives a new key, and the stage is recomputed
    key = joblib.hash([_idu_signature(idu), [outputs["stage_meta"][d]["key"] for d in deps],
                       _code_signature(code)])
    blob = None
    if not refresh and os.path.exists(path):
        try:
            blob = joblib.load(path)
        except Exception as exc:
            print(f"  {name}: cache unreadable ({type(exc).__name__}), recomputing")
        if blob is not None and blob.get("key") != key:
            print(f"  {name}: inputs or code changed since the cached result, recomputing")
            blob = None
    notes = outputs["run_notes"]
    if blob is None:
        # Temp file and rename, so an interrupted run never leaves a half-written cache file
        n0 = len(notes)
        result = compute()
        blob = {"key": key, "result": result, "notes": notes[n0:], "computed_at": _now()}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(blob, path + ".tmp")
        os.replace(path + ".tmp", path)
        source = "computed"
    else:
        # Bring back the notes the stage added when it was computed
        notes.extend(n for n in blob.get("notes", []) if n not in notes)
        # Results cached by an older run may use old block labels: rename them
        if isinstance(blob["result"], dict) and isinstance(blob["result"].get("blocks"), pd.DataFrame):
            blob["result"]["blocks"] = _current_block_labels(blob["result"]["blocks"])
        source = "cache"
    outputs["case_studies"][name] = blob["result"]
    outputs["stage_meta"][name] = {"source": source, "computed_at": blob.get("computed_at"),
                                   "idu_signature": _idu_signature(idu), "key": key}
    return blob["result"]


def case_records(frame: pd.DataFrame, iso3: str,
                 years: Tuple[int, int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Records in a year range, and the subset for one country."""
    w = frame[pd.to_datetime(frame["Start date"]).dt.year.between(*years)]
    return w, w[w["ISO3"].astype(str).str.upper() == iso3.upper()]


def block_status(outputs: Dict, verdicts: Dict[str, str], notes: Dict[str, str]) -> pd.DataFrame:
    """Per-block permutation and SHAP share, with a case-specific verdict."""
    res, deltas = outputs["best"], outputs["block_perm"]["deltas"]
    msa = np.abs(res.shap_values).mean(axis=0)
    total = float(msa.sum()) or 1.0
    share = {}
    for blk, feats in _MODALITY_BLOCKS.items():
        idx = [res.feature_names.index(f) for f in feats if f in res.feature_names]
        share[blk] = float(msa[idx].sum() / total) if idx else np.nan
    rows = [{"block": blk, "delta_rmse": float(np.mean(deltas[blk])), "shap_share": share[blk],
             "verdict": v, "note": notes[v]} for blk, v in verdicts.items() if blk in deltas]
    return pd.DataFrame(rows).sort_values("delta_rmse", ascending=False).reset_index(drop=True)


def displacement_rate(outputs: Dict, cfg: Config, *, iso3: Optional[str] = None,
                      slope_matched: bool = False, min_pool: int = 30,
                      n_boot: int = 500) -> Dict:
    """Displaced / exposed ratio over training floods, with a bootstrap CI."""
    df = outputs["split"].df_train
    exposed = pd.to_numeric(df.get("pop_exposed"), errors="coerce")
    disp    = pd.to_numeric(df["distributed_figure"], errors="coerce")
    mask = exposed.notna() & disp.notna() & (exposed > 0)
    if "disaster_type" in df.columns:
        mask &= (pd.to_numeric(df["disaster_type"], errors="coerce") == 0)
    matched_on, slope_thr = "all floods", np.nan
    # The country and slope restrictions apply only if they leave at least min_pool records
    if iso3 is not None:
        cand = mask & (df["ISO3"].astype(str).str.upper() == iso3.upper())
        if int(cand.sum()) >= min_pool:
            mask, matched_on = cand, f"{iso3.upper()} floods"
    # Steepest third of the training records (mountain analogues)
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
        return {"n": 0, "ratio": np.nan, "lo": np.nan, "hi": np.nan, "matched_on": "none",
                "country_matched": False, "slope_matched": False, "slope_threshold": np.nan}
    # Bootstrap over records of the ratio of sums (total displaced / total exposed)
    rng = np.random.default_rng(cfg.random_state)
    boot = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, len(e), len(e))
        se = e[idx].sum()
        boot[k] = d[idx].sum() / se if se > 0 else np.nan
    boot = boot[np.isfinite(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan)
    return {"n": int(len(e)), "ratio": float(d.sum() / e.sum()), "lo": float(lo), "hi": float(hi),
            "matched_on": matched_on,
            "country_matched": iso3 is not None and matched_on.startswith(iso3.upper()),
            "slope_matched": bool(np.isfinite(slope_thr)), "slope_threshold": slope_thr,
            "total_exposed": float(e.sum()), "total_displaced": float(d.sum())}


def rate_estimate(rate: Dict, exposure: Dict) -> Dict:
    """Apply a displacement rate to an exposed population."""
    p = exposure["persons"]
    out = {"exposed": p, "central": p * rate["ratio"],
           "lo": p * rate["lo"], "hi": p * rate["hi"]}
    # Optional second exposure figure (an upper bound), run through the same rate
    if exposure.get("sensitivity") is not None:
        out["sensitivity_central"] = exposure["sensitivity"] * rate["ratio"]
    return out


def smeared_predictions(outputs: Dict) -> Tuple[np.ndarray, np.ndarray, float]:
    """Hold-out predictions in persons with Duan smearing."""
    res, split = outputs["best"], outputs["split"]
    pred_log = ensemble_test_pred(res)
    # Duan smearing factor: mean of exp(residual) on the hold-out set. It corrects the
    # underestimation that comes from back-transforming log predictions
    smear = float(np.mean(np.exp(split.y_test - pred_log)))
    return np.expm1(split.y_test), np.clip(np.exp(pred_log) * smear - 1.0, 0.0, None), smear


def aggregation_test(outputs: Dict, *, iso3: Optional[str] = None,
                     disaster_type: Optional[int] = None, n_bins: int = 5,
                     label: str = "all") -> Dict:
    """Do summed predictions match summed observations for a subset?"""
    obs_all, pred_all, smear = smeared_predictions(outputs)
    df_te = outputs["split"].df_test
    sel = pd.Series(True, index=df_te.index)
    if iso3 is not None:
        sel = sel & (df_te["ISO3"].astype(str).str.upper() == iso3.upper())
    if disaster_type is not None:
        sel = sel & (pd.to_numeric(df_te["disaster_type"], errors="coerce") == disaster_type)
    mask = sel.to_numpy(dtype=bool, copy=True)
    if mask.sum() == 0:
        return {"n": 0, "label": label}
    obs, pred = obs_all[mask], pred_all[mask]
    # The same ratio within size bins of observed displacement (at least 5 records per bin), to see
    # whether totals match for small and large events alike
    nb = int(min(n_bins, max(1, mask.sum() // 5)))
    bins = pd.DataFrame()
    if nb > 1:
        q = pd.qcut(pd.Series(obs).rank(method="first"), nb, labels=False)
        bins = (pd.DataFrame({"obs": obs, "pred": pred, "bin": q}).groupby("bin")
                  .agg(n=("obs", "size"), obs_sum=("obs", "sum"),
                       pred_sum=("pred", "sum"), obs_max=("obs", "max")).reset_index())
        bins["ratio"] = bins["pred_sum"] / bins["obs_sum"].replace(0, np.nan)
    med_o, med_p = float(np.median(obs)), float(np.median(pred))
    return {"n": int(mask.sum()), "label": label, "model": outputs["best"].name,
            "smearing": smear, "obs_total": float(obs.sum()), "pred_total": float(pred.sum()),
            "ratio": float(pred.sum() / obs.sum()) if obs.sum() else np.nan,
            "obs_median": med_o, "pred_median": med_p,
            "median_ratio": (med_p / med_o) if med_o else np.nan, "bins": bins}


def record_distribution(outputs: Dict, observed: pd.Series, *,
                        iso3: str, years: Tuple[int, int],
                        disaster_type: Optional[int] = 0) -> pd.DataFrame:
    """Quantiles of observed vs training records for one country."""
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
