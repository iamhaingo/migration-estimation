"""Sections 14 and 16: run_pipeline / load_outputs, plus the run_models and run_case_studies entry points."""

import dataclasses
import datetime
import glob
import os
from typing import Dict, Optional

import joblib

from .config import Config
from .core import ModelResults, _note, _now, _pin_global_seeds
from .inputs import build_dataset, check_local_inputs
from .splits import drop_correlated_features, split_data
from .models import _FAMILIES, compute_bootstrap_distributions, evaluate_iso3_cv, select_best_model
from .attribution import _current_block_labels, compute_block_permutation, ensure_shap
from .figures import run_plot_pipeline
from .idu_feed import fetch_idu
from .cases import cached_stage
from .nepal import run_nepal_case_study
from .peru import run_peru_case_study
from .idu_eval import run_idu_evaluation

__all__ = ["run_pipeline", "load_outputs", "run_models", "run_case_studies"]


# Keys every saved run (outputs.pkl) must contain; load_outputs() and the report bundle check them
_RUN_RECORDS = ("config", "run", "run_dir", "ds", "split", "models", "sat_features",
                "ns_features", "collinearity", "boot", "boot_meta", "iso3_cv", "best_tag",
                "selection", "block_perm", "run_notes")


def run_pipeline(cfg: Config) -> Dict:
    """Build the dataset, train all models, evaluate, attribute; save outputs.pkl."""
    started, notes = _now(), []
    _pin_global_seeds(cfg.random_state)
    run_dir = os.path.join(cfg.output_dir, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    ds, cached = build_dataset(cfg, notes)
    split = split_data(ds, cfg)
    # The baseline (no-satellite) set is the subset that survives the collinearity filter
    sat_features, collinearity = drop_correlated_features(
        split.df_train, list(cfg.features), cfg.corr_threshold, cfg.vif_cutoff)
    ns_features = [f for f in sat_features if f in cfg.features_no_satellite]
    models: Dict[str, ModelResults] = {}
    for fam, (label, trainer) in _FAMILIES.items():
        models[fam] = trainer(split, cfg, sat_features, label)
        models[f"{fam}_ns"] = trainer(split, cfg, ns_features, f"{label} (no satellite)")
    boot, boot_meta = compute_bootstrap_distributions(models, split, cfg)
    iso3_cv = evaluate_iso3_cv(models, split)
    best_tag, selection = select_best_model(models, split)
    ensure_shap(models[best_tag], split, cfg, notes)
    block_perm = compute_block_permutation(models[best_tag], split, cfg)
    outputs = {
        "config": dataclasses.asdict(cfg), "run_dir": run_dir,
        "run": {"started": started, "finished": _now(), "final_data_cached": cached},
        "ds": ds, "split": split, "models": models, "best_tag": best_tag,
        "best": models[best_tag], "selection": selection,
        "sat_features": sat_features, "ns_features": ns_features,
        "collinearity": collinearity, "boot": boot, "boot_meta": boot_meta,
        "iso3_cv": iso3_cv, "block_perm": block_perm,
        "run_notes": notes, "case_studies": {}, "stage_meta": {}}
    # Save everything, so that RECOMPUTE = False can reload this run without retraining
    joblib.dump(outputs, os.path.join(run_dir, "outputs.pkl"))
    outputs["outputs_source"] = "computed by run_pipeline() in this session"
    print(f"Saved {os.path.join(run_dir, 'outputs.pkl')}")
    return outputs


def load_outputs(cfg: Config, run_dir: Optional[str] = None) -> Dict:
    """Reload outputs.pkl from a run folder (default: the newest under cfg.output_dir)."""
    if run_dir is None:
        # Run folders are named by timestamp, so the last one in sorted order is the newest
        found = sorted(glob.glob(os.path.join(cfg.output_dir, "*", "outputs.pkl")))
        if not found:
            raise FileNotFoundError(f"No outputs.pkl under {cfg.output_dir}")
        path = found[-1]
    else:
        path = os.path.join(run_dir, "outputs.pkl")
    outputs = joblib.load(path)
    missing = [k for k in _RUN_RECORDS if k not in outputs]
    if missing:
        raise ValueError(f"{path} predates the run records {missing}; re-run run_pipeline().")
    # Older runs may use old block labels and lack the case-study containers
    outputs["block_perm"]["deltas"] = _current_block_labels(outputs["block_perm"]["deltas"])
    outputs.setdefault("case_studies", {})
    outputs.setdefault("stage_meta", {})
    outputs["outputs_source"] = f"outputs.pkl reloaded from {path}"
    print(f"Loaded {path}")
    return outputs


def run_models(cfg: Config, recompute: bool = True) -> Dict:
    """Check the inputs, train (or reload the newest run), and draw figures 01–11."""
    # The feature files are only required when retraining; reloading a run just needs its
    # outputs.pkl
    check_local_inputs(cfg, need_features=recompute)
    outputs = run_pipeline(cfg) if recompute else load_outputs(cfg)
    run_plot_pipeline(outputs, cfg)
    return outputs


def run_case_studies(outputs: Dict, cfg: Config) -> Dict[str, Dict]:
    """Nepal, Peru and the IDU evaluation (figures 12–14), cached in <run_dir>/stages/."""
    # The observed displacement (IDU feed) is optional: without it the case studies rely on
    # published figures only
    idu = fetch_idu(cfg)
    if idu is None:
        _note(outputs["run_notes"], "warn", "idu",
              "IDU feed unavailable; the case studies use published figures only")
    nepal = cached_stage(outputs, "nepal",
                         lambda: run_nepal_case_study(outputs, cfg, idu=idu),
                         idu=idu, code=run_nepal_case_study)
    peru = cached_stage(outputs, "peru",
                        lambda: run_peru_case_study(outputs, cfg, idu=idu),
                        idu=idu, code=run_peru_case_study)
    idu_eval = cached_stage(outputs, "idu_eval",
                            lambda: run_idu_evaluation(outputs, idu,
                                                       cases={"Nepal": nepal, "Peru": peru}),
                            idu=idu, deps=("nepal", "peru"), code=run_idu_evaluation)
    return {"nepal": nepal, "peru": peru, "idu_eval": idu_eval}
