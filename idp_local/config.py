"""Local folders (§2a) and run settings (§2b)."""

import os
from dataclasses import dataclass
from typing import Tuple

__all__ = ["DATA_DIR", "OUTPUT_DIR", "Config"]


_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # git_version/
# final_data.parquet, ntl_deficit_<hash>.parquet and idu_all.parquet
DATA_DIR = os.path.abspath(os.environ.get("IDP_DATA_DIR", os.path.join(_REPO, "data")))
# each run writes git_version/runs/<YYYYMMDD_HHMMSS>/
OUTPUT_DIR = os.path.abspath(os.environ.get("IDP_OUTPUT_DIR", os.path.join(_REPO, "runs")))


@dataclass(frozen=True)
class Config:
    """Every setting of a run. All paths are local; nothing is read from Google Drive."""
    # Local files (§2a, §4)
    data_dir:           str = DATA_DIR
    final_data_parquet: str = os.path.join(DATA_DIR, "final_data.parquet")
    idu_parquet:        str = os.path.join(DATA_DIR, "idu_all.parquet")
    output_dir:         str = OUTPUT_DIR
    # Hold-out split and cross-validation (§8)
    test_size:       float = 0.10
    n_target_bins:   int   = 10
    n_folds:         int   = 10
    random_state:    int   = 12061998
    # Uncertainty, attribution and tuning (§10, §11, §13)
    n_boot:          int   = 500
    n_perm:          int   = 30
    n_optuna_trials: int   = 100
    shap_rf_trees:   int   = 200
    # Collinearity screen (§9)
    corr_threshold: float = 0.7
    vif_cutoff:     float = 5.0
    # Candidate features: Model B uses `features`, Model A `features_no_satellite` (§9, §14)
    features: Tuple[str, ...] = (
        "flood_area_km2", "pop_exposed",
        "ntl_deficit_acute", "ntl_deficit_persistent", "disaster_type",
        "infant_mortality_rate", "hdi",
        "peak_precip_event", "accum_precip_event", "antecedent_precip_30d",
        "peak_wind_event",
        "mean_slope_deg", "mean_twi", "built_surface_m2",
        "rwi_mean", "rwi_std",
    )
    features_no_satellite: Tuple[str, ...] = (
        "disaster_type", "infant_mortality_rate", "hdi", "rwi_mean", "rwi_std",
    )
    # Night-time-light deficit (§4, §6). These settings name the NTL export file
    # (its hash suffix) and set the quality thresholds applied to it locally.
    ntl_collections: Tuple[str, ...] = ("NASA/VIIRS/002/VNP46A2", "NASA/VIIRS/002/VJ146A2")
    ntl_band:                 str   = "DNB_BRDF_Corrected_NTL"
    ntl_scale_f:              float = 1.0
    ntl_exclude_dates: Tuple[Tuple[str, str, str], ...] = (
        ("NASA/VIIRS/002/VNP46A2", "2024-05-25", "2024-06-06"),
    )
    ntl_baseline_days:        int   = 30
    ntl_baseline_gap_days:    int   = 3
    ntl_acute_window_days:    int   = 10
    ntl_persistent_start_day: int   = 30
    ntl_persistent_end_day:   int   = 60
    ntl_placebo_offset_days:  int   = 365
    ntl_min_valid_nights:     int   = 3
    ntl_min_coverage:         float = 0.25
    ntl_min_mean_radiance:    float = 0.5
    # Figures (§15)
    show_figure_titles: bool = True
