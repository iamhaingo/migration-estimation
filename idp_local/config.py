"""Local folders and run settings (section 2)."""

import os
from dataclasses import dataclass
from typing import Tuple

__all__ = ["DATA_DIR", "OUTPUT_DIR", "Config"]


_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # git_version/
# Input folder (final_data.parquet, ntl_deficit_<hash>.parquet and idu_all.parquet); override it
# with the IDP_DATA_DIR environment variable
DATA_DIR = os.path.abspath(os.environ.get("IDP_DATA_DIR", os.path.join(_REPO, "data")))
# Output folder: each run writes git_version/runs/<YYYYMMDD_HHMMSS>/; override it with
# IDP_OUTPUT_DIR
OUTPUT_DIR = os.path.abspath(os.environ.get("IDP_OUTPUT_DIR", os.path.join(_REPO, "runs")))


@dataclass(frozen=True)
class Config:
    """Every setting of a run. All paths are local; nothing is read from Google Drive."""
    # Local files (sections 2 and 4)
    data_dir:           str = DATA_DIR
    final_data_parquet: str = os.path.join(DATA_DIR, "final_data.parquet")
    idu_parquet:        str = os.path.join(DATA_DIR, "idu_all.parquet")
    output_dir:         str = OUTPUT_DIR
    # Hold-out split and cross-validation (section 8). The bins are quantiles of the target, used
    # to stratify the split; the seed is shared by every random step
    test_size:       float = 0.10
    n_target_bins:   int   = 10
    n_folds:         int   = 10
    random_state:    int   = 12061998
    # Bootstrap resamples of the hold-out set, shuffles per feature block, Optuna trials per model,
    # and the cap on trees for the SHAP refit of the Random Forest (sections 10, 11 and 13)
    n_boot:          int   = 500
    n_perm:          int   = 30
    n_optuna_trials: int   = 100
    shap_rf_trees:   int   = 200
    # Collinearity screen (section 9): Spearman |ρ| above which a pair is flagged, and the VIF at
    # which a feature is dropped
    corr_threshold: float = 0.7
    vif_cutoff:     float = 5.0
    # Model B uses `features`, Model A `features_no_satellite` (sections 9 and 14)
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
    # Night-time-light deficit (sections 4 and 6). These settings name the NTL export file
    # (its hash suffix) and set the quality thresholds applied to it locally.
    ntl_collections: Tuple[str, ...] = ("NASA/VIIRS/002/VNP46A2", "NASA/VIIRS/002/VJ146A2")
    ntl_band:                 str   = "DNB_BRDF_Corrected_NTL"
    ntl_scale_f:              float = 1.0
    ntl_exclude_dates: Tuple[Tuple[str, str, str], ...] = (
        ("NASA/VIIRS/002/VNP46A2", "2024-05-25", "2024-06-06"),
    )
    # NTL windows in days: baseline before onset, acute and persistent after, reference year
    # (`placebo` in the code) one year earlier
    ntl_baseline_days:        int   = 30
    ntl_baseline_gap_days:    int   = 3
    ntl_acute_window_days:    int   = 10
    ntl_persistent_start_day: int   = 30
    ntl_persistent_end_day:   int   = 60
    ntl_placebo_offset_days:  int   = 365
    ntl_min_valid_nights:     int   = 3
    ntl_min_coverage:         float = 0.25
    ntl_min_mean_radiance:    float = 0.5
    show_figure_titles: bool = True
