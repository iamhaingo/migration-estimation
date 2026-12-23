"""Section 19: case study, Nepal, 26 August 2026 (figure 12)."""

import json
import os
import shutil
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import Config, DATA_DIR
from .core import _note
from .figures import PLOT, _PAL, _PANEL_H, _PANEL_W, _panel_letter, _plot_dir, _savefig
from .idu_feed import idu_event
from .cases import block_status, case_records, displacement_rate, rate_estimate, smeared_predictions

__all__ = ["NepalCaseStudy", "NEPAL_2026", "NepalHDX", "HDX_NEPAL", "load_hdx_nepal", "nepal_damage_estimate", "nepal_naive_prediction", "nepal_reference_anchors", "nepal_exposed_population", "nepal_profile_figure", "run_nepal_case_study"]


@dataclass(frozen=True)
class NepalCaseStudy:
    """Published facts about the Nepal 26 August 2026 event."""
    event_date:        str  = "2026-08-26"
    event_end:         str  = "2026-09-30"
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
        "IDMC: Internal Displacement Updates (IDU), external API, accessed 2026-09-14",
        "USGS Landslide Hazards Program: 2026 Nepal Debris Avalanche and Flash Flood",
        "Wikipedia: 2026 Nepal-Tibet floods (NDRRMA figures, accessed 2026-09-14)",
        "UNFPA: Situation Report on the Nepal flood, 28 Aug - 3 Sep 2026",
        "WHO Nepal: 2026 Rasuwa flash floods",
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
    """Public HOT/HDX flood-extent and damage layers for Nepal 2026, downloaded once into data_dir."""
    dataset:     str = "hot_flood_npl"
    landing:     str = "https://data.humdata.org/dataset/hot_flood_npl"
    licence:     str = "ODC-ODbL (OpenStreetMap contributors, Overture Maps)"
    extent_url:  str = ("https://production-raw-data-api.s3.amazonaws.com/ISO3/NPL/"
                        "combined/hot_flood_npl_flood_extent.geojson")
    damage_url:  str = ("https://production-raw-data-api.s3.amazonaws.com/ISO3/NPL/"
                        "destroyed_features/hot_flood_npl_destroyed_features_osm.geojson")
    cache_dir:   str = os.path.join(DATA_DIR, "hdx_cache")
    def resolved_cache_dir(self) -> str:
        return self.cache_dir


HDX_NEPAL = NepalHDX()


def _hdx_fetch(url: str, path: str, timeout: int = 180) -> Optional[str]:
    """Download a file once; reuse it if it is already on disk."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # Download to a .part file and rename it at the end, so a failed download is never mistaken for
    # a complete file
    tmp = path + ".part"
    try:
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "idp-pipeline"})
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as fh:
            shutil.copyfileobj(r, fh)
        os.replace(tmp, path)
        return path
    except Exception as exc:
        print(f"  ! HDX fetch failed ({type(exc).__name__}): {url}")
        if os.path.exists(tmp):
            os.remove(tmp)
        return None


def load_hdx_nepal(hdx: Optional[NepalHDX] = None,
                   ev: Optional[NepalCaseStudy] = None) -> Optional[Dict]:
    """Observed flood extent and building damage from the HDX layers."""
    hdx = hdx if hdx is not None else HDX_NEPAL
    ev  = ev  if ev  is not None else NEPAL_2026
    cache = hdx.resolved_cache_dir()
    ex_p = _hdx_fetch(hdx.extent_url, os.path.join(cache, "flood_extent.geojson"))
    dm_p = _hdx_fetch(hdx.damage_url, os.path.join(cache, "destroyed_features.geojson"))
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
    # Share of the officially destroyed houses that volunteers have mapped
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
    """Displacement implied by destroyed buildings, scaled for mapping gaps."""
    tab = hdx_data["buildings"].copy()
    # Scale-up factor for mapping gaps: official destroyed houses / mapped destroyed buildings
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
        # Scaled to the official total, so not independent of it
        "circular": True,
    }


# Which data-source blocks still carry signal for this event (a debris flow after a glacier
# collapse, with no rain or wind)
_NEPAL_BLOCK_VERDICT: Dict[str, str] = {
    "Socioeconomic (IMR, RWI)":         "intact",
    "Terrain (TWI, built-up)":          "intact",
    "NTL (light deficit)":              "partial",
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
    """What the model predicts for a typical Nepal record with the dead features zeroed."""
    res, split = outputs["best"], outputs["split"]
    _, npl = case_records(split.df_train, NEPAL_2026.iso3, NEPAL_2026.years)
    # A "typical" record: the median of each feature over Nepal's training records (all training
    # records if Nepal has none)
    basis = npl if len(npl) else split.df_train
    vec = basis[res.feature_names].median(numeric_only=True).reindex(res.feature_names)
    # No rain and no wind in this event: set those features to zero
    for f in _NEPAL_DEAD_FEATURES:
        if f in vec.index:
            vec[f] = 0.0
    for f, v in (overrides or {}).items():
        if f in vec.index:
            vec[f] = float(v)
    X = res.scaler.transform(vec.to_numpy(float).reshape(1, -1))
    pred_log = float(np.mean([m.predict(X) for m in res.fitted_models]))
    _, _, smear = smeared_predictions(outputs)
    y = npl["distributed_figure"]
    return {"model": res.name, "n_nepal_rows": len(npl), "pred_log": pred_log,
            "smearing": smear, "persons": max(float(np.exp(pred_log) * smear - 1.0), 0.0),
            "nepal_median_observed": float(y.median()) if len(npl) else np.nan,
            "nepal_max_observed": float(y.max()) if len(npl) else np.nan}


def nepal_reference_anchors(ev: NepalCaseStudy = NEPAL_2026,
                            damage: Optional[Dict] = None,
                            idu_ev: Optional[Dict] = None) -> pd.DataFrame:
    """Independent displacement anchors for Nepal (shelters, houses, IDU)."""
    rows = []
    if idu_ev is not None:
        rows.append({"anchor": "IDU recommended figure",
                     "persons": float(idu_ev["total"]),
                     "role": "IDMC's own figure, same measure as the model target",
                     "basis": f"{idu_ev['n_records']} records, "
                              f"{', '.join(idu_ev['subtypes'])}"})
    # Anchors from official counts: people in holding centres (floor), destroyed houses (central)
    # and households needing shelter (upper); the last two are multiplied by the household size
    rows += [
        {"anchor": "In formal holding centres",
         "persons": float(ev.persons_in_holding_centres),
         "role": "hard floor, excludes host-family and self-settled",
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
    # Mapped destroyed buildings, unscaled: another floor, since volunteer mapping is partial
    if damage is not None:
        rows.insert(1, {
            "anchor": "OSM destroyed buildings (mapped)",
            "persons": damage["unscaled_total"],
            "role": "floor; volunteer mapping is partial",
            "basis": f"HDX hot_flood_npl, unscaled x {ev.mean_household_size}"})
    return pd.DataFrame(rows)


def nepal_exposed_population(ev: NepalCaseStudy = NEPAL_2026) -> Dict:
    """Affected population inferred from the UNFPA figure."""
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
    """Figure 12: Nepal training records vs the 2026 event; returns the yearly table."""
    ev = ev if ev is not None else NEPAL_2026
    df, npl = case_records(outputs["ds"].gdf, ev.iso3, ev.years)
    npl = npl.copy()
    if npl.empty:
        print(f"  ! no Nepal rows in {ev.years[0]}-{ev.years[1]}, figure skipped")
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
    ax = axes[1]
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
    ax.legend(loc="upper right")
    _panel_letter(ax, "b")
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
    # Observed 2026 value: the IDU total if available, otherwise the count in holding centres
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


def run_nepal_case_study(outputs: Dict, cfg: Config, ev: Optional[NepalCaseStudy] = None,
                         hdx: Optional[NepalHDX] = None,
                         idu: Optional[pd.DataFrame] = None) -> Dict:
    """All Nepal case-study results in one dict."""
    ev = ev if ev is not None else NEPAL_2026
    notes = outputs["run_notes"]
    idu_ev = (idu_event(idu, iso3=ev.iso3, start=ev.event_date, end=ev.event_end,
                        label="Nepal 2026") if idu is not None else None)
    if idu is not None and idu_ev is None:
        _note(notes, "warn", "nepal", "no IDU records in the event window")
    hdx_data = load_hdx_nepal(hdx=hdx, ev=ev)
    if hdx_data is None:
        _note(notes, "warn", "nepal", "HDX hot_flood_npl layers unavailable: no observed "
              "extent or damage")
    damage = nepal_damage_estimate(hdx_data, ev) if hdx_data is not None else None
    # Used for a second model prediction, with the observed flood extent in place of the training
    # median
    observed_extent = ({"flood_area_km2": hdx_data["flood_area_km2"]}
                       if hdx_data is not None else None)
    # Rate from training floods on steep terrain, applied to the affected population
    rate, exposure = displacement_rate(outputs, cfg, slope_matched=True), nepal_exposed_population(ev)
    return {
        "event": ev, "idu": idu_ev, "hdx": hdx_data, "damage": damage,
        "profile": nepal_profile_figure(outputs, out=_plot_dir(outputs), ev=ev, idu_ev=idu_ev),
        "blocks": block_status(outputs, _NEPAL_BLOCK_VERDICT, _NEPAL_VERDICT_NOTE),
        "naive": nepal_naive_prediction(outputs, cfg),
        "naive_observed": (nepal_naive_prediction(outputs, cfg, overrides=observed_extent)
                           if observed_extent else None),
        "rate": rate, "exposure": exposure, "estimate": rate_estimate(rate, exposure),
        "anchors": nepal_reference_anchors(ev, damage, idu_ev)}
