"""Section 20: case study, Peru, 18 February – 31 March 2026 (figure 13)."""

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import Config
from .core import _note
from .figures import PLOT, _PAL, _PANEL_H, _PANEL_W, _panel_letter, _plot_dir, _savefig
from .idu_feed import idu_commensurability, idu_event
from .cases import aggregation_test, block_status, case_records, displacement_rate, rate_estimate, record_distribution

__all__ = ["PeruCaseStudy", "PERU_2026", "peru_exposed_population", "peru_reference_anchors", "peru_profile_figure", "run_peru_case_study"]


@dataclass(frozen=True)
class PeruCaseStudy:
    """Published facts about the Peru 2026 coastal El Niño floods."""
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
    # Reported impact figures (COEN/INDECI, cut-off 14 March)
    deaths:                int = 64
    missing:               int = 2
    damnificados:          int = 16_095
    houses_destroyed:      int = 1_017
    houses_uninhabitable:  int = 6_269
    houses_damaged:        int = 74_087
    people_affected:       int = 115_665
    families_affected:     int = 11_181
    indeci_exposed_potential: int = 1_248_412
    # Household size used to convert houses into persons (INEI, ENAHO 2021), and the share of
    # districts under a state of emergency
    mean_household_size: float = 3.4
    districts_in_emergency_share: float = 0.50
    sources: Tuple[str, ...] = (
        "IDMC: Internal Displacement Updates (IDU), external API, accessed 2026-09-14",
        "COEN / INDECI national consolidated figures, cut-off 14 Mar 2026 "
        "(via La República, 2026-03-10/14)",
        "ACT Alliance, ACT Alert: Peru Floods 2026",
        "ReliefWeb, Peru: Floods and Landslides, Feb 2026 (FL-2026-000038)",
        "Wikipedia (es): El Niño costero de 2026, accessed 2026-09-14",
        "INEI: ENAHO 2021, average household size 3.4",
        "PCM: state of emergency declared 25 Feb 2026",
    )
    caveats: Tuple[str, ...] = (
        "IDU compiles these records FROM INDECI. The COEN and ACT figures are "
        "therefore not independent of the IDU target; they are different cuts "
        "of one reporting chain, unlike the Nepal UNFPA / WHO / NDRRMA anchors.",
        "mean_household_size is the 2021 national mean; the affected highland "
        "and northern districts run larger, so person-scale anchors built on "
        "it are conservative.",
        "'Coastal El Niño' names the driver, not the footprint: `coastal_share` "
        "is the share of IDU displacement in coastal or western-slope regions.",
        "COEN figures were still moving when accessed; the 14 Mar cut-off is "
        "used throughout so the housing and casualty rows are mutually "
        "consistent.",
        "people_affected and families_affected imply 10.3 persons per family, "
        "which is not a household size; the two ACT figures use different "
        "denominators and are not divided by one another anywhere here.",
    )


PERU_2026 = PeruCaseStudy()
# Regions counted as coastal or western-slope (Áncash is listed with and without its accent, to
# match either spelling)
_PERU_COASTAL_REGIONS: Tuple[str, ...] = (
    "Tumbes", "Piura", "Lambayeque", "La Libertad", "Ancash", "Áncash",
    "Lima", "Ica", "Arequipa", "Moquegua", "Tacna", "Cajamarca",
)
_PERU_BLOCK_VERDICT: Dict[str, str] = {
    "Precipitation (IMERG)":            "primary",
    "SAR (flood extent, exposed pop.)": "live",
    "Socioeconomic (IMR, RWI)":         "live",
    "Terrain (TWI, built-up)":          "live",
    "NTL (light deficit)":              "live",
    "Hazard type":                      "live",
    "Wind (ERA5-Land)":                 "marginal",
}
_PERU_VERDICT_NOTE: Dict[str, str] = {
    "primary":  "the forcing itself: rainfall drove this event",
    "live":     "signal present and in-distribution",
    "marginal": "computable and in-scope, but rain- not wind-driven",
}


def peru_exposed_population(ev: Optional[PeruCaseStudy] = None) -> Dict:
    """Affected population from the ACT Alliance assessment."""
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
    """Displacement anchors for Peru (COEN/INDECI, ACT, IDU)."""
    ev = ev if ev is not None else PERU_2026
    hh = ev.mean_household_size
    rows = []
    if idu_ev is not None:
        rows.append({"anchor": "IDU recommended figure (target)",
                     "persons": float(idu_ev["total"]),
                     "role": "the observed value the estimate is compared with",
                     "provenance": "IDMC <- INDECI",
                     "basis": f"{idu_ev['n_records']} records, "
                              f"{ev.event_start} to {ev.event_end}"})
    # Four definitions, each with its own count: people who lost their home, destroyed houses,
    # destroyed + uninhabitable houses (both × household size), and people affected
    rows += [
        {"anchor": "COEN damnificados",
         "persons": float(ev.damnificados),
         "role": "direct official count of people who lost their home",
         "provenance": "INDECI",
         "basis": f"national consolidated, cut-off {ev.coen_cutoff}"},
        {"anchor": "Destroyed houses x household size",
         "persons": ev.houses_destroyed * hh,
         "role": "floor, excludes uninhabitable but standing",
         "provenance": "INDECI housing survey x INEI",
         "basis": f"{ev.houses_destroyed:,} x {hh}"},
        {"anchor": "Destroyed + uninhabitable x household size",
         "persons": (ev.houses_destroyed + ev.houses_uninhabitable) * hh,
         "role": "central, the shelter caseload",
         "provenance": "INDECI housing survey x INEI",
         "basis": f"({ev.houses_destroyed:,} + {ev.houses_uninhabitable:,}) x {hh}"},
        {"anchor": "People affected (ACT)",
         "persons": float(ev.people_affected),
         "role": "upper; affected is not displaced",
         "provenance": "ACT Alliance",
         "basis": f"{ev.families_affected:,} families assessed"},
    ]
    return pd.DataFrame(rows)


def peru_profile_figure(outputs: Dict, idu_ev: Optional[Dict] = None,
                        out: Optional[str] = None,
                        ev: Optional[PeruCaseStudy] = None) -> pd.DataFrame:
    """Figure 13: Peru training records vs the 2026 event; returns the yearly table."""
    ev = ev if ev is not None else PERU_2026
    df, per = case_records(outputs["ds"].gdf, ev.iso3, ev.years)
    per = per.copy()
    if per.empty:
        print(f"  ! no Peru rows in {ev.years[0]}-{ev.years[1]}, figure skipped")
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
    lo_y, hi_y = ax.get_ylim()
    ax.set_ylim(lo_y, hi_y * 12)
    ax.legend(loc="upper center", fontsize=5.5, ncol=2, framealpha=0.9,
              borderpad=0.3, columnspacing=1.0, handlelength=1.6)
    _panel_letter(ax, "b")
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
    _panel_letter(ax, "c")
    if out:
        _savefig(fig, os.path.join(out, "13_peru_profile.pdf"))
    return tab


def run_peru_case_study(outputs: Dict, cfg: Config, ev: Optional[PeruCaseStudy] = None,
                        idu: Optional[pd.DataFrame] = None) -> Dict:
    """All Peru case-study results in one dict."""
    ev = ev if ev is not None else PERU_2026
    idu_ev = (idu_event(idu, iso3=ev.iso3, start=ev.event_start, end=ev.event_end,
                        types=("Flood",), label="Peru 2026") if idu is not None else None)
    rec_dist, comm, coastal = pd.DataFrame(), {}, np.nan
    if idu_ev is None:
        if idu is not None:
            _note(outputs["run_notes"], "warn", "peru", "no IDU flood records in the event window")
    else:
        rec_dist = record_distribution(outputs, idu_ev["records"]["figure"], iso3=ev.iso3,
                                       years=ev.years, disaster_type=0)
        comm = idu_commensurability(outputs, idu, iso3=ev.iso3, year=ev.years[1],
                                    types=("Flood",))
        br = idu_ev["by_region"]
        coastal = (float(br.loc[br["region"].isin(_PERU_COASTAL_REGIONS), "displaced"].sum())
                   / idu_ev["total"]) if idu_ev["total"] else np.nan
    # Rate from Peru's training floods (all floods if Peru has too few), applied to the people
    # affected
    rate, exposure = displacement_rate(outputs, cfg, iso3=ev.iso3), peru_exposed_population(ev)
    return {
        "event": ev, "idu": idu_ev, "coastal_share": coastal,
        "profile": peru_profile_figure(outputs, idu_ev, out=_plot_dir(outputs), ev=ev),
        "record_distribution": rec_dist, "commensurability": comm,
        "blocks": block_status(outputs, _PERU_BLOCK_VERDICT, _PERU_VERDICT_NOTE),
        "aggregation": aggregation_test(outputs, iso3=ev.iso3, disaster_type=0,
                                        label=f"{ev.iso3} floods"),
        "rate": rate, "exposure": exposure, "estimate": rate_estimate(rate, exposure),
        "anchors": peru_reference_anchors(ev, idu_ev)}
