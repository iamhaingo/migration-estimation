"""Section 21: evaluation against IDU at large (figure 14)."""

import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .core import _note
from .figures import PLOT, _PAL, _PANEL_H, _PANEL_W, _panel_letter, _plot_dir, _savefig
from .idu_feed import IDU_IN_TAXONOMY, idu_select
from .cases import aggregation_test

__all__ = ["IDU_COVERAGE_MIN_DISPLACED", "cfg_last_year", "idu_year_profile", "idu_coverage_gap", "hazard_balance", "aggregation_by_hazard", "locate_case_studies", "idu_evaluation_figure", "run_idu_evaluation"]


# Countries below this IDU total are left out of the coverage comparison
IDU_COVERAGE_MIN_DISPLACED = 1_000.0


def cfg_last_year(outputs: Dict) -> int:
    """Latest event year in the dataset."""
    return int(pd.to_datetime(outputs["ds"].gdf["Start date"]).dt.year.max())


def idu_year_profile(idu: pd.DataFrame, year: int = 2026) -> Dict:
    """21a–b: one year of IDU by hazard type; share outside the model's taxonomy."""
    d = idu_select(idu, start=f"{year}-01-01", end=f"{year}-12-31")
    by_type = (d.groupby("type")["figure"].agg(records="size", displaced="sum")
                 .sort_values("displaced", ascending=False).reset_index())
    total = float(by_type["displaced"].sum()) or np.nan
    by_type["share"] = by_type["displaced"] / total
    # Encodable = a hazard type the model was trained on (flood or storm)
    by_type["encodable"] = by_type["type"].isin(IDU_IN_TAXONOMY)
    inside = float(by_type.loc[by_type["encodable"], "displaced"].sum())
    return {"year": year, "by_type": by_type, "total": total,
            "inside": inside, "outside": total - inside,
            "outside_share": (total - inside) / total if total else np.nan,
            "n_countries": int(d["iso3"].nunique()),
            "n_records": int(len(d))}


def idu_coverage_gap(outputs: Dict, idu: pd.DataFrame, *,
                     year: int, min_displaced: float = 1_000.0) -> pd.DataFrame:
    """21c: training-data total vs IDU total per country."""
    i = idu_select(idu, start=f"{year}-01-01", end=f"{year}-12-31",
                   types=IDU_IN_TAXONOMY)
    a = i.groupby("iso3")["figure"].sum()
    gdf = outputs["ds"].gdf
    tr = gdf[pd.to_datetime(gdf["Start date"]).dt.year == year]
    b = tr.groupby(tr["ISO3"].astype(str).str.upper())["distributed_figure"].sum()
    # Countries in IDU but absent from the training data get a training total of 0; countries with a
    # small IDU total are dropped
    j = pd.DataFrame({"idu": a, "train": b}).fillna({"train": 0.0}).dropna(subset=["idu"])
    j = j[j["idu"] >= min_displaced].copy()
    j["ratio"] = j["train"] / j["idu"]
    j["n_train"] = tr.groupby(tr["ISO3"].astype(str).str.upper()).size().reindex(j.index).fillna(0)
    return j.sort_values("idu", ascending=False).reset_index().rename(columns={"index": "iso3"})


def hazard_balance(outputs: Dict, idu: pd.DataFrame, *, year: int = 2026) -> pd.DataFrame:
    """21d: flood/storm share of training records vs IDU displacement."""
    gdf = outputs["ds"].gdf
    names = {0: "Flood", 1: "Storm"}
    rows = []
    d = idu_select(idu, start=f"{year}-01-01", end=f"{year}-12-31")
    disp_total = float(d["figure"].sum()) or np.nan
    # The denominator of the IDU share counts every hazard type, not only floods and storms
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
    """21e: aggregation test overall, for floods and for storms."""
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
    """Place each case study on the coverage table."""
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
    """Figure 14: IDU profile, coverage gap and hazard balance."""
    fig, axes = plt.subplots(1, 3, figsize=(3 * _PANEL_W, _PANEL_H + 0.5),
                             layout="constrained")
    yr = prof["year"]
    # Blue = hazard types in the training data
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
    # Coverage ratios are clipped at 1e-4 so that zeros fit on the log axis
    ax = axes[1]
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


def run_idu_evaluation(outputs: Dict, idu: Optional[pd.DataFrame],
                       cases: Dict[str, Dict], year: int = 2026) -> Dict:
    """All section 21 results in one dict."""
    if idu is None:
        _note(outputs["run_notes"], "warn", "idu_eval", "IDU unavailable; section 21 skipped")
        return {}
    prof = idu_year_profile(idu, year)
    # The coverage comparison uses the last year of the training data; the IDU profile uses `year`
    cov_year = cfg_last_year(outputs)
    coverage = idu_coverage_gap(outputs, idu, year=cov_year,
                                min_displaced=IDU_COVERAGE_MIN_DISPLACED)
    balance = hazard_balance(outputs, idu, year=year)
    located = locate_case_studies(cases, coverage)
    idu_evaluation_figure(prof, coverage, balance, located, out=_plot_dir(outputs))
    return {"profile": prof, "coverage": coverage, "coverage_year": cov_year,
            "coverage_min_displaced": IDU_COVERAGE_MIN_DISPLACED, "balance": balance,
            "aggregation_by_hazard": aggregation_by_hazard(outputs), "cases": located}
