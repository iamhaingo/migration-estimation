"""Section 15: plot style and figures 01–11."""

import dataclasses
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.patches import Patch

from .config import Config
from .core import ModelResults, SplitDataset, TARGET_AXIS, TARGET_LABEL, to_persons
from .models import _FAMILIES, _rmse, _suite, ensemble_test_pred
from .attribution import _SATELLITE_BLOCKS, _dominant_interaction, _impute, _running_median, _sat_feature_names

__all__ = ["PlotStyle", "PLOT", "plot_target_distribution", "plot_missingness", "plot_correlation_heatmap", "plot_test_scatter", "plot_satellite_contribution", "plot_shap_combined", "plot_shap_dependence", "plot_geographic_residuals", "plot_residuals_by_disaster_type", "plot_shap_geographic_hotspots", "plot_magnitude_stratified_error", "run_plot_pipeline"]


# Colour-blind-safe palette (Okabe-Ito)
_PAL = ["#E69F00", "#56B4E9", "#0072B2", "#009E73", "#D55E00", "#CC79A7"]
# Figure titles on/off (set from the config when plotting)
_SHOW_TITLES = False


@dataclass(frozen=True)
class PlotStyle:
    """Colours and colour maps shared by all figures."""
    grey_diag:    str = "#888888"
    grey_annot:   str = "#555555"
    grey_thresh:  str = "#BBBBBB"
    grey_overlap: str = "#A0A0A0"
    grey_border:  str = "#D8D8D8"
    grey_coast:   str = "#B5B5B5"
    land:         str = "#ECECEC"
    ocean:        str = "#FFFFFF"
    edge:         str = "white"
    # Model colours: orange = satellite-augmented, blue = no-satellite baseline
    c_sat:   str = _PAL[0]
    c_nosat: str = _PAL[2]
    cmap_seq: "matplotlib.colors.Colormap" = dataclasses.field(
        default_factory=lambda: plt.cm.viridis)
    cmap_div: "matplotlib.colors.Colormap" = dataclasses.field(
        default_factory=lambda: plt.cm.RdBu_r)
    cmap_hotspot: "matplotlib.colors.Colormap" = dataclasses.field(
        default_factory=lambda: plt.cm.PuOr_r)


PLOT = PlotStyle()
_FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "flood_area_km2":        "Flood extent (km²)",
    "pop_exposed":           "Exposed pop.",
    "ntl_deficit_acute":      "NTL light deficit, days 0–10",
    "ntl_deficit_persistent": "NTL light deficit, days 30–60",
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
        return TARGET_AXIS
    return _FEATURE_DISPLAY_NAMES.get(n, n)


def _dn(names) -> list[str]:
    return [_feat_label(n) for n in names]


# Panel and map sizes in inches
_PANEL_W:      float = 3.4
_PANEL_H:      float = 2.7
_HEATMAP_CELL: float = 0.42
_MAP_W:        float = 3.7
_MAP_H:        float = 2.0


def _apply_plot_style() -> None:
    """Set matplotlib defaults for publication figures."""
    sns.set_theme(context="notebook", style="ticks", palette=_PAL)
    plt.rcParams.update({
        "font.family":        "sans-serif",
        "font.sans-serif":    ["Helvetica", "Helvetica Neue", "TeX Gyre Heros", "Arial", "DejaVu Sans"],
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
        "figure.figsize":     (2 * _PANEL_W, _PANEL_H),
        "figure.dpi":         150,
        "savefig.dpi":        300,
        # TrueType fonts keep the text editable in the PDF
        "pdf.fonttype":       42,
        "ps.fonttype":        42,
        "figure.constrained_layout.use":    True,
        "figure.constrained_layout.h_pad":  4 / 72,
        "figure.constrained_layout.w_pad":  4 / 72,
        "figure.constrained_layout.hspace": 0.03,
        "figure.constrained_layout.wspace": 0.03,
    })


# Applied once, when the module is imported
_apply_plot_style()


def _savefig(fig, path: str, dpi: int = 300) -> None:
    """Save a figure (PDF) and close it."""
    _kw = dict(dpi=dpi, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    try:
        fig.savefig(path, **_kw)
    except ValueError:
        with matplotlib.rc_context({"font.sans-serif":
                ["Helvetica", "Helvetica Neue", "Arial", "DejaVu Sans"]}):
            fig.savefig(path, **_kw)
    plt.close(fig)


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
    """Figure 01: distribution of the target."""
    y_all = np.concatenate([split.y_train, split.y_test])
    raw   = to_persons(y_all, clip=False)
    fig, axes = plt.subplots(1, 2, figsize=(2 * _PANEL_W, _PANEL_H + 0.4),
                             layout="constrained")
    sns.histplot(raw, bins=60, ax=axes[0], color=_PAL[0], edgecolor=PLOT.edge, kde=True)
    axes[0].xaxis.set_major_locator(mticker.MaxNLocator(5))
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.0f}k"))
    axes[0].set_xlabel("Displaced persons")
    axes[0].set_ylabel("Count")
    _set_title(axes[0], "Raw scale")
    sns.histplot(y_all, bins=60, ax=axes[1], color=_PAL[1], edgecolor=PLOT.edge, kde=True)
    axes[1].set_xlabel(TARGET_AXIS)
    axes[1].set_ylabel("Count")
    _set_title(axes[1], f"{TARGET_LABEL} scale")
    _panel_letter(axes[0], "a", x=-0.12)
    _panel_letter(axes[1], "b", x=-0.12)
    _savefig(fig, os.path.join(out, "01_target_distribution.pdf"))


def plot_missingness(split: SplitDataset, cfg: Config, out: str) -> None:
    """Figure 02: share of missing values per feature."""
    df   = split.df_train[list(cfg.features)]
    miss = df.isna().mean().sort_values(ascending=False) * 100
    colors = [_PAL[0] if v > 20 else _PAL[2] for v in miss.values]
    fig, ax = plt.subplots(figsize=(2 * _PANEL_W, 0.32 * len(miss) + 1.2),
                           layout="constrained")
    ax.barh(_dn(miss.index), miss.values, color=colors, edgecolor=PLOT.edge)
    ax.axvline(20, color=PLOT.grey_thresh, linestyle="--", alpha=0.8)
    ax.text(20, ax.get_ylim()[1], " 20% threshold", color=PLOT.grey_thresh,
            va="top", ha="left", fontsize=7)
    ax.set_xlabel("Missing values (%)")
    _set_title(ax, "Feature missingness, training set")
    _savefig(fig, os.path.join(out, "02_feature_missingness.pdf"))


def plot_correlation_heatmap(
    split: SplitDataset, cfg: Config, out: str,
    feature_names: Optional[List[str]] = None,
) -> None:
    """Figure 03: Spearman correlations among the retained features."""
    feats = feature_names if feature_names is not None else list(cfg.features)
    df    = split.df_train[feats + ["target"]].copy()
    corr  = df.corr(method="spearman")
    corr.columns = corr.index = _dn(corr.columns.tolist())
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    side = corr.shape[0] * _HEATMAP_CELL
    fig, ax = plt.subplots(figsize=(side + 3.0, side + 1.5), layout="compressed")
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        annot_kws={"size": 7},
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
    """Figure 04: observed vs predicted on the hold-out set, every model."""
    n     = len(results)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    short = TARGET_LABEL
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(ncols * _PANEL_W, nrows * _PANEL_H),
                             layout="constrained")
    for i, r in enumerate(results):
        ri, ci = divmod(i, ncols)
        ax = axes[ri, ci]
        pred = ensemble_test_pred(r)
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
            variant = "no-satellite baseline" if is_nosat else "satellite-augmented"
            ax.set_xlabel(f"Predicted ({short})\n{variant}")
        else:
            ax.set_xlabel("")
        _panel_letter(ax, chr(97 + i))
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.supylabel(f"Observed ({short})")
    _savefig(fig, os.path.join(out, "04_test_scatter.pdf"))


def plot_satellite_contribution(models: Dict[str, ModelResults],
                                boot: Dict[str, Dict[str, np.ndarray]], out: str) -> None:
    """Figure 05: bootstrap gain of Model B over Model A."""
    C_NS, C_SAT, C_OVL = PLOT.c_nosat, PLOT.c_sat, PLOT.grey_overlap
    rows    = [(label, f"{fam}_ns", fam) for fam, (label, _) in _FAMILIES.items()]
    metrics = [("rmse", "RMSE"), ("mae", "MAE"), ("r2", "R²")]
    col_xlim = []
    for col, _ in metrics:
        allv = np.concatenate([boot[t][col] for _, a, b in rows for t in (a, b)])
        lo, hi = float(np.nanmin(allv)), float(np.nanmax(allv))
        pad = (hi - lo) * 0.18 + 1e-9
        col_xlim.append((lo - pad, hi + pad))
    fig, axes = plt.subplots(len(rows), 3, figsize=(3 * _PANEL_W, len(rows) * _PANEL_H),
                             layout="constrained", squeeze=False)
    letters = iter("abcdefghijkl")
    for ri, (family, k_ns, k_sat) in enumerate(rows):
        for ci, (col, mlabel) in enumerate(metrics):
            ax = axes[ri, ci]
            d_ns, d_sat = boot[k_ns][col], boot[k_sat][col]
            grid = np.linspace(*col_xlim[ci], 512)
            k1, k2 = gaussian_kde(d_ns)(grid), gaussian_kde(d_sat)(grid)
            ovl = np.minimum(k1, k2)
            ax.fill_between(grid, k1, color=C_NS, alpha=0.30)
            ax.fill_between(grid, k2, color=C_SAT, alpha=0.30)
            ax.plot(grid, k1, color=C_NS)
            ax.plot(grid, k2, color=C_SAT)
            ax.fill_between(grid, ovl, color=C_OVL, alpha=0.45, zorder=2)
            for mu, k, c in ((d_ns.mean(), k1, C_NS), (d_sat.mean(), k2, C_SAT)):
                ax.vlines(mu, 0, np.interp(mu, grid, k), color=c, linestyle=(0, (3, 2)), zorder=3)
            # Paired difference (satellite − baseline) per bootstrap draw: mean and 95% interval
            delta = d_sat - d_ns
            lo_d, hi_d = np.percentile(delta, [2.5, 97.5])
            # np.trapz was renamed np.trapezoid in NumPy 2
            trap = getattr(np, "trapezoid", None) or np.trapz
            ovl_coef = min(max(float(trap(ovl, grid)), 0.0), 1.0)
            ax.text(0.97, 0.96, f"Δ = {delta.mean():+.3f}\n[{lo_d:+.3f}, {hi_d:+.3f}]\n"
                    f"overlap {ovl_coef * 100:.0f}%", transform=ax.transAxes, ha="right",
                    va="top", color=PLOT.grey_annot, linespacing=1.4)
            ax.set_yticks([])
            _panel_letter(ax, next(letters), x=-0.03, y=1.02)
            if ci == 0:
                ax.set_ylabel(family, fontweight="semibold", labelpad=12)
            if ri == len(rows) - 1:
                ax.set_xlabel(f"{mlabel} ({TARGET_LABEL} scale)")
            sns.despine(ax=ax, left=True)
    fig.legend(handles=[Patch(facecolor=C_NS, alpha=0.5, label="No-satellite baseline"),
                        Patch(facecolor=C_SAT, alpha=0.5, label="Satellite-augmented"),
                        Patch(facecolor=C_OVL, alpha=0.55, label="Distribution overlap")],
               loc="outside lower center", ncol=3)
    _savefig(fig, os.path.join(out, "05_satellite_contribution.pdf"))


def plot_shap_combined(res: ModelResults, split: SplitDataset, cfg: Config, out: str,
                       block_perm: Dict) -> None:
    """Figure 06: SHAP beeswarm and block-permutation importance."""
    nf, fn, sv = len(res.feature_names), _dn(res.feature_names), res.shap_values
    X_imp = _impute(res.X_train, np.nanmedian(res.X_train, axis=0))
    fig, axd = plt.subplot_mosaic([["bee", "bee"], ["bar", "perm"]],
                                  figsize=(2.5 * _PANEL_W + 1.0, 2.9 * _PANEL_H),
                                  gridspec_kw={"height_ratios": [1.7, 1.1]},
                                  layout="constrained")
    ax_bee, ax_bar, ax_perm = axd["bee"], axd["bar"], axd["perm"]
    mean_abs = np.abs(sv).mean(axis=0)
    # Ascending order puts the most important feature at the top
    order    = np.argsort(mean_abs)
    for yi, fi in enumerate(order):
        fv  = X_imp[:, fi].astype(float)
        fvn = (fv - np.nanmin(fv)) / (np.nanmax(fv) - np.nanmin(fv) + 1e-9)
        sc = ax_bee.scatter(sv[:, fi], np.full(len(fv), yi), c=fvn, cmap=PLOT.cmap_seq,
                            vmin=0, vmax=1, alpha=0.5, rasterized=True)
    ax_bee.set_yticks(range(nf))
    ax_bee.set_yticklabels([fn[i] for i in order])
    ax_bee.axvline(0, color=PLOT.grey_diag, alpha=0.5)
    ax_bee.set_xlabel("SHAP value")
    _set_title(ax_bee, "Beeswarm", pad=14)
    _panel_letter(ax_bee, "a", x=-0.07, y=1.01)
    cb = fig.colorbar(sc, ax=ax_bee, aspect=35, pad=0.02, shrink=0.55)
    cb.set_label("Feature value")
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Low", "High"])
    vals = mean_abs[order]
    for bar, v in zip(ax_bar.barh(range(nf), vals, color=_PAL[0], edgecolor=PLOT.edge), vals):
        bar.set_alpha(0.4 + 0.6 * v / vals.max())
    ax_bar.set_xlabel("Mean |SHAP value|")
    _set_title(ax_bar, "Overall importance", pad=14)
    ax_bar.set_yticks(range(nf))
    ax_bar.set_yticklabels([fn[i] for i in order])
    _panel_letter(ax_bar, "b", x=-0.14, y=1.01)
    _draw_block_permutation(ax_perm, block_perm)
    _set_title(ax_perm, "Block permutation", pad=14)
    _panel_letter(ax_perm, "c", x=-0.14, y=1.01)
    _savefig(fig, os.path.join(out, "06_shap_combined.pdf"), dpi=500)


# Compact tick labels such as 2e5
def _sci_tick(x: float, _pos=None) -> str:
    if x == 0:
        return "0"
    mant, exp = f"{x:.0e}".split("e")
    return f"{mant}e{int(exp)}"


def plot_shap_dependence(res: ModelResults, split: SplitDataset,
                         cfg: Config, out: str) -> None:
    """Figure 07: SHAP dependence of the satellite features."""
    if res.shap_values is None:
        print("  SHAP artefacts missing, skipping SHAP dependence figure")
        return
    fn = list(res.feature_names)
    sv = res.shap_values
    X_phys = SimpleImputer(strategy="median").fit_transform(
        split.df_train[fn].values).astype(float)
    sat_feats = _sat_feature_names(fn, cfg)
    if not sat_feats:
        print("  No satellite features survived VIF, skipping SHAP dependence figure")
        return
    sat_idx = sorted([fn.index(f) for f in sat_feats],
                     key=lambda i: np.abs(sv[:, i]).mean(), reverse=True)
    ncols = min(3, len(sat_idx))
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
            # Colour scale clipped at the 2nd and 98th percentiles, so outliers do not wash it out
            c_lo, c_hi = np.nanpercentile(cvals, [2, 98])
            cnorm  = np.clip((cvals - c_lo) / (c_hi - c_lo + 1e-9), 0, 1)
            sc = ax.scatter(x, y, c=cnorm, cmap=PLOT.cmap_seq, vmin=0, vmax=1,
                            s=10, alpha=0.55, rasterized=True)
            cb = fig.colorbar(sc, ax=ax, aspect=30, pad=0.02, shrink=0.85)
            cb.set_label(_feat_label(fn[ci]))
            cb.ax.yaxis.set_label_position("left")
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
        ax.set_ylabel("SHAP value")
        _panel_letter(ax, chr(97 + panel), x=-0.02, y=1.02)
    for ax in axes_flat[len(sat_idx):]:
        ax.set_visible(False)
    _suptitle(fig, f"SHAP dependence: satellite-derived features ({res.name})")
    _savefig(fig, os.path.join(out, "07_shap_dependence.pdf"), dpi=500)


def plot_geographic_residuals(
    res: ModelResults, split: SplitDataset, out: str
) -> None:
    """Figure 08: map of hold-out residuals."""
    pred  = ensemble_test_pred(res)
    resid = split.y_test - pred
    df = split.df_test.copy()
    df["residual"]     = resid
    df["abs_residual"] = np.abs(resid)
    centroids = df.geometry.centroid
    lons = centroids.x.values
    lats = centroids.y.values
    # Symmetric colour scale, clipped at the 95th percentile
    vmax = float(np.percentile(np.abs(resid), 95))
    norm = plt.Normalize(vmin=-vmax, vmax=vmax)
    cmap = PLOT.cmap_div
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
    cb.set_label(f"Residual ({TARGET_LABEL})   ← over · under →")
    # Residual = observed − predicted, so a positive value is an under-prediction
    mae_val = float(np.mean(np.abs(resid)))
    bias    = float(np.mean(resid))
    n_under = int((resid > 0).sum())
    n_over  = int((resid < 0).sum())
    _set_title(
        ax_map,
        f"Geographic distribution of prediction errors: {res.name} (test set)\n"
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
    ax_bar.set_xlabel(f"Mean residual ({TARGET_LABEL})")
    _set_title(ax_bar, "Country bias\n(top ± by |mean|)")
    _panel_letter(ax_map, "a", x=-0.02)
    _panel_letter(ax_bar, "b", x=-0.08)
    _savefig(fig, os.path.join(out, "08_geographic_residuals.pdf"), dpi=500)


def plot_residuals_by_disaster_type(
    *results: ModelResults, split: SplitDataset, out: str
) -> None:
    """Figure 09: residuals by hazard type."""
    type_map = {0: "Flood", 1: "Storm"}
    df_test  = split.df_test.copy()
    df_test["Hazard type"] = df_test["disaster_type"].map(type_map)
    type_pal = {"Flood": _PAL[0], "Storm": _PAL[1]}
    metric_rows = []
    for r in results:
        pred = ensemble_test_pred(r)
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
    """Figure 10: map of where satellite SHAP values are high."""
    if res.shap_values is None:
        print("  SHAP artefacts missing, skipping geographic hotspot maps")
        return
    feats = _sat_feature_names(res.feature_names, cfg)
    if not feats:
        print("  No satellite features retained, skipping hotspot maps")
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
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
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
        f"(← lowers · raises →,  {TARGET_LABEL} scale)"
    )
    _savefig(fig, os.path.join(out, "10_shap_geographic_hotspots.pdf"), dpi=500)


def _draw_block_permutation(ax, perm: Dict) -> None:
    items  = sorted(perm["deltas"].items(), key=lambda kv: kv[1].mean())
    labels = [k for k, _ in items]
    means  = np.array([v.mean() for _, v in items])
    lo95   = np.array([np.percentile(v, 2.5) for _, v in items])
    hi95   = np.array([np.percentile(v, 97.5) for _, v in items])
    colors = [_PAL[0] if lbl in _SATELLITE_BLOCKS else _PAL[2] for lbl in labels]
    x_span = max(hi95.max() - min(lo95.min(), 0), 0.01)
    ax.barh(range(len(labels)), means, color=colors, edgecolor=PLOT.edge)
    for i, (mu, lo, hi) in enumerate(zip(means, lo95, hi95)):
        ax.plot([lo, hi], [i, i], color=PLOT.grey_diag, zorder=5)
        for cap in (lo, hi):
            ax.plot([cap, cap], [i - 0.13, i + 0.13], color=PLOT.grey_diag, zorder=5)
        ax.text(hi + 0.025 * x_span, i, f"{mu:+.3f}", va="center", ha="left",
                color=PLOT.grey_annot)
    ax.axvline(0, color=PLOT.grey_diag, linestyle="--", alpha=0.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("ΔRMSE when block permuted")
    n = len(labels)
    ax.set_ylim(-0.6, n - 0.5 + max(2.0, 0.28 * n))
    ax.legend(handles=[Patch(facecolor=_PAL[0], label="Satellite-derived blocks"),
                       Patch(facecolor=_PAL[2], label="No-satellite (baseline) blocks")],
              loc="upper left", bbox_to_anchor=(0.0, 1.0), framealpha=0.9, fontsize="small")


def plot_magnitude_stratified_error(
    *results: ModelResults, split: SplitDataset, out: str,
) -> None:
    """Figure 11: error by size of the observed displacement."""
    n_bins    = 5
    quantiles = np.quantile(split.y_test, np.linspace(0, 1, n_bins + 1))
    bin_idx   = np.digitize(split.y_test, quantiles[1:-1])
    def _fmt(v: float) -> str:
        if v >= 1e6: return f"{v / 1e6:.1f}M"
        if v >= 1e3: return f"{v / 1e3:.0f}k"
        return f"{v:.0f}"
    bin_labels = [
        f"Q{i + 1}\n{_fmt(float(to_persons(quantiles[i], clip=False)))}–"
        f"{_fmt(float(to_persons(quantiles[i + 1], clip=False)))}"
        f"\n(n={(bin_idx == i).sum()})"
        for i in range(n_bins)
    ]
    metric_store: dict = {r.name: {"rmse": []} for r in results}
    for i in range(n_bins):
        mask = bin_idx == i
        for r in results:
            pred = ensemble_test_pred(r)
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
    ax.set_ylabel(f"RMSE ({TARGET_LABEL} scale)")
    ax.margins(y=0.16)
    ax.tick_params(axis="x", length=0)
    sns.despine(ax=ax, bottom=True)
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_, l_, loc="outside upper center",
               frameon=False, ncol=min(3, len(results)))
    _savefig(fig, os.path.join(out, "11_magnitude_stratified_error.pdf"))


def _plot_dir(outputs: Dict) -> str:
    """The run's plots/ folder (created if needed)."""
    d = os.path.join(outputs["run_dir"], "plots")
    os.makedirs(d, exist_ok=True)
    return d


def run_plot_pipeline(outputs: Dict, cfg: Config) -> None:
    """Draw figures 01–11 into <run_dir>/plots."""
    global _SHOW_TITLES
    _SHOW_TITLES = cfg.show_figure_titles
    out, split, models = _plot_dir(outputs), outputs["split"], outputs["models"]
    best, suite = outputs["best"], _suite(models)
    plot_target_distribution(split, out)
    plot_missingness(split, cfg, out)
    plot_correlation_heatmap(split, cfg, out, feature_names=outputs["sat_features"])
    plot_test_scatter(*suite, split=split, out=out)
    plot_satellite_contribution(models, outputs["boot"], out)
    plot_shap_combined(best, split, cfg, out, outputs["block_perm"])
    plot_shap_dependence(best, split, cfg, out)
    plot_geographic_residuals(best, split, out)
    plot_residuals_by_disaster_type(*suite, split=split, out=out)
    plot_shap_geographic_hotspots(best, split, cfg, out)
    plot_magnitude_stratified_error(*suite, split=split, out=out)
