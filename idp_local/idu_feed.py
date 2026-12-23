"""Section 17: the IDMC IDU feed (read from cfg.idu_parquet) and query helpers."""

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .config import Config

__all__ = ["IDUSource", "IDU", "IDU_IN_TAXONOMY", "fetch_idu", "idu_select", "idu_event", "idu_commensurability"]


@dataclass(frozen=True)
class IDUSource:
    """Attribution for the IDMC Internal Displacement Updates feed (read from cfg.idu_parquet)."""
    landing: str = "https://www.internal-displacement.org/database/displacement-data/"
    licence: str = "IDMC, free to use with attribution"


IDU = IDUSource()
# Hazard types in the training data (floods and storms)
IDU_IN_TAXONOMY: Tuple[str, ...] = ("Flood", "Storm")


def fetch_idu(cfg: Config) -> Optional[pd.DataFrame]:
    """Read the IDU feed from cfg.idu_parquet; None (with a warning) if the file is absent."""
    if not os.path.exists(cfg.idu_parquet):
        print(f"  ! {cfg.idu_parquet} not found; IDU unavailable")
        return None
    idu = pd.read_parquet(cfg.idu_parquet)
    idu["start"] = pd.to_datetime(idu["displacement_start_date"], errors="coerce")
    idu["figure"] = pd.to_numeric(idu["figure"], errors="coerce")
    return idu


def idu_select(idu: pd.DataFrame, *,
               iso3: Optional[str] = None,
               start: Optional[str] = None,
               end: Optional[str] = None,
               types: Optional[Tuple[str, ...]] = None,
               displacement_type: Optional[str] = "Disaster") -> pd.DataFrame:
    """Filter IDU records by country, date range, hazard type and displacement type."""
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


# Regex: region name = text after the dash that follows the colon in an event name
_IDU_REGION_RE = r":[^-]*-\s*([^(\-]+)"


def _first(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return v[0] if len(v) else None
    return v


def idu_event(idu: pd.DataFrame, *, iso3: str, start: str, end: str,
              types: Optional[Tuple[str, ...]] = None,
              label: str = "event") -> Optional[Dict]:
    """IDU records of one event, rolled up by region, place and hazard type."""
    rows = idu_select(idu, iso3=iso3, start=start, end=end, types=types)
    if rows.empty:
        return None
    rows["region"] = rows["event_name"].str.extract(_IDU_REGION_RE)[0].str.strip()
    rows["place"] = (rows["locations_name"].map(_first).astype(str)
                     .str.split(";").str[0].str.split(",").str[0].str.strip())
    # Events spanning several countries are grouped by place instead of region
    multi_country = bool(rows["event_name"].str.split(":").str[0].str.contains(",").any())
    level = "place" if multi_country else "region"
    def rollup(by):
        return (rows.groupby(by)["figure"].agg(records="size", displaced="sum")
                    .sort_values("displaced", ascending=False).reset_index())
    # One record can list several sources
    sources = sorted({str(s) for v in rows["sources"].dropna()
                      for s in (v if isinstance(v, (list, tuple, np.ndarray)) else [v])})
    return {
        "label": label, "iso3": iso3, "start": start, "end": end,
        "records": rows[["start", "region", "place", "locations_name", "latitude",
                         "longitude", "type", "subtype", "figure", "sources"]],
        "by_region": rollup("region"), "by_place": rollup("place"),
        "by_type": rollup(["type", "subtype"]),
        "by_area": rollup(level), "area_level": level, "multi_country": multi_country,
        "total": float(rows["figure"].sum()), "n_records": int(len(rows)),
        "n_regions": int(rows[level].nunique()),
        "types": tuple(sorted(rows["type"].dropna().unique())),
        "subtypes": tuple(sorted(rows["subtype"].dropna().unique())),
        "in_taxonomy": bool(set(rows["type"].dropna()) <= set(IDU_IN_TAXONOMY)),
        "reporting_sources": sources, "licence": IDU.licence, "landing": IDU.landing}


def idu_commensurability(outputs: Dict, idu: pd.DataFrame, *,
                         iso3: str, year: int,
                         types: Tuple[str, ...] = ("Flood",)) -> Dict:
    """Compare IDU and training-data totals for one country-year."""
    i = idu_select(idu, iso3=iso3, start=f"{year}-01-01", end=f"{year}-12-31",
                   types=types)
    gdf = outputs["ds"].gdf
    p = gdf[(gdf["ISO3"].astype(str).str.upper() == iso3.upper())
            & (pd.to_datetime(gdf["Start date"]).dt.year == year)]
    if types is not None:
        # Translate hazard names into the codes of the training data (0 = flood, 1 = storm)
        codes = [c for c, t in {0: "Flood", 1: "Storm"}.items() if t in types]
        p = p[p["disaster_type"].isin(codes)]
    idu_sum, par_sum = float(i["figure"].sum()), float(p["distributed_figure"].sum())
    return {"iso3": iso3, "year": year, "types": types,
            "idu_n": int(len(i)), "idu_sum": idu_sum,
            "train_n": int(len(p)), "train_sum": par_sum,
            "ratio": (par_sum / idu_sum) if idu_sum else np.nan}
