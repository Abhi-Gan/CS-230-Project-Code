#!/usr/bin/env python3
"""
tract_geo.py -- look up tracts, their data, their location and their neighbors.

Answers four questions, using the files the pipeline already built:
  1. How many tracts are there, and what is the data for one tract?
  2. What features (variables) does each tract have?
  3. Which tract contains a coordinate? What is a tract's representative point?
  4. Which tracts are near a tract (nearest by distance, or sharing a border)?

Inputs (in data/ at the repo root):
  processed/ACS/acs_tracts_all.parquet    tract data and representative points (C1)
  processed/ACS/variables.csv             variable metadata (C2)
  raw/ref/cb_2024_us_tract_500k.zip       tract polygons (A6), for questions 3 and 4

Command line (coordinates are LATITUDE first, as for MIND):
  python tract_geo.py --summary
  python tract_geo.py --geoid 06075010100
  python tract_geo.py --point 37.7749,-122.4194
  python tract_geo.py --geoid 06075010100 --neighbors 8

In Python:
  from tract_geo import TractGeo
  tg = TractGeo()
  tg.tract("06075010100")              # one tract's row
  tg.tract_at(37.7749, -122.4194)      # GEOID containing a point
  tg.nearest("06075010100", k=8)       # 8 nearest tracts by great-circle distance
  tg.adjacent("06075010100")           # tracts sharing a border or corner
"""
from __future__ import annotations

import argparse
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]  # src/data_retrieval -> src -> repo root
EARTH_KM = 6371.0


class TractGeo:
    def __init__(self, data_dir: str | Path = HERE / "data"):
        self.data_dir = Path(data_dir)

    # 1. Tract data ---------------------------------------------------------
    @cached_property
    def tracts(self) -> pd.DataFrame:
        """Every tract (all file), one row each, indexed by GEOID."""
        df = pd.read_parquet(self.data_dir / "processed/ACS/acs_tracts_all.parquet")
        return df.set_index("GEOID")

    def tract(self, geoid: str) -> pd.Series:
        return self.tracts.loc[str(geoid).zfill(11)]

    # 2. Features -----------------------------------------------------------
    @cached_property
    def variables(self) -> pd.DataFrame:
        return pd.read_csv(self.data_dir / "processed/ACS/variables.csv",
                           dtype={"variable_id": str, "table": str})

    # 3. Coordinates --------------------------------------------------------
    @cached_property
    def polygons(self):
        """Tract polygons (A6) for our 48 states + DC, in WGS84 lon/lat. This keeps
        tracts with polygons but no ACS data (the 14 suppressed Suffolk County, NY
        tracts), so a point inside one is reported as such, not snapped to a neighbor."""
        import geopandas as gpd
        cb = gpd.read_file(self.data_dir / "raw/ref/cb_2024_us_tract_500k.zip")
        states = set(self.tracts["state_fips"].astype(str).str.zfill(2))
        cb = cb[cb["GEOID"].str[:2].isin(states)][["GEOID", "geometry"]]
        return cb.to_crs("EPSG:4326").reset_index(drop=True)

    def tract_at(self, lat: float, lon: float, snap_km: float = 1.0) -> str | None:
        """GEOID of the tract containing (lat, lon). The polygons are simplified and
        clipped at the shoreline, so a point just outside every polygon (on a coast or
        an edge) is snapped to the nearest tract within snap_km; otherwise None. The
        GEOID may belong to a tract without ACS data; check `in tg.tracts.index`."""
        import geopandas as gpd
        from shapely.geometry import Point
        pt = gpd.GeoDataFrame(geometry=[Point(lon, lat)], crs="EPSG:4326")  # x = lon
        hit = gpd.sjoin(pt, self.polygons, predicate="within", how="inner")
        if len(hit):
            return hit["GEOID"].iloc[0]
        ea = "EPSG:5070"  # CONUS Albers equal-area, metres
        near = gpd.sjoin_nearest(pt.to_crs(ea), self.polygons.to_crs(ea),
                                 max_distance=snap_km * 1000, distance_col="dist_m")
        return near["GEOID"].iloc[0] if len(near) else None

    def point(self, geoid: str) -> tuple[float, float, str]:
        """Representative point (lat, lon) and its source: the 2020 population-weighted
        center, or the Gazetteer internal point for tracts without a usable center."""
        r = self.tract(geoid)
        return float(r["lat"]), float(r["lon"]), str(r["point_source"])

    # 4. Neighbors ----------------------------------------------------------
    @cached_property
    def _kdtree(self):
        from scipy.spatial import cKDTree
        pts = self.tracts[["lat", "lon"]].dropna()
        la, lo = np.radians(pts["lat"].to_numpy()), np.radians(pts["lon"].to_numpy())
        xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        return cKDTree(xyz), pts.index.to_numpy()

    def nearest(self, geoid: str, k: int = 8) -> pd.DataFrame:
        """The k nearest tracts by great-circle distance between representative points.
        Density-adaptive: neighbors are close in cities and far apart in rural areas."""
        tree, ids = self._kdtree
        lat, lon, _ = self.point(geoid)
        la, lo = np.radians(lat), np.radians(lon)
        q = [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
        chord, idx = tree.query(q, k=k + 1)
        km = 2 * EARTH_KM * np.arcsin(np.minimum(chord / 2, 1))
        out = pd.DataFrame({"GEOID": ids[idx], "distance_km": km})
        return out[out["GEOID"] != str(geoid).zfill(11)].head(k).reset_index(drop=True)

    def adjacent(self, geoid: str) -> list[str]:
        """Tracts whose polygons share a border or a corner (queen contiguity). Water-only
        tracts have no polygon (A6), so their neighbors come from nearest() instead."""
        poly = self.polygons
        mine = poly[poly["GEOID"] == str(geoid).zfill(11)]
        if mine.empty:
            return []
        cand = poly.sindex.query(mine.geometry.iloc[0], predicate="intersects")
        return sorted(g for g in poly.iloc[cand]["GEOID"]
                      if g != mine["GEOID"].iloc[0] and g in self.tracts.index)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data"))
    ap.add_argument("--summary", action="store_true", help="tract counts and feature list")
    ap.add_argument("--geoid", help="show one tract's data, point and neighbors")
    ap.add_argument("--point", help="LAT,LON: find the tract containing this point")
    ap.add_argument("--neighbors", type=int, default=8, help="how many nearest tracts")
    args = ap.parse_args()
    tg = TractGeo(args.data_dir)

    if args.summary:
        t = tg.tracts
        print(f"Tracts: {len(t)} in the all file, {int((~t['exclude']).sum())} not excluded, "
              f"{t['state_fips'].nunique()} state-level areas (48 states + DC)")
        v = tg.variables
        print(f"Variables: {len(v)} ({int(v['is_target'].sum())} targets)")
        print(v.groupby(["family", "kind"]).size().unstack(fill_value=0).to_string())
    if args.point:
        lat, lon = (float(x) for x in args.point.split(","))
        g = tg.tract_at(lat, lon)
        if g is None:
            print(f"Point ({lat}, {lon}) is not within 1 km of any tract")
        elif g not in tg.tracts.index:
            print(f"Point ({lat}, {lon}) is in tract {g}, which has no ACS data "
                  f"(suppressed by the Census Bureau; inventory E1)")
        else:
            print(f"Point ({lat}, {lon}) is in tract {g}")
            if not args.geoid:
                args.geoid = g
    if args.geoid:
        r = tg.tract(args.geoid)
        lat, lon, src = tg.point(args.geoid)
        print(f"\nTract {args.geoid}: population {r['population']:.0f}, "
              f"density {r['pop_density']:.0f}/km2, PUMA {r['puma_id']}, "
              f"excluded: {bool(r['exclude'])} {r['exclude_reason'] or ''}")
        print(f"Representative point: ({lat:.5f}, {lon:.5f}) from {src}")
        print(f"\n{args.neighbors} nearest tracts:")
        print(tg.nearest(args.geoid, args.neighbors).to_string(index=False))
        adj = tg.adjacent(args.geoid)
        print(f"\nAdjacent tracts ({len(adj)}): {', '.join(adj) or 'none (no polygon)'}")


if __name__ == "__main__":
    main()
