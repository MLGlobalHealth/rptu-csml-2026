"""Build areas.geojson: the exact borders of the FEWS NET task areas.

Group 2 (task set: https://github.com/Asim-2000/rptu-csml-2026/tree/main/Asim)
shared only areas_simplified.geojson, which is meant for maps. For area means of
grid data they recommend the exact areas.geojson (about 100 MB, too large for
GitHub). This script rebuilds it the same way they did (cell 17 of their
notebook Data_Cleaning_Exploration_and_Country_Selection.ipynb):

1. download the FEWS NET boundary package (zip of shapefiles) of each country
   from https://fdw.fews.net/api/ipcpackage/
2. read all polygon shapefiles, keep the first shape of every fnid
3. keep only the task areas listed in areas.csv
4. save areas.geojson (exact) and, for comparison with Group 2's file,
   areas_simplified_rebuilt.geojson (simplify(0.001), as Group 2 did)

Usage (default paths are outside the repo, next to it, in ../data/):
    python data/build_areas.py
    python data/build_areas.py --areas-csv X/areas.csv --out-dir X --pkg-dir X/fewsnet_packages
"""

import argparse
import glob
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

PACKAGE_URL = "https://fdw.fews.net/api/ipcpackage/"

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR.parent / "data"          # outside the repo


def download_package(cc, pkg_dir):
    """Download and unzip the FEWS NET boundary package of one country.
    Returns the list of shapefiles, or [] if the country has no package."""
    zip_path = pkg_dir / f"{cc}.zip"
    if not zip_path.exists():
        r = requests.get(PACKAGE_URL, params={"country_code": cc}, timeout=600)
        r.raise_for_status()
        if len(r.content) < 100:
            print(cc, "no boundary package")
            return []
        zip_path.write_bytes(r.content)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(pkg_dir / cc)
    return sorted(glob.glob(str(pkg_dir / cc / "**" / "*.shp"), recursive=True))


def read_shapes(cc, shapefiles):
    """Read the polygon shapefiles of one country, as Group 2 did."""
    layers = []
    for shp in shapefiles:
        g = gpd.read_file(shp)
        g.columns = [c.lower() if c.lower() in ("fnid", "geometry") else c for c in g.columns]
        if "fnid" not in g.columns:
            continue
        g = g[g.geometry.notna() & g.geom_type.isin(["Polygon", "MultiPolygon"])]  # drop IDP point layers
        g = g.to_crs(4326) if g.crs is not None else g.set_crs(4326)
        layers.append(g[["fnid", "geometry"]])
    n = sum(len(g) for g in layers)
    print(f"{cc}: {len(shapefiles)} shapefiles, {n:,} polygons (incl. repeats across reports)")
    return layers


def main():
    parser = argparse.ArgumentParser(description="Rebuild the exact FEWS NET task area file")
    parser.add_argument("--areas-csv", type=Path, default=DATA_DIR / "task_set" / "areas.csv")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "task_set")
    parser.add_argument("--pkg-dir", type=Path, default=DATA_DIR / "fewsnet_packages")
    args = parser.parse_args()
    args.pkg_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    areas = pd.read_csv(args.areas_csv)
    print(f"task areas in {args.areas_csv.name}: {len(areas):,}")

    layers = []
    for cc in sorted(areas["country_code"].unique()):
        layers += read_shapes(cc, download_package(cc, args.pkg_dir))

    # the same fnid appears in many reports: keep its first shape (as Group 2)
    shapes = gpd.GeoDataFrame(pd.concat(layers, ignore_index=True), crs=4326).drop_duplicates("fnid")

    # keep only the task areas; every task area must have a shape
    result = areas.drop(columns="has_shape").merge(shapes, on="fnid", how="left")
    missing = result[result["geometry"].isna()]
    print(f"task areas with a shape: {len(result) - len(missing):,}, missing: {len(missing):,}")
    if len(missing):
        print(missing.groupby("country_code").size().to_string())
    result = gpd.GeoDataFrame(result[result["geometry"].notna()], geometry="geometry", crs=4326)

    exact = args.out_dir / "areas.geojson"
    result.to_file(exact, driver="GeoJSON")
    print(f"saved {exact} ({exact.stat().st_size / 1e6:.1f} MB)")

    simple = args.out_dir / "areas_simplified_rebuilt.geojson"
    result.assign(geometry=result.geometry.simplify(0.001)).to_file(simple, driver="GeoJSON")
    print(f"saved {simple} (for comparison with Group 2's areas_simplified.geojson)")


if __name__ == "__main__":
    main()
