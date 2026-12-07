#!/usr/bin/env python3
"""
MODIS MCD12C1 land cover (v061, 0.05 deg grid, IGBP) for the domain, and attachment to the pixel pairs.

MCD12C1 gives the percentage of each of the 17 IGBP classes in every 0.05 deg cell (about 3.5 x 5.5 km),
so the 500 m map does not need to be aggregated. One HDF4 file per year, about 0.3 GB.
The water fraction (class 0) is also used as the independent land mask in coverage_analysis.py.

Usage:
  python landcover_mcd12c1.py download            # downloads the latest available year (earthaccess, ~0.3 GB)
  python landcover_mcd12c1.py prepare FILE.hdf    # cuts the domain -> output/landcover_mcd12c1.npz
  python landcover_mcd12c1.py attach output/pixelpairs_SPEX_RTAP_r5.csv.gz
        # adds columns lc_* (class-group fractions, %) and lc_dominant -> *_lc.csv.gz

Reading HDF4: tries pyhdf, GDAL and netCDF4 in turn (one of them is enough).
  conda install -c conda-forge pyhdf     # simplest option if nothing works
"""
import sys
from pathlib import Path

import numpy as np

BBOX = (10.0, 45.0, 30.0, 58.0)          # W, S, E, N - as in config.json
OUT = Path("output") / "landcover_mcd12c1.npz"
RES = 0.05

# IGBP class groups (index in Land_Cover_Type_1_Percent: 0 = water, 1..16 = IGBP classes)
GROUPS = {
    "forest":    [1, 2, 3, 4, 5],          # needleleaf/broadleaf/mixed forests
    "shrub_sav": [6, 7, 8, 9],             # shrublands, savannas (marginal in the domain)
    "grass":     [10],                     # grasslands
    "wetland":   [11],
    "crop":      [12],                     # croplands
    "urban":     [13],
    "mosaic":    [14],                     # cropland/natural vegetation mosaic
    "snow":      [15],
    "barren":    [16],
    "water":     [0],
}


def cmd_download():
    import earthaccess
    earthaccess.login(persist=True)
    res = earthaccess.search_data(short_name="MCD12C1", version="061", temporal=("2019-01-01", "2026-12-31"))
    if not res:
        sys.exit("No MCD12C1 v061 granules in CMR")
    res = sorted(res, key=lambda g: g["umm"]["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"])
    last = res[-1]
    print("Latest year:", last["umm"]["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"][:4])
    files = earthaccess.download([last], local_path="landcover")
    print("Downloaded:", files)


def _read_percent(path):
    name = "Land_Cover_Type_1_Percent"
    try:
        from pyhdf.SD import SD, SDC
        return np.asarray(SD(str(path), SDC.READ).select(name)[:])
    except ImportError:
        pass
    try:
        from osgeo import gdal
        ds = gdal.Open(f'HDF4_EOS:EOS_GRID:"{path}":MOD12C1:{name}')
        if ds is None:
            raise RuntimeError("GDAL could not open the subdataset")
        a = ds.ReadAsArray()                 # (17, 3600, 7200)
        return np.moveaxis(a, 0, -1)
    except ImportError:
        pass
    import netCDF4
    with netCDF4.Dataset(path) as d:
        return np.asarray(d.variables[name][:])


def cmd_prepare(path):
    pct = _read_percent(path)                # (3600, 7200, 17), wiersz 0 = 90°N, kolumna 0 = 180°W
    if pct.shape[0] == 17:
        pct = np.moveaxis(pct, 0, -1)
    w, s, e, n = BBOX
    r0, r1 = int((90 - n) / RES), int(np.ceil((90 - s) / RES))
    c0, c1 = int((w + 180) / RES), int(np.ceil((e + 180) / RES))
    sub = pct[r0:r1, c0:c1, :].astype(np.uint8)
    lat_top = 90 - r0 * RES
    lon_left = -180 + c0 * RES
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, pct=sub, lat_top=lat_top, lon_left=lon_left, res=RES)
    print(f"Domain {sub.shape} -> {OUT}; sum of fractions (median) = {np.median(sub.sum(-1))}")


def lc_lookup(lat, lon, npz=OUT):
    z = np.load(npz)
    pct, lat_top, lon_left, res = z["pct"], float(z["lat_top"]), float(z["lon_left"]), float(z["res"])
    r = np.clip(((lat_top - np.asarray(lat)) / res).astype(int), 0, pct.shape[0] - 1)
    c = np.clip(((np.asarray(lon) - lon_left) / res).astype(int), 0, pct.shape[1] - 1)
    cell = pct[r, c, :].astype(float)
    out = {f"lc_{g}": cell[:, idx].sum(axis=1) for g, idx in GROUPS.items()}
    names = list(GROUPS)
    stack = np.vstack([out[f"lc_{g}"] for g in names]).T
    out["lc_dominant"] = np.array(names)[np.argmax(stack, axis=1)]
    out["lc_dominant_pct"] = stack.max(axis=1)
    return out


def cmd_attach(csv, npz=OUT):
    import pandas as pd
    df = pd.read_csv(csv)
    for k, v in lc_lookup(df["lat"].values, df["lon"].values, npz).items():
        df[k] = v
    out = Path(str(csv).replace(".csv.gz", "_lc.csv.gz"))
    df.to_csv(out, index=False)
    print(f"{len(df)} rows -> {out}")
    print(df["lc_dominant"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "download":
        cmd_download()
    elif cmd == "prepare":
        cmd_prepare(sys.argv[2])
    elif cmd == "attach":
        cmd_attach(sys.argv[2], *(sys.argv[3:4]))
    else:
        sys.exit(__doc__)
