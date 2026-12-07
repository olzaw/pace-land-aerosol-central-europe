#!/usr/bin/env python3
"""
PACE land aerosol products (OCI UAA, SPEXone RemoTAP, HARP2 FastMAPOL) over Central Europe:
granule search, download, collocation with AERONET, satellite-satellite pixel pairs and coverage.

Subcommands (run in this order):
  inventory  - list PACE L2 aerosol collections in CMR and select them automatically -> products.json
  granules   - granules of each product intersecting the domain (metadata only, no download)
  inspect    - download one granule per product and write its structure (variables, dimensions, flags)
  aeronet    - AERONET sites in the domain and direct-sun AOD (L1.5 or L2.0) for the period, full spectrum
  aeronet_extra - AERONET SDA (fine/coarse AOD, FMF) and inversions (SSA, microphysics)
  collocate  - download granules of the reference product and the other products, compute collocations
               with AERONET (R km, +-dt min) and satellite-satellite pixel coverage
  pixelpairs - satellite-satellite pixel pairs over the whole domain (SPEXone + HARP2/OCI within a radius),
               resumable; then `pixelpairs --merge` (analysis: pixelpairs_stats.py, pixelpairs_model.py)
  coverage   - number of valid retrievals in 0.25 deg cells for all granules (download -> count -> delete)
  summary    - summary tables -> summary.md
  extract    - (without AERONET) AOD statistics in the domain for each granule of each product
               -> extract_<product>.csv, extract_summary.md
AERONET level: a config with "aeronet_level": "AOD20" (e.g. config_l20.json) writes L2.0 data to *_l20 directories.

Requirements: python>=3.9, earthaccess, netCDF4, numpy, pandas, scipy
Earthdata login: at the first download the script asks for the Earthdata login and password and stores
them in ~/.netrc (never in this repository). Alternatively: python pace_pipeline.py login
"""
import argparse
import json
import os

# HDF5 on network drives (NAS/NFS/SMB): file locking causes "NetCDF: HDF error"
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import math
import re
import sys
import urllib.request
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Default configuration (overridden by config.json, if present)
# ----------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "bbox": [10.0, 45.0, 30.0, 58.0],          # W, S, E, N
    "start": "2024-03-05",
    "end": "2026-11-05",
    "radius_km": 25.0,                          # satellite-AERONET collocation radius
    "dt_min": 30.0,                             # AERONET time window (+-min)
    "sat_radius_km": 5.0,                       # satellite-satellite pixel pairing radius
    "min_pixels": 1,                            # min. number of valid pixels within the radius
    "aeronet_level": "AOD15",                   # AOD15 (L1.5) or AOD20 (L2.0)
    "wl_target_nm": 550.0,
    "go_threshold": 100,
    "dt_inv_min": 180,                          # time window for AERONET inversions (almucantar/hybrid)
    "aeronet_inv_levels": ["ALM15", "HYB15"],   # inversion levels (L1.5)
    # sites excluded from the analysis (mountain terrain), skipped in collocate and summary
    "exclude_sites": ["Garmisch_KIT", "Zugspitze_KIT", "Innsbruck_MUI", "KITcube_Bolzano", "KLOCX_Kolsass",
                      "Sterzing_Airfield", "Kanzelhohe_Obs", "HohenpeissenbergDWD"],
    "workdir": "output",
    # slimming after download: removes variables with dimension number_of_views (angular, ~95% of HARP2 file size)
    "slim": {"HARP2_MAPOL": ["number_of_views"]},
    "datadir": "data",
}

# Patterns for the automatic selection of collections (CMR short names, no NRT)
PRODUCT_PATTERNS = {
    "OCI_UAA":     [r"OCI", r"L2", r"AER_UAA"],
    "SPEX_RTAP":   [r"SPEX", r"L2", r"RTAP", r"LAND"],
    "SPEX_MAPOL":  [r"SPEX", r"L2", r"MAPOL", r"LAND"],
    "HARP2_MAPOL": [r"HARP2", r"L2", r"MAPOL", r"LAND"],
}

OCEAN_PATTERNS = {
    "OCI_UAA_ALL":       None,  # the same OCI product without the land mask (set below)
    "SPEX_RTAP_OCEAN":   [r"SPEX", r"L2", r"RTAP", r"OCEAN"],
    "SPEX_MAPOL_OCEAN":  [r"SPEX", r"L2", r"MAPOL", r"OCEAN"],
    "HARP2_MAPOL_OCEAN": [r"HARP2", r"L2", r"MAPOL", r"OCEAN"],
}

# Variables verified with `inspect` (11.2026); written automatically by `inventory`
KNOWN_VARS = {
    "OCI_UAA": {"aod_var": "geophysical_data/Aerosol_Optical_Depth", "wl_var": "Wavelength_Used_all",
                "qa_var": "geophysical_data/Quality_flag_Aerosol_Optical_Depth",
                "masks": [{"var": "geophysical_data/Land_Sea_Flag", "good": [1]}]},
    "SPEX_RTAP": {"aod_var": "geophysical_data/aot550", "qa_var": "diagnostic_data/quality_flag"},
    "HARP2_MAPOL": {"aod_var": "geophysical_data/aot", "wl_var": "sensor_band_parameters/wavelength",
                    "qa_var": "diagnostic_data/quality_flag"},
}

# Variable-name patterns used for guessing (verify after `inspect`)
AOD_NAME_RE = re.compile(r"(^aot$|^aod$|aot_?550|aod_?550|optical_depth)", re.I)
AOD_EXCLUDE_RE = re.compile(r"(fine|coarse|unc|err|std|small|large|abs|qa|flag|count|ratio|guess|mode\d)", re.I)
LAT_NAMES = ("latitude", "lat", "Latitude")
LON_NAMES = ("longitude", "lon", "Longitude")


def log(*a):
    print(*a, flush=True)


def load_config(path="config.json"):
    cfg = dict(DEFAULT_CONFIG)
    p = Path(path)
    if p.exists():
        cfg.update(json.loads(p.read_text()))
    Path(cfg["workdir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["datadir"]).mkdir(parents=True, exist_ok=True)
    return cfg


def load_products(cfg):
    p = Path(cfg.get("products_file") or "products.json")
    if not p.exists():
        sys.exit("products.json not found - run `inventory` first (or create the file manually).")
    return json.loads(p.read_text())


# ----------------------------------------------------------------------------
# Geometria
# ----------------------------------------------------------------------------
R_EARTH = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def to_xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def chord(km):
    return 2 * math.sin(km / (2 * R_EARTH))


def in_bbox(lat, lon, bbox):
    w, s, e, n = bbox
    return (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e)


def season(month):
    return {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}[month]


# ----------------------------------------------------------------------------
# 1. inventory
# ----------------------------------------------------------------------------
def cmd_inventory(cfg, args):
    import earthaccess
    rows = []
    for inst in ("OCI", "HARP2", "SPEXone"):
        try:
            res = earthaccess.search_datasets(instrument=inst)
        except Exception as ex:  # noqa
            log(f"  [{inst}] search error: {ex}")
            continue
        for c in res:
            umm = c["umm"]
            sn = umm.get("ShortName", "")
            if "_L2" not in sn and "_L3M" not in sn:
                continue
            rows.append({
                "instrument": inst,
                "short_name": sn,
                "version": umm.get("Version", ""),
                "title": umm.get("EntryTitle", ""),
                "nrt": "NRT" in sn,
                "aerosol": bool(re.search(r"AER|MAPOL|RTAP|UAA|AOT", sn)),
            })
    df = pd.DataFrame(rows).drop_duplicates(["short_name", "version"]).sort_values(["instrument", "short_name", "version"])
    out = Path(cfg["workdir"]) / "collections.csv"
    df.to_csv(out, index=False)
    log(f"Zapisano {len(df)} kolekcji -> {out}")
    log(df[df.aerosol & ~df.nrt].to_string(index=False))

    products = {}
    cand = df[df.aerosol & ~df.nrt & df.short_name.str.contains("_L2")]
    patterns = dict(PRODUCT_PATTERNS)
    if cfg.get("ocean"):
        patterns.update({k: v for k, v in OCEAN_PATTERNS.items() if v})
    for key, pats in patterns.items():
        m = cand[cand.short_name.apply(lambda s: all(re.search(p, s, re.I) for p in pats))]
        if m.empty:
            log(f"  [{key}] no collection found - complete products.json manually")
            continue
        m = m.assign(vnum=pd.to_numeric(m.version, errors="coerce")).sort_values("vnum")
        best = m.iloc[-1]
        products[key] = {"short_name": best.short_name, "version": str(best.version),
                         "aod_var": None, "wl_var": None, "wl_index": None,
                         "qa_var": None, "qa_good": None}
        products[key].update(KNOWN_VARS.get(key, {}))
        others = [v for v in m.version if v != best.version]
        if others:
            products[key]["other_versions"] = others
        log(f"  [{key}] -> {best.short_name} v{best.version}" + (f" (also available: {others})" if others else ""))
    if cfg.get("ocean") and "OCI_UAA" in products:
        # OCI over land and sea (without the land mask)
        products["OCI_UAA"]["masks"] = []
    pj = Path(cfg.get("products_file") or "products.json")
    if pj.exists() and not args.force:
        log(f"{pj} already exists - not overwritten (use --force). Proposal:\n{json.dumps(products, indent=2)}")
    else:
        pj.write_text(json.dumps(products, indent=2))
        log(f"Written {pj}. CHECK it before the next steps.")


# ----------------------------------------------------------------------------
# 2. granules
# ----------------------------------------------------------------------------
def _granule_rows(key, granules):
    rows = []
    for g in granules:
        umm = g["umm"]
        rdt = umm.get("TemporalExtent", {}).get("RangeDateTime", {})
        try:
            links = g.data_links(access="external")
        except Exception:  # noqa
            links = []
        size = None
        try:
            sz = getattr(g, "size", None)
            size = sz() if callable(sz) else sz
        except Exception:  # noqa
            pass
        rows.append({
            "product": key,
            "granule": umm.get("GranuleUR", ""),
            "begin": rdt.get("BeginningDateTime"),
            "end": rdt.get("EndingDateTime"),
            "size_mb": size,
            "url": links[0] if links else "",
        })
    return rows


def cmd_granules(cfg, args):
    import earthaccess
    products = load_products(cfg)
    start, end = args.start or cfg["start"], args.end or cfg["end"]
    bbox = tuple(cfg["bbox"])
    allrows = []
    for key, p in products.items():
        if args.only and key not in args.only:
            continue
        versions = [p["version"]] + (p.get("other_versions", []) if args.all_versions else [])
        for ver in versions:
            log(f"[{key}] {p['short_name']} v{ver}: searching granules {start}..{end} in {bbox}")
            gr = earthaccess.search_data(short_name=p["short_name"], version=ver,
                                         temporal=(start, end), bounding_box=bbox)
            rows = _granule_rows(key if ver == p["version"] else f"{key}_v{ver}", gr)
            log(f"    {len(rows)} granules")
            if rows:
                last = max(pd.to_datetime([r["begin"] for r in rows], utc=True))
                log(f"    last granule: {last:%Y-%m-%d %H:%M}")
            allrows += rows
            # optional: NRT granules after the last standard granule (not used in the paper)
            if args.nrt and ver == p["version"]:
                nrt_sn = p["short_name"] + "_NRT"
                t_from = (max(pd.to_datetime([r["begin"] for r in rows], utc=True)) + pd.Timedelta(minutes=1)
                          ).strftime("%Y-%m-%dT%H:%M:%S") if rows else start
                try:
                    grn = earthaccess.search_data(short_name=nrt_sn, version=ver, temporal=(t_from, end),
                                                  bounding_box=bbox)
                    rn = _granule_rows(key, grn)
                    for r in rn:
                        r["source"] = "NRT"
                    log(f"    + NRT ({nrt_sn}) from {t_from[:10]}: {len(rn)} granules")
                    allrows += rn
                except Exception as ex:  # noqa
                    log(f"    NRT ({nrt_sn}): error {ex}")
    df = pd.DataFrame(allrows)
    df["begin"] = pd.to_datetime(df["begin"], utc=True)
    df["end"] = pd.to_datetime(df["end"], utc=True)
    out = Path(cfg["workdir"]) / "granules.csv"
    df.to_csv(out, index=False)
    log(f"Zapisano {out}")
    granule_overview(cfg, df)


def granule_overview(cfg, df):
    df = df.copy()
    df["date"] = df["begin"].dt.date
    days = df.groupby("product")["date"].apply(set)
    lines = ["# Granule coverage (CMR metadata, before cloud/QA filtering)", ""]
    lines.append("| product | granules | days with granules | size [GB] |")
    lines.append("|---|---|---|---|")
    for k, g in df.groupby("product"):
        gb = pd.to_numeric(g["size_mb"], errors="coerce").sum() / 1024
        lines.append(f"| {k} | {len(g)} | {len(days[k])} | {gb:.1f} |")
    main = [k for k in days.index if "_v" not in k]
    combos = {}
    if {"OCI_UAA", "HARP2_MAPOL"} <= set(main):
        combos["OCI+HARP2"] = days["OCI_UAA"] & days["HARP2_MAPOL"]
    for sp in ("SPEX_RTAP", "SPEX_MAPOL"):
        if {"OCI_UAA", "HARP2_MAPOL", sp} <= set(main):
            combos[f"OCI+HARP2+{sp}"] = days["OCI_UAA"] & days["HARP2_MAPOL"] & days[sp]
    lines += ["", "| combination | common days |", "|---|---|"]
    for k, v in combos.items():
        lines.append(f"| {k} | {len(v)} |")
    out = Path(cfg["workdir"]) / "granules_overview.md"
    out.write_text("\n".join(lines) + "\n")
    log("\n".join(lines))


def load_granules(cfg):
    df = pd.read_csv(Path(cfg["workdir"]) / "granules.csv")
    df["begin"] = pd.to_datetime(df["begin"], utc=True, format="mixed")
    df["end"] = pd.to_datetime(df["end"], utc=True, format="mixed")
    df["mid"] = df["begin"] + (df["end"] - df["begin"]) / 2
    return df


# ----------------------------------------------------------------------------
# Download and file reading
# ----------------------------------------------------------------------------
_LOGGED_IN = False


def ensure_login():
    """Earthdata login: EARTHDATA_USERNAME/PASSWORD environment variables, ~/.netrc or a terminal prompt.
    persist=True stores the credentials in ~/.netrc (Windows: %USERPROFILE%\\_netrc), so the prompt appears only once."""
    global _LOGGED_IN
    if _LOGGED_IN:
        return
    import earthaccess
    auth = earthaccess.login(persist=True)
    if not getattr(auth, "authenticated", True):
        sys.exit("Earthdata login failed - check the login/password at https://urs.earthdata.nasa.gov")
    _LOGGED_IN = True


def local_path(cfg, product, url):
    return Path(cfg["datadir"]) / product / Path(url).name


def ensure_local(cfg, product, url):
    lp = local_path(cfg, product, url)
    if lp.exists() and lp.stat().st_size > 0:
        return lp
    import earthaccess
    ensure_login()
    lp.parent.mkdir(parents=True, exist_ok=True)
    earthaccess.download([url], local_path=str(lp.parent))
    if not lp.exists():
        raise FileNotFoundError(f"Download failed: {url}")
    drop_dims = (cfg.get("slim") or {}).get(product)
    if drop_dims:
        try:
            slim_file(lp, drop_dims)
        except Exception as ex:  # noqa
            log(f"   slimming error {lp.name}: {ex} - downloading again")
            lp.unlink(missing_ok=True)
            lp.with_suffix(".slim.tmp").unlink(missing_ok=True)
            earthaccess.download([url], local_path=str(lp.parent))
            slim_file(lp, drop_dims)
    return lp


def slim_file(path, drop_dims):
    """Rewrites a netCDF file without the variables that have any of the drop_dims dimensions (compressed)."""
    import netCDF4
    tmp = path.with_suffix(".slim.tmp")
    with netCDF4.Dataset(path) as src, netCDF4.Dataset(tmp, "w", format="NETCDF4") as dst:
        def copy(gs, gd):
            gd.setncatts({a: gs.getncattr(a) for a in gs.ncattrs()})
            for dn, d in gs.dimensions.items():
                if dn not in drop_dims:
                    gd.createDimension(dn, None if d.isunlimited() else len(d))
            for vn, v in gs.variables.items():
                if any(dd in drop_dims for dd in v.dimensions):
                    continue
                fill = v.getncattr("_FillValue") if "_FillValue" in v.ncattrs() else None
                nv = gd.createVariable(vn, v.datatype, v.dimensions, zlib=True, complevel=4, fill_value=fill)
                nv.setncatts({a: v.getncattr(a) for a in v.ncattrs() if a != "_FillValue"})
                v.set_auto_maskandscale(False)
                nv.set_auto_maskandscale(False)
                nv[:] = v[:]
            for gn, sub in gs.groups.items():
                copy(sub, gd.createGroup(gn))
        copy(src, dst)
    # check that the slimmed file can be opened and read
    with netCDF4.Dataset(tmp) as chk:
        latp, _ = find_latlon(chk)
        if latp is None:
            raise IOError(f"Slimmed file {tmp.name} has no lat/lon")
        get_var(chk, latp)[0, 0]
    before = path.stat().st_size
    tmp.replace(path)
    log(f"   odchudzono {path.name}: {before/1e6:.0f} -> {path.stat().st_size/1e6:.0f} MB")


def walk_vars(grp, prefix=""):
    for name, v in grp.variables.items():
        yield (prefix + name, v)
    for gname, sub in grp.groups.items():
        yield from walk_vars(sub, prefix + gname + "/")


def get_var(ds, path):
    parts = path.split("/")
    g = ds
    for p in parts[:-1]:
        g = g.groups[p]
    return g.variables[parts[-1]]


def find_latlon(ds):
    lat = lon = None
    for path, v in walk_vars(ds):
        nm = path.split("/")[-1]
        if lat is None and nm in LAT_NAMES and v.ndim == 2:
            lat = path
        if lon is None and nm in LON_NAMES and v.ndim == 2:
            lon = path
    return lat, lon


def guess_aod_var(ds):
    best = None
    for path, v in walk_vars(ds):
        nm = path.split("/")[-1]
        ln = getattr(v, "long_name", "")
        if v.ndim < 2 or not AOD_NAME_RE.search(nm):
            continue
        if AOD_EXCLUDE_RE.search(nm) or AOD_EXCLUDE_RE.search(ln):
            continue
        txt = (nm + " " + ln).lower()
        score = (2 if "land" in txt else 0) - (3 if "ocean" in txt and "land" not in txt else 0) \
            + (1 if v.ndim == 3 else 0)
        if best is None or score > best[0]:
            best = (score, path)
    return best[1] if best else None


def find_wavelength(ds, var, cfg_wl_var=None):
    """Wavelengths of the third dimension of a variable: first a 1D variable named like the dimension, then 'wavelength' of that length."""
    if cfg_wl_var:
        return np.asarray(get_var(ds, cfg_wl_var)[:], dtype=float)
    if var.ndim < 3:
        return None
    dim = var.dimensions[2]
    cands = [(path, v) for path, v in walk_vars(ds) if v.ndim == 1]
    for path, v in cands:
        if path.split("/")[-1] == dim and v.dimensions[0] == dim:
            return np.asarray(v[:], dtype=float)
    for path, v in cands:
        if v.dimensions[0] == dim and "wavelength" in path.lower():
            return np.asarray(v[:], dtype=float)
    for path, v in cands:
        if "wavelength" in path.lower() and len(v) == var.shape[2]:
            return np.asarray(v[:], dtype=float)
    return None


def _read_extra(ds, name, spec, shape2d):
    """Returns {column: 2D array} for one additional variable.
    spec: {"var": path, "wl": [nm, ...]} for spectral variables,
          {"var": path, "reduce": "mean"|"min"|"max"} for variables with a third dimension (e.g. viewing angles),
          {"var": path} for 2D variables."""
    v = get_var(ds, spec["var"])
    data = np.ma.filled(v[:].astype(float), np.nan)
    out = {}
    if data.ndim == 2:
        out[name] = data
    elif data.ndim == 3:
        if spec.get("wl"):
            wl = find_wavelength(ds, v, spec.get("wl_var"))
            if wl is None:
                raise KeyError(f"{spec['var']}: no wavelengths")
            for target in spec["wl"]:
                idx = int(np.nanargmin(np.abs(wl - target)))
                if abs(wl[idx] - target) > spec.get("wl_tol", 15):
                    continue  # no band nearby
                out[f"{name}_{int(round(target))}"] = data[:, :, idx]
        else:
            fn = {"mean": np.nanmean, "min": np.nanmin, "max": np.nanmax}[spec.get("reduce", "mean")]
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    out[name] = fn(data, axis=2)
    else:
        raise ValueError(f"{spec['var']}: unsupported number of dimensions {data.ndim}")
    for k, a in out.items():
        if a.shape != shape2d:
            raise ValueError(f"{spec['var']}: shape {a.shape} != {shape2d}")
    return out


_EXTRA_WARNED = set()


def read_product(path, pcfg, cfg, with_extras=True):
    """Returns (lat, lon, aod, extras, wl_used, aod_var): 1D arrays of the valid pixels only.
    extras: {column_name: 1D array} from the variables in pcfg["extra_vars"]."""
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_maskandscale(True)
        latp, lonp = find_latlon(ds)
        if latp is None:
            raise KeyError(f"Brak lat/lon w {path}")
        lat = np.ma.filled(get_var(ds, latp)[:].astype(float), np.nan)
        lon = np.ma.filled(get_var(ds, lonp)[:].astype(float), np.nan)
        aodp = pcfg.get("aod_var") or guess_aod_var(ds)
        if aodp is None:
            raise KeyError(f"Could not guess the AOD variable in {path}; set aod_var in products.json")
        v = get_var(ds, aodp)
        data = v[:]
        wl_used = None
        if data.ndim == 3:
            idx = pcfg.get("wl_index")
            if idx is None:
                wl = find_wavelength(ds, v, pcfg.get("wl_var"))
                if wl is None:
                    raise KeyError(f"{aodp}: unknown wavelengths; set wl_index or wl_var")
                idx = int(np.nanargmin(np.abs(wl - cfg["wl_target_nm"])))
                wl_used = float(wl[idx])
            data = data[:, :, idx]
        aod = np.ma.filled(data.astype(float), np.nan)
        if lat.shape != aod.shape:
            raise ValueError(f"Shape of lat {lat.shape} != AOD {aod.shape} in {path}")
        good = np.isfinite(aod) & np.isfinite(lat) & np.isfinite(lon) & (aod > -0.05) & (aod < 5)
        if pcfg.get("qa_var"):
            qa = np.ma.filled(get_var(ds, pcfg["qa_var"])[:], -9999)
            qg = pcfg.get("qa_good")
            if isinstance(qg, list):
                good &= np.isin(qa, qg)
            elif isinstance(qg, dict) and "min" in qg:
                good &= qa >= qg["min"]
        for mk in pcfg.get("masks") or []:   # additional masks, e.g. land only: {"var": ..., "good": [1]}
            mv = np.ma.filled(get_var(ds, mk["var"])[:], -9999)
            good &= np.isin(mv, mk["good"])
        extras = {}
        if with_extras:
            for name, spec in (pcfg.get("extra_vars") or {}).items():
                try:
                    for col, arr in _read_extra(ds, name, spec, aod.shape).items():
                        extras[col] = arr[good]
                except Exception as ex:  # noqa
                    key = (pcfg.get("short_name"), name)
                    if key not in _EXTRA_WARNED:
                        log(f"   warning: additional variable {name} ({spec.get('var')}) skipped: {ex}")
                        _EXTRA_WARNED.add(key)
    return lat[good], lon[good], aod[good], extras, wl_used, aodp


def read_aod(path, pcfg, cfg):
    """Backward compatibility: (lat, lon, aod, wl_used, aod_var) without additional variables."""
    lat, lon, aod, _, wl, aodp = read_product(path, pcfg, cfg, with_extras=False)
    return lat, lon, aod, wl, aodp


# ----------------------------------------------------------------------------
# 3. inspect
# ----------------------------------------------------------------------------
def cmd_inspect(cfg, args):
    import netCDF4
    products = load_products(cfg)
    gdf = load_granules(cfg)
    out_lines = []
    for key, p in products.items():
        g = gdf[gdf["product"] == key]
        if g.empty:
            continue
        # a summer granule (better chance of cloud-free pixels), middle of the period
        summer = g[g["begin"].dt.month.isin([6, 7, 8])]
        row = (summer if not summer.empty else g).iloc[len(summer if not summer.empty else g) // 2]
        lp = ensure_local(cfg, key, row["url"])
        out_lines.append(f"\n===== {key}: {lp.name} =====")
        with netCDF4.Dataset(lp) as ds:
            for path, v in walk_vars(ds):
                attrs = {a: getattr(v, a) for a in ("long_name", "units", "flag_meanings", "flag_values",
                                                     "valid_min", "valid_max") if hasattr(v, a)}
                out_lines.append(f"{path} {v.dimensions} {v.shape} {v.dtype} {attrs}")
            out_lines.append(f"-- guessed AOD variable: {p.get('aod_var') or guess_aod_var(ds)}")
            out_lines.append(f"-- lat/lon: {find_latlon(ds)}")
        try:
            lat, lon, aod, wl, aodp = read_aod(lp, p, cfg)
            m = in_bbox(lat, lon, cfg["bbox"])
            out_lines.append(f"-- {aodp} @ {wl} nm: valid pixels {len(aod)}, in the domain {m.sum()}, "
                             f"mediana AOD {np.nanmedian(aod) if len(aod) else float('nan'):.3f}")
        except Exception as ex:  # noqa
            out_lines.append(f"-- ERROR reading AOD: {ex}")
    out = Path(cfg["workdir"]) / "inspect.txt"
    out.write_text("\n".join(out_lines) + "\n")
    log(f"Written {out} - review and, if needed, correct aod_var / wl_index / qa_var in products.json")



# ----------------------------------------------------------------------------
# 3b. qastats - distribution of quality-flag values in the domain (on downloaded files)
# ----------------------------------------------------------------------------
def cmd_qastats(cfg, args):
    import netCDF4
    products = load_products(cfg)
    for key in (args.only or list(products)):
        p = dict(products[key])
        files = sorted((Path(cfg["datadir"]) / key).glob("*.nc"))[: args.n]
        if not files:
            log(f"[{key}] no downloaded files in {cfg['datadir']}/{key}")
            continue
        qav = args.qa_var.get(key) if args.qa_var else None
        qav = qav or p.get("qa_var")
        if not qav:
            log(f"[{key}] no qa_var - set it in products.json"); continue
        p["qa_var"] = None  # count without the QA filter
        recs = []
        for f in files:
            with netCDF4.Dataset(f) as ds:
                latp, lonp = find_latlon(ds)
                qa = np.ma.filled(get_var(ds, qav)[:], -9999)
            try:
                p2 = dict(p); p2["masks"] = (p.get("masks") or []) + [{"var": qav, "good": list(np.unique(qa))}]
                # read AOD and QA on the same pixels
                with netCDF4.Dataset(f) as ds:
                    lat = np.ma.filled(get_var(ds, latp)[:].astype(float), np.nan)
                    lon = np.ma.filled(get_var(ds, lonp)[:].astype(float), np.nan)
                    aodp = p.get("aod_var") or guess_aod_var(ds)
                    v = get_var(ds, aodp); d = v[:]
                    if d.ndim == 3:
                        idx = p.get("wl_index")
                        if idx is None:
                            wl = find_wavelength(ds, v, p.get("wl_var"))
                            idx = int(np.nanargmin(np.abs(wl - cfg["wl_target_nm"])))
                        d = d[:, :, idx]
                    aod = np.ma.filled(d.astype(float), np.nan)
                    ok = np.isfinite(aod) & in_bbox(lat, lon, cfg["bbox"])
                    for mk in p.get("masks") or []:
                        ok &= np.isin(np.ma.filled(get_var(ds, mk["var"])[:], -9999), mk["good"])
                recs.append(pd.DataFrame({"qa": qa[ok].ravel(), "aod": aod[ok].ravel()}))
            except Exception as ex:  # noqa
                log(f"   {f.name}: {ex}")
        if not recs:
            continue
        df = pd.concat(recs)
        t = df.groupby("qa")["aod"].agg(["count", "median", "mean"])
        t["frac"] = t["count"] / t["count"].sum()
        log(f"\n[{key}] {qav} - pixels with valid AOD in the domain, {len(files)} files:")
        log(t.round(3).to_string())


# ----------------------------------------------------------------------------
# 4. aeronet
# ----------------------------------------------------------------------------
AERONET_SITES_URL = "https://aeronet.gsfc.nasa.gov/aeronet_locations_v3.txt"
AERONET_DATA_URL = ("https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3?site={site}"
                    "&year={y1}&month={m1}&day={d1}&year2={y2}&month2={m2}&day2={d2}"
                    "&{level}=1&AVG=10&if_no_html=1")


AERONET_SDA_URL = ("https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3?site={site}"
                   "&year={y1}&month={m1}&day={d1}&year2={y2}&month2={m2}&day2={d2}"
                   "&{sda_level}=1&AVG=10&if_no_html=1")
AERONET_INV_URL = ("https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_inv_v3?site={site}"
                   "&year={y1}&month={m1}&day={d1}&year2={y2}&month2={m2}&day2={d2}"
                   "&product=ALL&{level}=1&AVG=10&if_no_html=1")


def _http_text(url):
    req = urllib.request.Request(url, headers={"User-Agent": "pace-land-aerosol/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode("utf-8", errors="replace")


def _aeronet_table(text):
    """Common parser of AERONET v3 responses: finds the header row and the date/time columns."""
    lines = text.splitlines()
    hdr = None
    for i, l in enumerate(lines):
        low = l.lower()
        if ("date" in low and "time" in low and "," in l and
                (l.startswith("AERONET_Site") or l.startswith("Site") or l.lower().startswith("date"))):
            hdr = i
            break
    if hdr is None:
        return pd.DataFrame()
    df = pd.read_csv(StringIO("\n".join(lines[hdr:])), na_values=[-999, -999.0, "-999", "-999.000000", -100],
                     low_memory=False)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    dcol = next(c for c in df.columns if re.match(r"date", c, re.I))
    tcol = next(c for c in df.columns if re.match(r"time", c, re.I))
    t = pd.to_datetime(df[dcol].astype(str) + " " + df[tcol].astype(str),
                       format="%d:%m:%Y %H:%M:%S", utc=True, errors="coerce")
    df = pd.concat([df, t.rename("time")], axis=1)   # avoids the fragmentation warning (wide AERONET tables)
    return df.dropna(subset=["time"])


AERONET_AOD_WL = [340, 380, 440, 500, 675, 870, 1020, 1640]


def parse_aeronet(text):
    df = _aeronet_table(text)
    if df.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"time": df["time"]})
    for w in AERONET_AOD_WL:
        c = f"AOD_{w}nm"
        if c in df:
            out[f"aod{w}"] = pd.to_numeric(df[c], errors="coerce")
    out["ae440_870"] = pd.to_numeric(df.get("440-870_Angstrom_Exponent"), errors="coerce")
    out["ae440_675"] = pd.to_numeric(df.get("440-675_Angstrom_Exponent"), errors="coerce")
    out["aod550"] = out["aod500"] * (550.0 / 500.0) ** (-out["ae440_870"])
    return out.dropna(subset=["aod550"])


# SDA (spectral deconvolution): fine/coarse AOD and FMF at 500 nm
def parse_sda(text):
    df = _aeronet_table(text)
    if df.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"time": df["time"]})
    pats = {"sda_aod500": r"^Total_AOD_500nm", "sda_fine500": r"^Fine_Mode_AOD_500nm",
            "sda_coarse500": r"^Coarse_Mode_AOD_500nm", "sda_fmf500": r"^FineModeFraction_500nm"}
    for k, pat in pats.items():
        c = next((c for c in df.columns if re.match(pat, c)), None)
        if c:
            out[k] = pd.to_numeric(df[c], errors="coerce")
    return out.dropna(subset=[c for c in out.columns if c != "time"], how="all")


# Inwersje (almukantar / hybryda) – wybrane parametry
INV_PATTERNS = {
    r"^Single_Scattering_Albedo\[(\d+)nm\]": "inv_ssa{}",
    r"^Absorption_AOD\[(\d+)nm\]": "inv_aaod{}",
    r"^Refractive_Index-Real_Part\[(\d+)nm\]": "inv_mr{}",
    r"^Refractive_Index-Imaginary_Part\[(\d+)nm\]": "inv_mi{}",
    r"^AOD_Extinction-Total\[(\d+)nm\]": "inv_aod{}",
    r"^AOD_Extinction-Fine\[(\d+)nm\]": "inv_aodf{}",
}
INV_SCALARS = {"REff-F": "inv_reff_f", "REff-C": "inv_reff_c", "VolC-F": "inv_volc_f", "VolC-C": "inv_volc_c",
               "Sphericity_Factor(%)": "inv_sph", "Extinction_Angstrom_Exponent_440-870nm-Total": "inv_ae440_870"}


def parse_inv(text, level):
    df = _aeronet_table(text)
    if df.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"time": df["time"]})
    for c in df.columns:
        for pat, fmt in INV_PATTERNS.items():
            m = re.match(pat, c)
            if m:
                out[fmt.format(m.group(1))] = pd.to_numeric(df[c], errors="coerce")
        if c in INV_SCALARS:
            out[INV_SCALARS[c]] = pd.to_numeric(df[c], errors="coerce")
    out["inv_level"] = level
    return out


def _l20(cfg):
    return str(cfg.get("aeronet_level", "AOD15")).upper() == "AOD20"


def aer_path(cfg, name):
    """Level-dependent AERONET directory/file: suffix _l20 for L2.0 (L1.5 unchanged)."""
    sfx = "_l20" if _l20(cfg) else ""
    if name.endswith(".csv"):
        return Path(cfg["workdir"]) / name.replace(".csv", f"{sfx}.csv")
    return Path(cfg["workdir"]) / f"{name}{sfx}"


def cmd_aeronet(cfg, args):
    w, s, e, n = cfg["bbox"]
    txt = _http_text(AERONET_SITES_URL)
    lines = txt.splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.lower().startswith("site_name"))
    sites = pd.read_csv(StringIO("\n".join(lines[hdr:])))
    sites.columns = ["site", "lon", "lat", "elev"][:len(sites.columns)] + list(sites.columns[4:])
    sites = sites[(sites.lat >= s) & (sites.lat <= n) & (sites.lon >= w) & (sites.lon <= e)]
    log(f"AERONET sites in the domain (all historical): {len(sites)}")
    t1, t2 = pd.Timestamp(cfg["start"]), pd.Timestamp(cfg["end"])
    outdir = aer_path(cfg, "aeronet")
    outdir.mkdir(exist_ok=True)
    log(f"Poziom AERONET: {cfg['aeronet_level']} -> {outdir}")
    keep = []
    for _, r in sites.iterrows():
        f = outdir / f"{r.site}.csv"
        if not f.exists() or args.refresh:
            url = AERONET_DATA_URL.format(site=r.site, y1=t1.year, m1=t1.month, d1=t1.day,
                                          y2=t2.year, m2=t2.month, d2=t2.day, level=cfg["aeronet_level"])
            try:
                raw = _http_text(url)
                df = parse_aeronet(raw)
            except Exception as ex:  # noqa
                log(f"  {r.site}: error {ex}")
                continue
            if df.empty:
                # raw response kept for diagnostics (usually: no data in the period)
                (outdir / f"_raw_{r.site}.txt").write_text(raw[:5000])
                df = pd.DataFrame(columns=["time", "aod500", "ae440_870", "aod550"])
            df.to_csv(f, index=False)
        try:
            df = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            df = pd.DataFrame()
        if df.empty:
            log(f"  {r.site}: no measurements in the period")
        else:
            keep.append({"site": r.site, "lat": r.lat, "lon": r.lon, "elev": r.elev, "n_obs": len(df),
                         "n_days": pd.to_datetime(df["time"]).dt.date.nunique()})
            log(f"  {r.site}: {len(df)} measurements, {keep[-1]['n_days']} days")
    if not keep:
        sys.exit("No site has measurements - check output/aeronet/_raw_*.txt.")
    sdf = pd.DataFrame(keep).sort_values("n_days", ascending=False)
    sdf.to_csv(aer_path(cfg, "aeronet_sites.csv"), index=False)
    log(f"Active sites in the period: {len(sdf)} -> {aer_path(cfg, 'aeronet_sites.csv').name}")


def cmd_aeronet_extra(cfg, args):
    """Downloads AERONET SDA (FMF) and inversions for the sites in aeronet_sites.csv."""
    sdf = pd.read_csv(aer_path(cfg, "aeronet_sites.csv"))
    sdf = sdf[~sdf.site.isin(cfg.get("exclude_sites") or [])]
    sda_level = "SDA20" if _l20(cfg) else "SDA15"
    t1, t2 = pd.Timestamp(cfg["start"]), pd.Timestamp(cfg["end"])
    kw = dict(y1=t1.year, m1=t1.month, d1=t1.day, y2=t2.year, m2=t2.month, d2=t2.day)
    for sub in ("aeronet_sda", "aeronet_inv"):
        aer_path(cfg, sub).mkdir(exist_ok=True)
    for site in sdf.site:
        # SDA
        f = aer_path(cfg, "aeronet_sda") / f"{site}.csv"
        if not f.exists() or args.refresh:
            try:
                raw = _http_text(AERONET_SDA_URL.format(site=site, sda_level=sda_level, **kw))
                d = parse_sda(raw)
                if d.empty:
                    (f.parent / f"_raw_{site}.txt").write_text(raw[:5000])
                d.to_csv(f, index=False)
            except Exception as ex:  # noqa
                log(f"  {site} SDA: error {ex}")
        # inwersje
        f2 = aer_path(cfg, "aeronet_inv") / f"{site}.csv"
        if not f2.exists() or args.refresh:
            parts = []
            levs = cfg.get("aeronet_inv_levels", ["ALM15", "HYB15"])
            if _l20(cfg):
                levs = [l.replace("15", "20") for l in levs]
            for lev in levs:
                try:
                    raw = _http_text(AERONET_INV_URL.format(site=site, level=lev, **kw))
                    d = parse_inv(raw, lev)
                    if d.empty:
                        (f2.parent / f"_raw_{site}_{lev}.txt").write_text(raw[:5000])
                    else:
                        parts.append(d)
                except Exception as ex:  # noqa
                    log(f"  {site} {lev}: error {ex}")
            (pd.concat(parts) if parts else pd.DataFrame(columns=["time"])).to_csv(f2, index=False)
        n1 = len(_read_csv_safe(f)); n2 = len(_read_csv_safe(f2))
        log(f"  {site}: SDA {n1}, inwersje {n2}")
    log("Done. If all counts are 0, check aeronet_sda/_raw_*.txt and aeronet_inv/_raw_*.txt")


def _read_csv_safe(f):
    try:
        d = pd.read_csv(f)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()
    if "time" in d and len(d):
        d["time"] = pd.to_datetime(d["time"], utc=True, format="mixed")
    return d


def load_aeronet(cfg):
    sdf = pd.read_csv(aer_path(cfg, "aeronet_sites.csv"))
    log(f"AERONET: {cfg.get('aeronet_level', 'AOD15')}")
    excl = set(cfg.get("exclude_sites") or [])
    if excl:
        log(f"Excluded sites: {sorted(excl & set(sdf.site))}")
    sdf = sdf[~sdf.site.isin(excl)].reset_index(drop=True)
    data, sda, inv = {}, {}, {}
    for s in sdf.site:
        data[s] = _read_csv_safe(aer_path(cfg, "aeronet") / f"{s}.csv")
        sda[s] = _read_csv_safe(aer_path(cfg, "aeronet_sda") / f"{s}.csv")
        inv[s] = _read_csv_safe(aer_path(cfg, "aeronet_inv") / f"{s}.csv")
    if not any(len(v) for v in sda.values()):
        log("No SDA data (run `aeronet_extra` if AERONET FMF is needed)")
    if not any(len(v) for v in inv.values()):
        log("No AERONET inversions (run `aeronet_extra` if SSA/microphysics are needed)")
    return sdf, data, sda, inv


# ----------------------------------------------------------------------------
# 5. collocate
# ----------------------------------------------------------------------------
def overlapping(gdf, product, t0, t1, min_overlap_s=30):
    """Granules of a product overlapping [t0, t1] in time by at least min_overlap_s
    (PACE granules share a common 5-min grid, so this is usually exactly one granule;
    adjacent granules touching only at the edge are skipped)."""
    g = gdf[gdf["product"] == product]
    ov = (np.minimum(g["end"], t1) - np.maximum(g["begin"], t0)).dt.total_seconds()
    return g[ov >= min_overlap_s]


def stats_near(lat, lon, aod, slat, slon, r_km, extras=None):
    """Number of pixels, mean and SD of AOD within the radius, and means of the additional variables over the same pixels."""
    ex = {}
    if len(aod) == 0:
        return 0, np.nan, np.nan, {k: np.nan for k in (extras or {})}
    m = haversine_km(lat, lon, slat, slon) <= r_km
    if not m.any():
        return 0, np.nan, np.nan, {k: np.nan for k in (extras or {})}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, a in (extras or {}).items():
            ex[k] = float(np.nanmean(a[m])) if np.isfinite(a[m]).any() else np.nan
    return int(m.sum()), float(np.nanmean(aod[m])), float(np.nanstd(aod[m])), ex


def aeronet_window(df, t, dt, prefix=""):
    """Means of the AERONET columns within +-dt; returns (n, dict)."""
    if df is None or not len(df):
        return 0, {}
    w = df[(df["time"] >= t - dt) & (df["time"] <= t + dt)]
    cols = [c for c in df.columns if c not in ("time", "inv_level")]
    if not len(w):
        return 0, {}
    return len(w), {prefix + c: pd.to_numeric(w[c], errors="coerce").mean() for c in cols}


def aeronet_nearest(df, t, dt):
    """Inversion closest in time within +-dt; returns a dict with dt_min."""
    if df is None or not len(df):
        return {}
    d = (df["time"] - t).abs()
    i = d.idxmin()
    if d[i] > dt:
        return {}
    row = df.loc[i]
    out = {c: row[c] for c in df.columns if c != "time"}
    out["inv_dt_min"] = (row["time"] - t).total_seconds() / 60
    return out


def acquire_lock(cfg, name):
    lf = Path(cfg["workdir"]) / f"{name}.lock"
    if lf.exists():
        try:
            pid = int(lf.read_text().strip())
            os.kill(pid, 0)
            sys.exit(f"Another process is running (PID {pid}) - {lf}. Stop it or remove the lock file.")
        except (ValueError, ProcessLookupError):
            pass  # stale lock of a finished process
        except PermissionError:
            sys.exit(f"Lock file {lf} belongs to another user.")
    lf.write_text(str(os.getpid()))
    import atexit
    atexit.register(lambda: lf.unlink(missing_ok=True))


def append_csv_aligned(path, df):
    """Appends rows to a CSV; if new columns appear, rewrites the file with the extended header."""
    if not path.exists():
        df.to_csv(path, index=False)
        return
    with open(path) as fh:
        header = fh.readline().strip().split(",")
    new_cols = [c for c in df.columns if c not in header]
    if new_cols:
        old = pd.read_csv(path)
        pd.concat([old, df], ignore_index=True).to_csv(path, index=False)
    else:
        df.reindex(columns=header).to_csv(path, mode="a", header=False, index=False)


def cmd_collocate(cfg, args):
    from scipy.spatial import cKDTree
    acquire_lock(cfg, "download")
    products = load_products(cfg)
    gdf = load_granules(cfg)
    sdf, aer, sda, inv = load_aeronet(cfg)
    ref = args.ref
    others = [k for k in products if k != ref and (not args.others or k in args.others)]
    refg = gdf[gdf["product"] == ref].sort_values("begin")
    if args.start:
        refg = refg[refg["begin"] >= pd.Timestamp(args.start, tz="UTC")]
    if args.end:
        refg = refg[refg["begin"] <= pd.Timestamp(args.end, tz="UTC")]
    log(f"Reference: {ref}, granules: {len(refg)}; others: {others}")

    tag = args.tag or ref
    mfile = Path(cfg["workdir"]) / f"matchups_{tag}.csv"
    sfile = Path(cfg["workdir"]) / f"satsat_{tag}.csv"
    done = set()
    if args.restart:
        for f in (mfile, sfile):
            f.unlink(missing_ok=True)
    elif sfile.exists():
        done = set(pd.read_csv(sfile)["ref_granule"])
    R, dt = cfg["radius_km"], pd.Timedelta(minutes=cfg["dt_min"])
    dt_inv = pd.Timedelta(minutes=cfg.get("dt_inv_min", 180))
    ch = chord(cfg["sat_radius_km"])
    site_xyz = to_xyz(sdf.lat.values, sdf.lon.values)

    for i, (_, rg) in enumerate(refg.iterrows()):
        if rg["granule"] in done:
            continue
        log(f"[{i+1}/{len(refg)}] {rg['granule']}")
        try:
            lp = ensure_local(cfg, ref, rg["url"])
            rlat, rlon, raod, rex, _, _ = read_product(lp, products[ref], cfg)
        except Exception as ex:  # noqa
            log(f"   skipping (ref): {ex}")
            continue
        dom = in_bbox(rlat, rlon, cfg["bbox"])
        rlat, rlon, raod = rlat[dom], rlon[dom], raod[dom]
        rex = {k: v[dom] for k, v in rex.items()}

        # the other products from the same overpass
        oth = {}
        for k in others:
            parts = []
            for _, og in overlapping(gdf, k, rg["begin"], rg["end"]).iterrows():
                try:
                    lpo = ensure_local(cfg, k, og["url"])
                    la, lo, ao, exo, _, _ = read_product(lpo, products[k], cfg)
                    m = in_bbox(la, lo, cfg["bbox"])
                    parts.append((la[m], lo[m], ao[m], {c: a[m] for c, a in exo.items()}))
                except Exception as ex:  # noqa
                    log(f"   skipping ({k}): {ex}")
            if parts:
                cols = sorted(set.intersection(*[set(p[3]) for p in parts]))
                oth[k] = (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                          np.concatenate([p[2] for p in parts]),
                          {c: np.concatenate([p[3][c] for p in parts]) for c in cols})
            else:
                oth[k] = (np.array([]), np.array([]), np.array([]), {})

        # satellite-satellite: reference pixels with a valid pixel of another product within sat_radius
        ss = {"ref_granule": rg["granule"], "time": rg["mid"], "n_ref_valid": len(raod)}
        has = []
        if len(raod):
            rx = to_xyz(rlat, rlon)
            for k, (la, lo, ao, _) in oth.items():
                if len(ao):
                    tree = cKDTree(to_xyz(la, lo))
                    dist, _ = tree.query(rx, k=1, distance_upper_bound=ch)
                    h = np.isfinite(dist)
                else:
                    h = np.zeros(len(raod), bool)
                ss[f"n_with_{k}"] = int(h.sum())
                has.append(h)
            ss["n_with_all"] = int(np.logical_and.reduce(has).sum()) if has else 0
        else:
            for k in oth:
                ss[f"n_with_{k}"] = 0
            ss["n_with_all"] = 0
        pd.DataFrame([ss]).to_csv(sfile, mode="a", header=not sfile.exists(), index=False)

        # satelita–AERONET
        rows = []
        if len(raod):
            tree_r = cKDTree(to_xyz(rlat, rlon))
            near_sites = [j for j, lst in enumerate(tree_r.query_ball_point(site_xyz, chord(R))) if lst]
        else:
            near_sites = []
        for j in near_sites:
            s = sdf.iloc[j]
            n_r, m_r, sd_r, ex_r = stats_near(rlat, rlon, raod, s.lat, s.lon, R, rex)
            if n_r < cfg["min_pixels"]:
                continue
            na, aw = aeronet_window(aer[s.site], rg["mid"], dt, prefix="aeronet_")
            row = {"ref_granule": rg["granule"], "time": rg["mid"], "site": s.site,
                   "n_aeronet": na, "aeronet_aod550": aw.get("aeronet_aod550", np.nan),
                   f"n_{ref}": n_r, f"aod_{ref}": m_r, f"sd_{ref}": sd_r}
            row.update({f"{ref}_{c}": v for c, v in ex_r.items()})
            for k, (la, lo, ao, exo) in oth.items():
                n_o, m_o, sd_o, ex_o = stats_near(la, lo, ao, s.lat, s.lon, R, exo)
                row.update({f"n_{k}": n_o, f"aod_{k}": m_o, f"sd_{k}": sd_o})
                row.update({f"{k}_{c}": v for c, v in ex_o.items()})
            row.update({c: v for c, v in aw.items() if c != "aeronet_aod550"})
            ns, sw = aeronet_window(sda.get(s.site), rg["mid"], dt, prefix="aeronet_")
            row["n_aeronet_sda"] = ns
            row.update(sw)
            row.update({f"aeronet_{c}": v for c, v in aeronet_nearest(inv.get(s.site), rg["mid"], dt_inv).items()})
            rows.append(row)
        if rows:
            append_csv_aligned(mfile, pd.DataFrame(rows))
            log(f"   collocations at sites: {[r['site'] for r in rows]}")
        if args.delete:
            for p in Path(cfg["datadir"]).rglob("*.nc"):
                p.unlink()
    log(f"Done -> {mfile}, {sfile}")


# ----------------------------------------------------------------------------
# 5b. pixelpairs - satellite-satellite comparison at pixel level
# ----------------------------------------------------------------------------
def _neigh_stats(tree, xyz_ref, aod, extras, ch, prefix):
    """For each reference pixel: mean/SD/number of pixels of another product within the radius (chord ch)."""
    n = len(xyz_ref)
    out = {f"n_{prefix}": np.zeros(n, int), f"aod_{prefix}": np.full(n, np.nan), f"sd_{prefix}": np.full(n, np.nan)}
    cols = {f"{prefix}_{c}": np.full(n, np.nan) for c in extras}
    if tree is None:
        out.update(cols)
        return out
    lists = tree.query_ball_point(xyz_ref, ch)
    for i, idx in enumerate(lists):
        if not idx:
            continue
        out[f"n_{prefix}"][i] = len(idx)
        a = aod[idx]
        out[f"aod_{prefix}"][i] = np.nanmean(a)
        out[f"sd_{prefix}"][i] = np.nanstd(a) if len(idx) > 1 else 0.0
        for c, arr in extras.items():
            v = arr[idx]
            if np.isfinite(v).any():
                cols[f"{prefix}_{c}"][i] = np.nanmean(v)
    out.update(cols)
    return out


def cmd_pixelpairs(cfg, args):
    """Pixel pairs: each valid reference pixel (SPEXone) with the means of the other products within the radius.
    Only reference pixels with at least one valid pixel of another product are kept.
    Output: <workdir>/pixelpairs_<tag>/<granule>.csv.gz (resumable), then `pixelpairs --merge`."""
    from scipy.spatial import cKDTree
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    products = load_products(cfg)
    gdf = load_granules(cfg)
    ref = args.ref
    others = [k for k in products if k != ref and (not args.others or k in args.others)]
    r_km = args.radius or cfg["sat_radius_km"]
    tag = args.tag or f"{ref}_r{int(r_km)}"
    outdir = Path(cfg["workdir"]) / f"pixelpairs_{tag}"
    outdir.mkdir(exist_ok=True)
    if args.merge:
        files = sorted(outdir.glob("*.csv.gz"))
        parts = []
        for f in files:
            try:
                d = pd.read_csv(f)
            except pd.errors.EmptyDataError:
                continue          # granule without pairs (empty file)
            if len(d):
                parts.append(d)
        df = pd.concat(parts, ignore_index=True)
        out = Path(cfg["workdir"]) / f"pixelpairs_{tag}.csv.gz"
        df.to_csv(out, index=False)
        log(f"Merged {len(files)} granules, {len(df)} pairs -> {out}")
        return
    refg = gdf[gdf["product"] == ref].sort_values("begin")
    if args.start:
        refg = refg[refg["begin"] >= pd.Timestamp(args.start, tz="UTC")]
    if args.end:
        refg = refg[refg["begin"] <= pd.Timestamp(args.end, tz="UTC")]
    ch = chord(r_km)
    log(f"pixelpairs: ref {ref}, others {others}, radius {r_km} km, granules {len(refg)} -> {outdir}")
    n_tot = 0
    for i, (_, rg) in enumerate(refg.iterrows()):
        fout = outdir / f"{rg['granule']}.csv.gz"
        if fout.exists() and not args.restart:
            continue
        lp = local_path(cfg, ref, rg["url"])
        if not lp.exists():
            if args.no_download:
                continue
            try:
                lp = ensure_local(cfg, ref, rg["url"])
            except Exception as ex:  # noqa
                log(f"   skipping (ref): {ex}")
                continue
        try:
            rlat, rlon, raod, rex, _, _ = read_product(lp, products[ref], cfg)
        except Exception as ex:  # noqa
            log(f"   skipping (ref): {ex}")
            continue
        dom = in_bbox(rlat, rlon, cfg["bbox"])
        if not dom.any():
            pd.DataFrame().to_csv(fout, index=False)
            continue
        rlat, rlon, raod = rlat[dom], rlon[dom], raod[dom]
        rex = {k: v[dom] for k, v in rex.items()}
        rxyz = to_xyz(rlat, rlon)
        cols = {"granule": rg["granule"], "time": rg["mid"], "lat": rlat, "lon": rlon, f"aod_{ref}": raod}
        cols.update({f"{ref}_{c}": v for c, v in rex.items()})
        any_other = np.zeros(len(raod), bool)
        for k in others:
            parts = []
            for _, og in overlapping(gdf, k, rg["begin"], rg["end"]).iterrows():
                lpo = local_path(cfg, k, og["url"])
                try:
                    if not lpo.exists():
                        if args.no_download:
                            continue
                        lpo = ensure_local(cfg, k, og["url"])
                    la, lo, ao, exo, _, _ = read_product(lpo, products[k], cfg)
                    m = in_bbox(la, lo, cfg["bbox"])
                    parts.append((la[m], lo[m], ao[m], {c: a[m] for c, a in exo.items()}))
                except Exception as ex:  # noqa
                    log(f"   skipping ({k}): {ex}")
            if parts and sum(len(p[2]) for p in parts):
                la = np.concatenate([p[0] for p in parts]); lo = np.concatenate([p[1] for p in parts])
                ao = np.concatenate([p[2] for p in parts])
                cset = sorted(set.intersection(*[set(p[3]) for p in parts]))
                exo = {c: np.concatenate([p[3][c] for p in parts]) for c in cset}
                tree = cKDTree(to_xyz(la, lo))
            else:
                ao, exo, tree = np.array([]), {}, None
            st = _neigh_stats(tree, rxyz, ao, exo, ch, k)
            any_other |= st[f"n_{k}"] > 0
            cols.update(st)
        df = pd.DataFrame(cols)
        df = df[any_other]
        df.to_csv(fout, index=False)
        n_tot += len(df)
        if (i + 1) % 25 == 0 or len(df):
            log(f"[{i+1}/{len(refg)}] {rg['granule']}: {len(df)} pairs (total {n_tot})")
    log(f"Done: {n_tot} new pairs. Merge: pixelpairs --merge --tag {tag}")


# ----------------------------------------------------------------------------
# 5c. coverage - number of valid retrievals in grid cells (download -> count -> delete)
# ----------------------------------------------------------------------------
def _download_raw(cfg, product, url):
    """Downloads a granule without slimming (the file is deleted after counting anyway)."""
    import earthaccess
    lp = local_path(cfg, product, url)
    ensure_login()
    lp.parent.mkdir(parents=True, exist_ok=True)
    earthaccess.download([url], local_path=str(lp.parent))
    if not lp.exists():
        raise FileNotFoundError(f"Download failed: {url}")
    return lp


def cmd_coverage(cfg, args):
    """For each granule of a product: number of valid (QA) pixels and sum of AOD in cells of `--cell` degrees.
    Output: <workdir>/coverage_<product>.csv (granule, time, i, j, n, aod_sum); resumable.
    Files downloaded in this run are deleted after counting (unless --keep); existing files are kept."""
    acquire_lock(cfg, "download")
    products = load_products(cfg)
    gdf = load_granules(cfg)
    w, s, e, n = cfg["bbox"]
    cell = args.cell
    for key in (args.only or list(products)):
        g = gdf[gdf["product"] == key].sort_values("begin")
        if args.start:
            g = g[g["begin"] >= pd.Timestamp(args.start, tz="UTC")]
        if args.end:
            g = g[g["begin"] <= pd.Timestamp(args.end, tz="UTC")]
        out = Path(cfg["workdir"]) / f"coverage_{key}.csv"
        donef = Path(cfg["workdir"]) / f"coverage_{key}_done.txt"
        done = set(donef.read_text().split()) if donef.exists() else set()
        todo = g[~g["granule"].isin(done)]
        n_local = sum(local_path(cfg, key, u).exists() for u in todo["url"])
        log(f"[{key}] granules: {len(g)}, done: {len(g) - len(todo)}, to do: {len(todo)} "
            f"(already on disk: {n_local})")
        for i, (_, r) in enumerate(todo.iterrows()):
            lp = local_path(cfg, key, r["url"])
            existed = lp.exists() and lp.stat().st_size > 0
            try:
                if not existed:
                    lp = _download_raw(cfg, key, r["url"])
                lat, lon, aod, _, _, _ = read_product(lp, products[key], cfg, with_extras=False)
                m = in_bbox(lat, lon, cfg["bbox"])
                if m.any():
                    ii = np.floor((lat[m] - s) / cell).astype(int)
                    jj = np.floor((lon[m] - w) / cell).astype(int)
                    d = pd.DataFrame({"i": ii, "j": jj, "aod": aod[m]})
                    agg = d.groupby(["i", "j"])["aod"].agg(n="size", aod_sum="sum").reset_index()
                    agg.insert(0, "time", r["mid"])
                    agg.insert(0, "granule", r["granule"])
                    agg.to_csv(out, mode="a", header=not out.exists(), index=False)
                with open(donef, "a") as fh:
                    fh.write(r["granule"] + "\n")
            except Exception as ex:  # noqa
                log(f"   {r['granule']}: error {str(ex)[:150]}")
            finally:
                if not existed and not args.keep and lp.exists():
                    lp.unlink()
            if (i + 1) % 25 == 0:
                log(f"   {key}: {i+1}/{len(todo)}")
        log(f"[{key}] done -> {out}")


# ----------------------------------------------------------------------------
# 6. summary
# ----------------------------------------------------------------------------
def cmd_summary(cfg, args):
    tag = args.tag
    mfile = Path(cfg["workdir"]) / f"matchups_{tag}.csv"
    sfile = Path(cfg["workdir"]) / f"satsat_{tag}.csv"
    per = f"{cfg['start']}..{cfg['end']}"
    if sfile.exists():
        _t = pd.to_datetime(pd.read_csv(sfile)["time"], utc=True, format="mixed")
        per = f"{_t.min():%Y-%m-%d}..{_t.max():%Y-%m-%d} (reference granules)"
    L = [f"# Summary (reference: {tag})", "",
         f"Domain {cfg['bbox']}, period {per}, R={cfg['radius_km']} km, "
         f"±{cfg['dt_min']} min, AERONET {cfg['aeronet_level']}", ""]
    if sfile.exists():
        ss = pd.read_csv(sfile)
        ss["time"] = pd.to_datetime(ss["time"], utc=True, format="mixed")
        ss["season"] = ss["time"].dt.month.map(season)
        for k in (args.exclude or []):
            ss = ss.drop(columns=[f"n_with_{k}"], errors="ignore")
        ncols = [c for c in ss.columns if c.startswith("n_") and c != "n_with_all"]
        if args.exclude:  # recompute "all" without the excluded products (upper estimate)
            ss["n_with_all_min_est"] = ss[[c for c in ncols if c.startswith("n_with_")]].min(axis=1)
            ncols.append("n_with_all_min_est")
        else:
            ncols.append("n_with_all")
        L += ["## Satellite-satellite (pixels in the domain)", "",
              f"Reference granules: {len(ss)}, with >=1 valid pixel: {(ss.n_ref_valid > 0).sum()}", ""]
        t = ss.groupby("season")[ncols].sum().reindex(["DJF", "MAM", "JJA", "SON"]).fillna(0).astype(int)
        L += [t.to_markdown() if hasattr(t, "to_markdown") else t.to_string(), ""]
        allc = "n_with_all_min_est" if args.exclude else "n_with_all"
        d = ss[ss[allc] > 0]["time"].dt.date.nunique()
        L += [f"Days with at least one pixel common to all products: **{d}**", ""]
    if mfile.exists():
        m = pd.read_csv(mfile, low_memory=False)
        m = m[~m.site.isin(cfg.get("exclude_sites") or [])].copy()
        m["time"] = pd.to_datetime(m["time"], utc=True, format="mixed")
        m["season"] = m["time"].dt.month.map(season)
        prods = [c[2:] for c in m.columns if c.startswith("n_") and not c.startswith("n_aeronet")
                 and c[2:] not in (args.exclude or [])]
        m["has_aer"] = m["n_aeronet"] > 0
        for p in prods:
            m[f"has_{p}"] = m[f"n_{p}"] >= cfg["min_pixels"]
        m["all_sat"] = np.logical_and.reduce([m[f"has_{p}"] for p in prods])
        m["all_plus_aer"] = m["all_sat"] & m["has_aer"]
        cols = ["has_aer"] + [f"has_{p}" for p in prods] + ["all_sat", "all_plus_aer"]
        L += ["## Collocations with AERONET", "", "### by site", ""]
        t = m.groupby("site")[cols].sum().sort_values("all_plus_aer", ascending=False)
        L += [t.to_markdown() if hasattr(t, "to_markdown") else t.to_string(), "", "### by season", ""]
        t2 = m.groupby("season")[cols].sum().reindex(["DJF", "MAM", "JJA", "SON"]).fillna(0).astype(int)
        L += [t2.to_markdown() if hasattr(t2, "to_markdown") else t2.to_string(), ""]
        # pary
        L += ["### product pairs with AERONET", ""]
        for i, a in enumerate(prods):
            for b in prods[i + 1:]:
                L.append(f"- {a} + {b} + AERONET: {int((m[f'has_{a}'] & m[f'has_{b}'] & m.has_aer).sum())}")
        ntot = int(m.all_plus_aer.sum())
        L += ["", f"**Collocations of all products + AERONET: {ntot}** "
                  f"(working threshold {cfg['go_threshold']}) -> "
                  + ("GO" if ntot >= cfg["go_threshold"] else "below threshold"), ""]
    out = Path(cfg["workdir"]) / f"summary_{tag}.md"
    out.write_text("\n".join(L) + "\n")
    log("\n".join(L))
    log(f"Zapisano {out}")



# ----------------------------------------------------------------------------
# 7. extract - all product data in the domain, without AERONET
# ----------------------------------------------------------------------------
def cmd_extract(cfg, args):
    acquire_lock(cfg, "download")
    products = load_products(cfg)
    gdf = load_granules(cfg)
    for key in (args.only or list(products)):
        g = gdf[gdf["product"] == key].sort_values("begin")
        if args.start:
            g = g[g["begin"] >= pd.Timestamp(args.start, tz="UTC")]
        if args.end:
            g = g[g["begin"] <= pd.Timestamp(args.end, tz="UTC")]
        out = Path(cfg["workdir"]) / f"extract_{key}.csv"
        done = set(pd.read_csv(out)["granule"]) if out.exists() else set()
        log(f"[{key}] granules: {len(g)} (already done: {len(done & set(g.granule))})")
        for i, (_, r) in enumerate(g.iterrows()):
            if r["granule"] in done:
                continue
            rec = {"granule": r["granule"], "time": r["mid"], "n_valid": 0}
            try:
                lp = ensure_local(cfg, key, r["url"])
                lat, lon, aod, wl, _ = read_aod(lp, products[key], cfg)
                m = in_bbox(lat, lon, cfg["bbox"])
                a = aod[m]
                rec.update({"n_valid": int(m.sum()), "wl_nm": wl,
                            "aod_mean": float(np.mean(a)) if len(a) else np.nan,
                            "aod_median": float(np.median(a)) if len(a) else np.nan,
                            "aod_std": float(np.std(a)) if len(a) else np.nan,
                            "aod_min": float(np.min(a)) if len(a) else np.nan,
                            "aod_max": float(np.max(a)) if len(a) else np.nan,
                            "file": lp.name})
                if args.delete and not rec["n_valid"]:
                    lp.unlink()   # delete only files without data in the domain
            except Exception as ex:  # noqa
                rec["error"] = str(ex)[:200]
            cols = ["granule", "time", "n_valid", "wl_nm", "aod_mean", "aod_median", "aod_std",
                    "aod_min", "aod_max", "file", "error"]
            pd.DataFrame([rec]).reindex(columns=cols).to_csv(out, mode="a", header=not out.exists(), index=False)
            if (i + 1) % 25 == 0:
                log(f"   {i+1}/{len(g)}")
    extract_summary(cfg, list(args.only or products))


def extract_summary(cfg, keys):
    L = [f"# Overview of the data in the domain {cfg['bbox']}", ""]
    days = {}
    for key in keys:
        f = Path(cfg["workdir"]) / f"extract_{key}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d["time"] = pd.to_datetime(d["time"], utc=True, format="mixed")
        d["month"] = d["time"].dt.strftime("%Y-%m")
        ok = d[d["n_valid"] > 0]
        days[key] = set(ok["time"].dt.date)
        L += [f"## {key}", "",
              f"Granules: {len(d)}, with data in the domain: {len(ok)}, days with data: {len(days[key])}, "
              f"read errors: {int(d['error'].notna().sum()) if 'error' in d else 0}", ""]
        t = ok.groupby("month").agg(granule=("granule", "count"), days=("time", lambda x: x.dt.date.nunique()),
                                    pixels=("n_valid", "sum"), aod_median=("aod_median", "median"))
        L += [t.to_markdown() if hasattr(t, "to_markdown") else t.to_string(), ""]
    if len(days) > 1:
        L += ["## Common days with data", ""]
        ks = list(days)
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                L.append(f"- {a} + {b}: {len(days[a] & days[b])}")
        L.append(f"- all: {len(set.intersection(*days.values()))}")
    out = Path(cfg["workdir"]) / "extract_summary.md"
    out.write_text("\n".join(L) + "\n")
    log("\n".join(L))
    log(f"Zapisano {out}")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inventory"); s.add_argument("--force", action="store_true")
    s = sub.add_parser("granules")
    s.add_argument("--start"); s.add_argument("--end"); s.add_argument("--only", nargs="*")
    s.add_argument("--all-versions", action="store_true", help="also older versions (e.g. V3 of the polarimeters)")
    s.add_argument("--nrt", action="store_true",
                   help="add NRT granules after the last standard granule (not used in the paper)")
    sub.add_parser("inspect")
    s = sub.add_parser("qastats", help="distribution of quality flags in the domain (downloaded files)")
    s.add_argument("--only", nargs="*"); s.add_argument("--n", type=int, default=30)
    s.add_argument("--qa-var", type=json.loads, default=None, help='e.g. {"OCI_UAA": "geophysical_data/Quality_flag_Aerosol_Optical_Depth"}')
    sub.add_parser("login", help="one-time Earthdata login, stored in ~/.netrc")
    s = sub.add_parser("aeronet"); s.add_argument("--refresh", action="store_true")
    s = sub.add_parser("aeronet_extra", help="AERONET SDA (FMF) and inversions for the sites in aeronet_sites.csv")
    s.add_argument("--refresh", action="store_true")
    s = sub.add_parser("collocate")
    s.add_argument("--ref", default="SPEX_RTAP"); s.add_argument("--others", nargs="*")
    s.add_argument("--start"); s.add_argument("--end"); s.add_argument("--tag")
    s.add_argument("--restart", action="store_true"); s.add_argument("--delete", action="store_true",
                                                                       help="delete .nc files after each granule")
    s = sub.add_parser("pixelpairs", help="satellite-satellite pixel pairs (reference + means of the others within the radius)")
    s.add_argument("--ref", default="SPEX_RTAP"); s.add_argument("--others", nargs="*")
    s.add_argument("--radius", type=float, help="radius in km (default sat_radius_km)")
    s.add_argument("--start"); s.add_argument("--end"); s.add_argument("--tag")
    s.add_argument("--restart", action="store_true")
    s.add_argument("--no-download", action="store_true", help="only files already downloaded")
    s.add_argument("--merge", action="store_true", help="merge the per-granule results into one file")
    s = sub.add_parser("coverage", help="number of valid retrievals in grid cells (download, count, delete)")
    s.add_argument("--only", nargs="*"); s.add_argument("--start"); s.add_argument("--end")
    s.add_argument("--cell", type=float, default=0.25, help="cell size in degrees")
    s.add_argument("--keep", action="store_true", help="do not delete downloaded files")
    s = sub.add_parser("extract", help="all product data in the domain (without AERONET)")
    s.add_argument("--only", nargs="*"); s.add_argument("--start"); s.add_argument("--end")
    s.add_argument("--delete", action="store_true", help="delete files without data in the domain")
    s = sub.add_parser("summary"); s.add_argument("--tag", default="SPEX_RTAP")
    s.add_argument("--exclude", nargs="*", help="products skipped in 'all products', e.g. SPEX_MAPOL")
    args = ap.parse_args()
    cfg = load_config(args.config)
    {"login": lambda c, a: (ensure_login(), log("Logged in; credentials stored in ~/.netrc")),
     "inventory": cmd_inventory, "qastats": cmd_qastats, "extract": cmd_extract,
     "aeronet_extra": cmd_aeronet_extra, "granules": cmd_granules, "inspect": cmd_inspect, "aeronet": cmd_aeronet,
     "collocate": cmd_collocate, "pixelpairs": cmd_pixelpairs, "coverage": cmd_coverage,
     "summary": cmd_summary}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
