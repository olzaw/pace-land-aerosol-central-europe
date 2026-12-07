#!/usr/bin/env python3
"""
Pixel-level multivariate model of the inter-product AOD differences (pre-submission review, RSE).

For SPEXone pixels with both a HARP2 and an OCI counterpart (same pixel set for all differences):
  dAOD = b0 + b1*rho_iso550 + b2*NDVI + b3*AOD_SPEXone + season dummies (+ b4*rho x warm season)
for dAOD = HARP2-SPEXone, OCI-SPEXone and HARP2-OCI. Surface variables from HARP2 (common to all
differences): isotropic reflectance at 550 nm and NDVI. Units: rho per 0.01, NDVI per 0.1, AOD per 0.1.
Confidence intervals: day-block bootstrap (pixels of one overpass are not independent).
Also: slope on rho within each dominant land-cover class and season, and the number of days removed
by each filter (explains 606 days in the pixel comparison versus 623 SPEXone days in the coverage table).

Usage:
  python pixelpairs_model.py output/pixelpairs_SPEX_RTAP_r5_lc.csv.gz [--out results_pixelpairs] [--nboot 1000]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

R, H, O = "SPEX_RTAP", "HARP2_MAPOL", "OCI_UAA"
SEAS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
        9: "SON", 10: "SON", 11: "SON"}
LC_MAIN = ["crop", "mosaic", "forest", "grass", "urban"]
DIFFS = {"d_harp": "HARP2-SPEXone", "d_oci": "OCI-SPEXone", "d_ho": "HARP2-OCI"}


def load(path, max_height, md):
    d = pd.read_csv(path)
    d["time"] = pd.to_datetime(d["time"], utc=True, format="mixed")
    d["date"] = d["time"].dt.date
    md.append(f"- SPEXone pixels in the pixel-pair file: {len(d)} on {d.date.nunique()} days\n")
    hcol = f"{R}_height"
    if max_height and hcol in d:
        d = d[~(d[hcol] > max_height)]
        md.append(f"- after removing pixels above {max_height} m: {len(d)} on {d.date.nunique()} days\n")
    if "lc_snow" in d:
        d = d[~(d["lc_snow"] > 20)]
        md.append(f"- after removing cells with >20% snow/ice: {len(d)} on {d.date.nunique()} days\n")
    d["season"] = d["time"].dt.month.map(SEAS)
    d["d_harp"] = d[f"aod_{H}"] - d[f"aod_{R}"]
    d["d_oci"] = d[f"aod_{O}"] - d[f"aod_{R}"]
    d.loc[d[f"n_{H}"] < 1, "d_harp"] = np.nan
    d.loc[d[f"n_{O}"] < 1, "d_oci"] = np.nan
    d["d_ho"] = d[f"aod_{H}"] - d[f"aod_{O}"]
    d = d.dropna(subset=["d_harp", "d_oci", f"{H}_fiso_550", f"{H}_ndvi", f"aod_{R}"]).copy()
    md.append(f"- triple-matched pixels with HARP2 surface parameters (model sample): {len(d)} on {d.date.nunique()} days\n")
    d["rho"] = d[f"{H}_fiso_550"] / 0.01
    d["ndvi"] = d[f"{H}_ndvi"] / 0.1
    d["tau"] = d[f"aod_{R}"] / 0.1
    for s in ["MAM", "JJA", "SON"]:
        d[s] = (d.season == s).astype(float)
    d["warm"] = d.season.isin(["MAM", "JJA"]).astype(float)
    d["rho_warm"] = (d.rho - d.rho.mean()) * d.warm
    return d.reset_index(drop=True)


def ols(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return np.r_[b, 1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()]


def boot(d, ycol, cols, nboot, rng):
    days = d.date.values
    ud, inv = np.unique(days, return_inverse=True)
    idx = [np.nonzero(inv == k)[0] for k in range(len(ud))]
    Y, X = d[ycol].values, d[cols].values
    est = ols(Y, X)
    res = []
    for _ in range(nboot):
        sel = np.concatenate([idx[k] for k in rng.integers(0, len(ud), len(ud))])
        res.append(ols(Y[sel], X[sel]))
    res = np.array(res)
    return est, np.quantile(res, .025, 0), np.quantile(res, .975, 0)


def vif(X):
    v = []
    for j in range(X.shape[1]):
        r2 = ols(X[:, j], np.delete(X, j, 1))[-1]
        v.append(1 / (1 - r2))
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs")
    ap.add_argument("--max-height", type=float, default=1000)
    ap.add_argument("--out", default="results_pixelpairs")
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(1)
    md = ["# Pixel-level multivariate model of the inter-product differences\n", "\n## Sample and filters\n"]
    d = load(a.pairs, a.max_height, md)

    specs = {"season only": ["MAM", "JJA", "SON"],
             "season + surface + AOD": ["rho", "ndvi", "tau", "MAM", "JJA", "SON"],
             "season + surface + AOD + rho x warm": ["rho", "ndvi", "tau", "MAM", "JJA", "SON", "rho_warm"]}
    md.append("\nUnits: rho per 0.01 reflectance, NDVI per 0.1, AOD(SPEXone) per 0.1; reference season DJF; "
              f"95% CI from a day-block bootstrap ({a.nboot} replicates).\n")
    for y, lab in DIFFS.items():
        rows = []
        for sn, cols in specs.items():
            e, lo, hi = boot(d, y, cols, a.nboot, rng)
            for i, nm in enumerate(["intercept"] + cols + ["R2"]):
                rows.append({"model": sn, "term": nm, "estimate": e[i], "CI low": lo[i], "CI high": hi[i]})
        md += [f"\n### {lab}\n", pd.DataFrame(rows).round(4).to_markdown(index=False), "\n"]
    md.append("\nVIF (rho, NDVI, AOD, MAM, JJA, SON): " +
              ", ".join(f"{x:.2f}" for x in vif(d[["rho", "ndvi", "tau", "MAM", "JJA", "SON"]].values)) + "\n")

    # slope on rho by land cover and season (model: d = a + b*rho + c*tau within the class)
    if "lc_dominant" in d:
        sub = d[d.lc_dominant.isin(LC_MAIN) & (d.lc_dominant_pct >= 50)]
        rows = []
        for (lc, se), g in sub.groupby(["lc_dominant", "season"]):
            if g.date.nunique() < 15:
                continue
            r = {"land cover": lc, "season": se, "N_pix": len(g), "N_days": g.date.nunique()}
            for y, lab in DIFFS.items():
                e, lo, hi = boot(g, y, ["rho", "tau"], min(a.nboot, 500), rng)
                r[f"{lab} slope"] = f"{e[1]:+.4f} [{lo[1]:+.4f}, {hi[1]:+.4f}]"
            rows.append(r)
        md += ["\n## Slope on rho (per 0.01) within land-cover class and season, controlling for AOD\n",
               pd.DataFrame(rows).to_markdown(index=False), "\n"]

    (out / "stat_pixel_model.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
