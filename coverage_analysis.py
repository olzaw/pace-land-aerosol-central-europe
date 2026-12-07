#!/usr/bin/env python3
"""
Coverage (sampling) of the PACE land aerosol products over the domain and its relation to accuracy against AERONET.

Input: output/coverage_<product>.csv (`pace_pipeline.py coverage`), the MODIS MCD12C1 land-cover file
(`landcover_mcd12c1.py prepare`) and the AERONET collocations (matchups).
Coverage measures (0.25 deg land cells):
  - observation days: days with >=1 valid retrieval in the cell (several granules on one day = 1 day),
  - mean number of observation days per month (map, annual cycle),
  - median gap (days) between consecutive observation days,
  - fraction of cell-months with >=1, 2, 4 and 8 observation days (0.25 and 1 deg),
  - days on which the cell has retrievals of all three products.
Land cells: MODIS MCD12C1 land fraction >= --min-land-frac (default 50 %); --land-mask oci gives the
earlier retrieval-based mask (OCI land retrievals on >= --min-land-days days).

Usage:
  python coverage_analysis.py [--matchups output/matchups_full.csv] [--out results_coverage]
                              [--land-mask mcd12c1] [--min-land-frac 50] [--start 2024-03-05] [--end 2026-08-30]
The default period is the period of the paper (data outside it are ignored).
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
from pace_style import COLORS, MARKERS, COLORS_BY_NAME
import pandas as pd

warnings.simplefilter("ignore")
PRODS = {"SPEX_RTAP": "SPEXone", "HARP2_MAPOL": "HARP2", "OCI_UAA": "OCI"}
SEAS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
        9: "SON", 10: "SON", 11: "SON"}
SORDER = ["DJF", "MAM", "JJA", "SON"]
EXCL = ["Garmisch_KIT", "Zugspitze_KIT", "Innsbruck_MUI", "KITcube_Bolzano", "KLOCX_Kolsass",
        "Sterzing_Airfield", "Kanzelhohe_Obs", "HohenpeissenbergDWD"]
BBOX = (10.0, 45.0, 30.0, 58.0)


def add_borders(ax, bbox=(10.0, 45.0, 30.0, 58.0), color="#333333", lw=0.45):
    """Coastlines and country borders (basemap, as in site_map.py); without basemap only a warning."""
    try:
        from mpl_toolkits.basemap import Basemap
    except ImportError:
        print("WARNING: basemap not installed (pip install basemap basemap-data) - maps without borders and coastlines")
        return
    w, s, e, n = bbox
    bm = Basemap(projection="cyl", llcrnrlon=w, llcrnrlat=s, urcrnrlon=e, urcrnrlat=n,
                 resolution="i", ax=ax, fix_aspect=False)
    bm.drawcoastlines(linewidth=lw, color=color, zorder=4)
    bm.drawcountries(linewidth=lw, color=color, zorder=4)
    # basemap switches the axes off - restore the ticks
    ax.set_axis_on()
    ax.set_xticks(np.arange(np.ceil(w / 5) * 5, e + 0.01, 5))
    ax.set_yticks(np.arange(np.ceil(s / 2) * 2, n + 0.01, 2))
    ax.tick_params(labelbottom=True, labelleft=True)


def load_cov(workdir, key):
    f = Path(workdir) / f"coverage_{key}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d["time"] = pd.to_datetime(d["time"], utc=True, format="mixed")
    d["date"] = d["time"].dt.normalize()
    return d


def obs_days(d):
    """Unique (cell, day) pairs with the number of pixels."""
    return d.groupby(["i", "j", "date"], as_index=False)["n"].sum()


def months_in_period(start, end):
    """Number of occurrences of each calendar month in [start, end]."""
    m = pd.period_range(start.tz_localize(None).to_period("M"), end.tz_localize(None).to_period("M"), freq="M")
    return pd.Series(m.month).value_counts().reindex(range(1, 13), fill_value=0)


def gaps(od):
    """Median gap (days) between consecutive observation days, for each cell."""
    od = od.sort_values(["i", "j", "date"])
    g = od.groupby(["i", "j"])["date"].diff().dt.days
    return pd.DataFrame({"i": od["i"], "j": od["j"], "gap": g}).dropna().groupby(["i", "j"])["gap"].median()


def accuracy(mfile):
    if not mfile or not Path(mfile).exists():
        return None
    m = pd.read_csv(mfile, low_memory=False)
    m = m[~m.site.isin(EXCL)]
    for p in PRODS:
        m = m[m[f"aod_{p}"].notna()]
    m = m[m.aeronet_aod550.notna()].copy()
    m["season"] = pd.to_datetime(m.time, utc=True, format="mixed").dt.month.map(SEAS)
    rows = []
    for p, lab in PRODS.items():
        for se, g in list(m.groupby("season")) + [("all", m)]:
            dd = g[f"aod_{p}"] - g.aeronet_aod550
            rows.append({"product": lab, "season": se, "N": len(g), "bias": dd.mean(),
                         "RMSE": np.sqrt((dd ** 2).mean())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="output")
    ap.add_argument("--matchups", default="output/matchups_full.csv")
    ap.add_argument("--cell", type=float, default=0.25)
    ap.add_argument("--min-land-days", type=int, default=10,
                    help="--land-mask oci: land cell = at least this many days with OCI retrievals")
    ap.add_argument("--land-mask", choices=["mcd12c1", "oci"], default="mcd12c1",
                    help="mcd12c1: independent mask from MODIS MCD12C1 (land fraction of the cell); oci: mask from OCI retrievals")
    ap.add_argument("--land-npz", default="output/landcover_mcd12c1.npz")
    ap.add_argument("--min-land-frac", type=float, default=50.0, help="minimum land fraction (%%) of a cell, mcd12c1 mask")
    ap.add_argument("--out", default="results_coverage")
    ap.add_argument("--start", default="2024-03-05")
    ap.add_argument("--end", default="2026-08-30", help="last day (inclusive)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cov = {k: load_cov(a.workdir, k) for k in PRODS}
    ts = pd.Timestamp(a.start, tz="UTC"); te = pd.Timestamp(a.end, tz="UTC") + pd.Timedelta(days=1)
    cov = {k: v[(v["time"] >= ts) & (v["time"] < te)] for k, v in cov.items() if v is not None}
    cov = {k: v for k, v in cov.items() if len(v)}
    if not cov:
        raise SystemExit("No coverage_*.csv files found")
    od = {k: obs_days(v) for k, v in cov.items()}
    t0 = ts; t1 = te - pd.Timedelta(days=1)
    nmon = months_in_period(t0, t1)
    n_months_total = int(nmon.sum())

    # land mask
    if a.land_mask == "mcd12c1":
        z = np.load(a.land_npz)
        pct, lat_top, lon_left, res = z["pct"], float(z["lat_top"]), float(z["lon_left"]), float(z["res"])
        w0, s0, e0, n0 = BBOX
        k = int(round(a.cell / res))
        ni = int(round((n0 - s0) / a.cell)); nj = int(round((e0 - w0) / a.cell))
        r_off = int(round((lat_top - n0) / res)); c_off = int(round((w0 - lon_left) / res))
        water = pct[r_off:r_off + ni * k, c_off:c_off + nj * k, 0].astype(float)   # row 0 = north
        water = water.reshape(ni, k, nj, k).mean(axis=(1, 3))[::-1]                # i = 0 in the south
        landfrac = 100 - water
        ii, jj = np.nonzero(landfrac >= a.min_land_frac)
        land = pd.MultiIndex.from_arrays([ii, jj], names=["i", "j"])
        mask_txt = f"MODIS MCD12C1 land fraction ≥{a.min_land_frac:.0f}%"
        if "OCI_UAA" in od:
            oc = od["OCI_UAA"].groupby(["i", "j"]).size()
            oc = oc[oc >= a.min_land_days].index
            md_mask = (f"Mask comparison: MCD12C1 land cells {len(land)}, OCI-based land cells (≥{a.min_land_days} days) "
                       f"{len(oc)}, both {len(land.intersection(oc))}, MCD12C1 only {len(land.difference(oc))}, "
                       f"OCI only {len(oc.difference(land))}\n")
        else:
            md_mask = ""
    elif "OCI_UAA" in od:
        mask_txt = f"OCI land retrievals on ≥{a.min_land_days} days"; md_mask = ""
        land = od["OCI_UAA"].groupby(["i", "j"]).size()
        land = land[land >= a.min_land_days].index
    if a.land_mask == "oci" and "OCI_UAA" not in od:
        land = pd.MultiIndex.from_frame(pd.concat(od.values())[["i", "j"]].drop_duplicates())
        mask_txt = "cells with any retrieval"; md_mask = ""
    n_cells = len(land)

    md = [f"# Coverage of the PACE land aerosol products ({t0:%Y-%m-%d} to {t1:%Y-%m-%d})\n",
          f"Grid {a.cell}°, land cells ({mask_txt}): {n_cells}; "
          f"months in period: {n_months_total}\n", md_mask]

    rows, cyc, maps = [], {}, {}
    for k, d in od.items():
        d = d.set_index(["i", "j"]).loc[lambda x: x.index.isin(land)].reset_index()
        per_cell = d.groupby(["i", "j"]).size().reindex(land, fill_value=0)
        mpc = per_cell / n_months_total                      # observation days per month
        maps[k] = mpc
        d["month"] = d["date"].dt.month
        cm = d.groupby(["i", "j", "month"]).size().unstack("month").reindex(index=land, columns=range(1, 13)).fillna(0)
        cyc[k] = (cm / nmon.replace(0, np.nan)).mean(axis=0)   # mean over cells (SPEXone: median = 0)
        gp = gaps(d)
        # fraction of cell-months (cell, month of a given year) with >=k observation days
        d["ym"] = d["date"].dt.tz_localize(None).dt.to_period("M")
        allym = pd.period_range(t0.tz_localize(None).to_period("M"), t1.tz_localize(None).to_period("M"), freq="M")
        def cm_frac(dd, cells, kmin):
            c = dd.groupby(["i", "j", "ym"])["date"].nunique()
            full = len(cells) * len(allym)
            return 100 * (c >= kmin).sum() / full
        d1 = d.assign(i=d["i"] // 4, j=d["j"] // 4).drop_duplicates(["i", "j", "date"])
        cells1 = pd.MultiIndex.from_tuples(sorted({(i // 4, j // 4) for i, j in land}))
        frac_days = d["date"].nunique()
        rows.append({"product": PRODS[k],
                     "obs-days per month (median cell)": mpc.median(),
                     "obs-days per month (p10–p90)": f"{mpc.quantile(.1):.1f}–{mpc.quantile(.9):.1f}",
                     "cells never observed (%)": 100 * (per_cell == 0).mean(),
                     "median revisit gap (days)": gp.median() if len(gp) else np.nan,
                     **{f"cell-months with >={kk} obs (%) 0.25°": cm_frac(d, land, kk) for kk in (1, 2, 4, 8)},
                     **{f"cell-months with >={kk} obs (%) 1°": cm_frac(d1, cells1, kk) for kk in (1, 2, 4, 8)},
                     "days with any retrieval in domain": frac_days,
                     "good pixels (total)": int(cov[k]["n"].sum())})
    md += ["\n## Summary per product\n", pd.DataFrame(rows).round(2).to_markdown(index=False), "\n"]

    # all three products on the same day in the cell
    if len(od) == 3:
        sets = [set(map(tuple, v[["i", "j", "date"]].values)) for v in od.values()]
        common = pd.DataFrame(list(set.intersection(*sets)), columns=["i", "j", "date"])
        common = common.set_index(["i", "j"]).loc[lambda x: x.index.isin(land)].reset_index()
        pc = common.groupby(["i", "j"]).size().reindex(land, fill_value=0) / n_months_total
        md += [f"\nCell-days with all three products: {len(common)}; per cell and month: median {pc.median():.2f}, "
               f"p90 {pc.quantile(.9):.2f}\n"]

    ct = pd.DataFrame({PRODS[k]: v for k, v in cyc.items()}).round(2)
    ct.index.name = "month"
    md += ["\n## Monthly cycle: obs-days per month, mean over land cells\n", ct.to_markdown(), "\n"]
    st = pd.DataFrame({PRODS[k]: {se: v[[m for m in range(1, 13) if SEAS[m] == se]].mean() for se in SORDER}
                       for k, v in cyc.items()}).round(2)
    st.index.name = "season"
    md += ["\n## Seasonal mean of obs-days per month (mean land cell)\n", st.to_markdown(), "\n"]

    acc = accuracy(a.matchups)
    if acc is not None:
        md += ["\n## Accuracy against AERONET (common sample)\n", acc.round(3).to_markdown(index=False), "\n"]
    (out / "stat_coverage.md").write_text("\n".join(md))

    # --- rysunki ---
    # maps (pcolormesh on the full grid; cells outside the land mask empty)
    w, s_, e, n = BBOX
    ni = int(round((n - s_) / a.cell)); nj = int(round((e - w) / a.cell))
    fig, axs = plt.subplots(1, len(maps), figsize=(4.0 * len(maps), 3.6), sharey=True)
    axs = np.atleast_1d(axs)
    vmax = max(v.quantile(.98) for v in maps.values())
    xe = w + np.arange(nj + 1) * a.cell; ye = s_ + np.arange(ni + 1) * a.cell
    for ax, (k, v) in zip(axs, maps.items()):
        g = np.full((ni, nj), np.nan)
        for (i, j), val in v.items():
            if 0 <= i < ni and 0 <= j < nj:
                g[i, j] = val
        pm = ax.pcolormesh(xe, ye, g, cmap="viridis", vmin=0, vmax=vmax, shading="flat", rasterized=True)
        ax.set_title(f"{PRODS[k]} (median {v.median():.2f})", fontsize=10)
        add_borders(ax, BBOX, color="#5a5a5a", lw=0.5)
        ax.set_xlim(w, e); ax.set_ylim(s_, n); ax.set_xlabel("Longitude (°E)"); ax.set_aspect(1 / np.cos(np.radians(51.5)))
    axs[0].set_ylabel("Latitude (°N)")
    for ax in axs[1:]:
        ax.tick_params(labelleft=False)
    fig.colorbar(pm, ax=axs, label="Days with a valid retrieval per month", shrink=0.8)
    fig.savefig(out / "fig_cov_maps.png", dpi=250, bbox_inches="tight"); plt.close(fig)

    # annual cycle
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for k, v in cyc.items():
        ax.plot(v.index, v.values, marker=MARKERS[k], color=COLORS[k], label=PRODS[k])
    ax.set_xticks(range(1, 13)); ax.set_xlabel("Month"); ax.set_ylabel("Days with a valid retrieval\nper month (mean land cell)")
    ax.set_yscale("log"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_cov_monthly.png", dpi=200); plt.close(fig)

    # accuracy versus coverage (seasons)
    if acc is not None:
        sm = {}
        for k, v in cyc.items():
            sm[PRODS[k]] = {se: v[[m for m in range(1, 13) if SEAS[m] == se]].mean() for se in SORDER}
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        mk = {"SPEXone": "o", "HARP2": "s", "OCI": "^"}
        for p in sm:
            xs = [sm[p][se] for se in SORDER]
            ys = [acc[(acc["product"] == p) & (acc.season == se)]["RMSE"].iloc[0] for se in SORDER]
            ax.plot(xs, ys, marker=mk.get(p, "o"), color=COLORS_BY_NAME[p], label=p, ls="none", ms=7)
            for x, y, se in zip(xs, ys, SORDER):
                ax.annotate(se, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=7)
        ax.set_xscale("log"); ax.set_xlabel("Days with a valid retrieval per month (mean land cell)")
        ax.set_ylabel("RMSE of AOD$_{550}$ vs AERONET"); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(out / "fig_accuracy_vs_coverage.png", dpi=200); plt.close(fig)
        # combined figure: (a) annual cycle, (b) accuracy versus coverage
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9))
        for k, v in cyc.items():
            a1.plot(v.index, v.values, marker=mk.get(PRODS[k], "o"), color=COLORS[k], ms=5, label=PRODS[k])
        a1.set_xticks(range(1, 13)); a1.set_xlabel("Month"); a1.set_yscale("log")
        a1.set_ylabel("Days with a valid retrieval per month\n(mean land cell)"); a1.legend(frameon=False)
        a1.set_title("(a)", loc="left")
        for p in sm:
            xs = [sm[p][se] for se in SORDER]
            ys = [acc[(acc["product"] == p) & (acc.season == se)]["RMSE"].iloc[0] for se in SORDER]
            a2.plot(xs, ys, marker=mk.get(p, "o"), color=COLORS_BY_NAME[p], label=p, ls="none", ms=7)
            for x, y, se in zip(xs, ys, SORDER):
                a2.annotate(se, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=7)
        a2.set_xscale("log"); a2.set_xlabel("Days with a valid retrieval per month (mean land cell)")
        a2.set_ylabel("RMSE of AOD$_{550}$ vs AERONET"); a2.set_title("(b)", loc="left")
        fig.tight_layout(); fig.savefig(out / "fig_cov_monthly_accuracy.png", dpi=250); plt.close(fig)
    print(f"Results -> {out}/stat_coverage.md, fig_cov_*.png, fig_accuracy_vs_coverage.png")


if __name__ == "__main__":
    main()
