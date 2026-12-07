#!/usr/bin/env python3
"""
Satellite-satellite pixel pairs (output of `pace_pipeline.py pixelpairs --merge` + `landcover_mcd12c1.py attach`).

Differences relative to SPEXone (benchmark): HARP2-SPEXone and OCI-SPEXone for AOD550, HARP2-SPEXone for fine-mode
AOD, and HARP2-OCI. Pixels of one overpass are strongly correlated, so besides pixel statistics daily statistics
are given (median per day first, then the distribution over days); these are the appropriate uncertainty measure.

Usage:
  python pixelpairs_stats.py output/pixelpairs_SPEX_RTAP_r5_lc.csv.gz [--max-height 1000] [--out results_pixelpairs]
"""
import argparse
import warnings
warnings.simplefilter("ignore")
from pathlib import Path

import numpy as np
from pace_style import COLORS
import pandas as pd

R = "SPEX_RTAP"; H = "HARP2_MAPOL"; O = "OCI_UAA"
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
SORDER = ["DJF", "MAM", "JJA", "SON"]
LC_MAIN = ["crop", "mosaic", "forest", "grass", "urban"]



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

def load(path, max_height, min_harp):
    d = pd.read_csv(path)
    d["time"] = pd.to_datetime(d["time"], utc=True, format="mixed")
    d["date"] = d["time"].dt.date
    d["month"] = d["time"].dt.month
    d["season"] = d["month"].map(SEASONS)
    d["d_harp"] = d[f"aod_{H}"] - d[f"aod_{R}"]
    d["d_oci"] = d[f"aod_{O}"] - d[f"aod_{R}"]
    fH, fR = f"{H}_aod_fine_550", f"{R}_aod_fine_550"
    d["d_harp_fine"] = d[fH] - d[fR] if fH in d and fR in d else np.nan
    d.loc[d[f"n_{H}"] < min_harp, ["d_harp", "d_harp_fine"]] = np.nan
    d.loc[d[f"n_{O}"] < 1, "d_oci"] = np.nan
    d["d_ho"] = d[f"aod_{H}"] - d[f"aod_{O}"]          # HARP2 - OCI: independent of SPEXone
    d.loc[d["d_harp"].isna() | d["d_oci"].isna(), "d_ho"] = np.nan
    hcol = f"{R}_height"
    if max_height and hcol in d:
        n0 = len(d)
        d = d[~(d[hcol] > max_height)]
        print(f"Height > {max_height} m: removed {n0 - len(d)} pixels")
    if "lc_snow" in d:
        d = d[~(d["lc_snow"] > 20)]
    return d


def daily(d, col, by=None):
    g = ["date"] + ([by] if by else [])
    x = d.dropna(subset=[col]).groupby(g)[col].median().reset_index()
    return x


def describe(d, col, by):
    """Table: N pixels, N days, pixel median, median of daily medians, IQR of daily medians."""
    rows = []
    for key, sub in d.dropna(subset=[col]).groupby(by):
        dd = sub.groupby("date")[col].median()
        rows.append({by: key, "N_pix": len(sub), "N_days": len(dd),
                     "median_pix": sub[col].median(), "median_days": dd.median(),
                     "q25_days": dd.quantile(.25), "q75_days": dd.quantile(.75)})
    return pd.DataFrame(rows)


def near_sites(d, sites_csv, exclude, r_km=25.0):
    if not Path(sites_csv).exists():
        return None
    s = pd.read_csv(sites_csv)
    s = s[~s.site.isin(exclude)]
    from scipy.spatial import cKDTree
    def xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    dist, _ = cKDTree(xyz(s.lat.values, s.lon.values)).query(xyz(d.lat.values, d.lon.values))
    return dist * 6371.0 <= r_km


def spearman_within(d, ycol, xcols):
    """Spearman correlations of anomalies relative to monthly medians (daily data, removes the annual cycle)."""
    from scipy.stats import spearmanr
    cols = [c for c in xcols if c in d and pd.api.types.is_numeric_dtype(d[c])]
    sub = d.dropna(subset=[ycol])
    if sub.empty:
        return pd.DataFrame()
    day = sub.groupby("date")[[ycol] + cols + ["month"]].median(numeric_only=True)
    day = day.dropna(subset=["month"])
    if day.empty:
        return pd.DataFrame()
    day["month"] = day["month"].round().astype(int)
    vals = day[[ycol] + cols]
    an = vals - vals.groupby(day["month"]).transform("median")
    rows = []
    for c in cols:
        m = an[[ycol, c]].dropna()
        if len(m) > 20:
            r, p = spearmanr(m[ycol], m[c])
            rows.append({"variable": c, "r_s": r, "p": p, "N_days": len(m)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--max-height", type=float, default=1000.0)
    ap.add_argument("--min-harp", type=int, default=1, help="min. number of HARP2 pixels within the radius (common L1C grid: 1)")
    ap.add_argument("--sites", default="output/aeronet_sites.csv")
    ap.add_argument("--out", default="results_pixelpairs")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = load(a.csv, a.max_height, a.min_harp)
    excl = ["Garmisch_KIT", "Zugspitze_KIT", "Innsbruck_MUI", "KITcube_Bolzano", "KLOCX_Kolsass",
            "Sterzing_Airfield", "Kanzelhohe_Obs", "HohenpeissenbergDWD"]
    md = ["# Pixel-level comparison (SPEXone as reference)\n",
          f"Pixels: {len(d)}, days: {d['date'].nunique()}; with HARP2: {d['d_harp'].notna().sum()}, "
          f"with OCI: {d['d_oci'].notna().sum()}, with both: {(d['d_harp'].notna() & d['d_oci'].notna()).sum()}\n"]

    # 1. all data and seasons
    for col, lab in [("d_harp", "HARP2 − SPEXone, AOD550"), ("d_harp_fine", "HARP2 − SPEXone, fine-mode AOD550"),
                     ("d_oci", "OCI − SPEXone, AOD550"), ("d_ho", "HARP2 − OCI, AOD550 (independent of SPEXone)")]:
        if d[col].notna().sum() == 0:
            continue
        t = describe(d.assign(all="all"), col, "all")
        s = describe(d, col, "season").set_index("season").reindex(SORDER).reset_index()
        md += [f"\n## {lab}\n", pd.concat([t.rename(columns={"all": "group"}),
                                            s.rename(columns={"season": "group"})]).round(3).to_markdown(index=False), "\n"]

    # 2. representativeness of the AERONET sites
    ns = near_sites(d, a.sites, excl)
    if ns is not None:
        d["near_aeronet"] = ns
        rows = []
        for col in ["d_harp", "d_harp_fine", "d_oci"]:
            for flag, sub in d.groupby("near_aeronet"):
                dd = sub.dropna(subset=[col]).groupby("date")[col].median()
                rows.append({"diff": col, "within 25 km of AERONET": flag, "N_days": len(dd), "median_days": dd.median()})
        md += ["\n## Pixels near AERONET sites vs whole domain\n", pd.DataFrame(rows).round(3).to_markdown(index=False), "\n"]

    # 3. months
    mon = {c: describe(d, c, "month").set_index("month") for c in ["d_harp", "d_harp_fine", "d_oci"] if d[c].notna().any()}
    if mon:
        tab = pd.concat({k: v[["N_days", "median_days"]] for k, v in mon.items()}, axis=1).round(3)
        md += ["\n## Monthly cycle (median of daily medians)\n", tab.to_markdown(), "\n"]

    # 4. land cover within seasons
    if "lc_dominant" in d:
        sub = d[d["lc_dominant"].isin(LC_MAIN) & (d["lc_dominant_pct"] >= 50)]
        rows = []
        for (se, lc), g in sub.dropna(subset=["d_harp"]).groupby(["season", "lc_dominant"]):
            dd = g.groupby("date")["d_harp"].median()
            if len(dd) >= 5:
                rows.append({"season": se, "land cover": lc, "N_days": len(dd), "median_days": dd.median(),
                             "q25": dd.quantile(.25), "q75": dd.quantile(.75)})
        if rows:
            md += ["\n## HARP2 − SPEXone by dominant land cover (≥50 % of the 0.05° cell)\n",
                   pd.DataFrame(rows).round(3).to_markdown(index=False), "\n"]

    # 5. SPEXone AOD bins, height, OCI cloud fraction
    d["aod_bin"] = pd.cut(d[f"aod_{R}"], [-0.1, 0.05, 0.1, 0.2, 0.4, 5])
    for col in ["d_harp", "d_oci"]:
        md += [f"\n## {col} by SPEXone AOD550\n", describe(d, col, "aod_bin").round(3).to_markdown(index=False), "\n"]
    if f"{R}_height" in d:
        d["h_bin"] = pd.cut(d[f"{R}_height"], [-100, 100, 200, 400, 1000])
        md += ["\n## d_harp by terrain height (m)\n", describe(d, "d_harp", "h_bin").round(3).to_markdown(index=False), "\n"]
    if f"{O}_cld_frac" in d:
        d["cf_bin"] = pd.cut(d[f"{O}_cld_frac"], [-0.01, 0.1, 0.3, 0.6, 1.0])
        md += ["\n## d_oci by OCI aerosol cloud fraction\n", describe(d, "d_oci", "cf_bin").round(3).to_markdown(index=False), "\n"]

    # 6. correlations within months
    xs = [f"{H}_fiso_550", f"{H}_kvol", f"{H}_ndvi", f"{H}_bpol", f"{R}_height", f"aod_{R}",
          "lc_crop", "lc_forest", "lc_mosaic", "lc_grass", "lc_urban"]
    for col in ["d_harp", "d_oci", "d_ho"]:
        try:
            sp = spearman_within(d, col, xs + ([f"{O}_cld_frac", f"sd_{O}"] if col in ("d_oci", "d_ho") else []))
        except Exception as ex:  # noqa
            print(f"Correlations for {col} skipped: {ex}")
            sp = pd.DataFrame()
        if len(sp):
            md += [f"\n## Spearman correlations of daily anomalies ({col})\n", sp.round(3).to_markdown(index=False), "\n"]

    (out / "stat_pixelpairs.md").write_text("\n".join(md))

    # --- rysunki ---
    if mon:
        fig, ax = plt.subplots(figsize=(7, 4))
        labs = {"d_harp": "HARP2 − SPEXone", "d_harp_fine": "HARP2 − SPEXone (fine mode)", "d_oci": "OCI − SPEXone"}
        sty = {"d_harp": (COLORS["HARP2_MAPOL"], "s", "-", "full"), "d_harp_fine": (COLORS["HARP2_MAPOL"], "s", "--", "none"),
               "d_oci": (COLORS["OCI_UAA"], "^", "-", "full")}
        for k, v in mon.items():
            v = v.reindex(range(1, 13))
            col, mk, ls, fs = sty[k]
            ax.plot(v.index, v["median_days"], marker=mk, ls=ls, color=col, mfc=col if fs == "full" else "white",
                    label=labs[k])
            ax.fill_between(v.index, v["q25_days"], v["q75_days"], color=col, alpha=0.12 if fs == "full" else 0.06, lw=0)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(1, 13)); ax.set_xlabel("Month"); ax.set_ylabel("AOD$_{550}$ difference")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(out / "fig_pp_monthly.png", dpi=200); plt.close(fig)

    if "lc_dominant" in d:
        sub = d[d["lc_dominant"].isin(LC_MAIN) & (d["lc_dominant_pct"] >= 50)]
        day = sub.dropna(subset=["d_harp"]).groupby(["date", "season", "lc_dominant"])["d_harp"].median().reset_index()
        if len(day):
            fig, axs = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
            for ax, se in zip(axs, SORDER):
                g = day[day.season == se]
                data = [g[g.lc_dominant == lc]["d_harp"].values for lc in LC_MAIN]
                ax.boxplot(data, showfliers=False)
                ax.set_xticks(range(1, len(LC_MAIN) + 1)); ax.set_xticklabels(LC_MAIN, rotation=45, fontsize=8)
                ax.axhline(0, color="k", lw=0.8); ax.set_title(se)
            axs[0].set_ylabel("HARP2 − SPEXone AOD$_{550}$")
            fig.tight_layout(); fig.savefig(out / "fig_pp_landcover.png", dpi=200); plt.close(fig)

    g = d.dropna(subset=["d_harp"]).copy()
    if len(g):
        g["glat"] = (g.lat // 0.25) * 0.25; g["glon"] = (g.lon // 0.25) * 0.25
        fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
        xe = 10 + np.arange(81) * 0.25; ye = 45 + np.arange(53) * 0.25
        for ax, se in zip(axs, SORDER):
            m = g[g.season == se].groupby(["glat", "glon"])["d_harp"].agg(["median", "size"]).reset_index()
            m = m[m["size"] >= 5]
            grid = np.full((52, 80), np.nan)
            ii = np.round((m.glat.values - 45) / 0.25).astype(int); jj = np.round((m.glon.values - 10) / 0.25).astype(int)
            ok = (ii >= 0) & (ii < 52) & (jj >= 0) & (jj < 80)
            grid[ii[ok], jj[ok]] = m["median"].values[ok]
            sc = ax.pcolormesh(xe, ye, grid, cmap="RdBu_r", vmin=-0.15, vmax=0.15, shading="flat", rasterized=True)
            add_borders(ax)
            ax.set_title(se); ax.set_xlim(10, 30); ax.set_ylim(45, 58); ax.set_aspect(1 / np.cos(np.radians(51.5)))
            ax.set_xlabel("Longitude (°E)")
        axs[0].set_ylabel("Latitude (°N)")
        for ax in axs[1:]:
            ax.tick_params(labelleft=False)
        fig.colorbar(sc, ax=axs, label="HARP2 − SPEXone AOD$_{550}$", shrink=0.8)
        fig.savefig(out / "fig_pp_map_harp2.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"Results -> {out}/stat_pixelpairs.md, fig_pp_*.png")


if __name__ == "__main__":
    main()
