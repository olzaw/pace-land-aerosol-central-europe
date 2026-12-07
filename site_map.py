"""Map of the study area with the AERONET sites used in the PACE comparison (Fig. 1).

The map covers exactly the analysis domain (10-30 E, 45-58 N), as required by RSE
(no map larger than the bounding box of the study area).

Usage:
  python site_map.py output/aeronet_sites.csv output/matchups_full.csv [out_prefix]
  (without arguments: draft with approximate coordinates and counts from summary_full, 20.11.2026)

Output: <out_prefix>.png (300 dpi) and <out_prefix>.pdf; default prefix fig01_study_area.

Requires: matplotlib, basemap, basemap-data  (pip install basemap basemap-data)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.basemap import Basemap

BBOX = (10.0, 45.0, 30.0, 58.0)              # W, S, E, N - analysis domain = map extent
MOUNTAIN = {"Garmisch_KIT", "Zugspitze_KIT", "Innsbruck_MUI", "KITcube_Bolzano", "KLOCX_Kolsass",
            "Sterzing_Airfield", "Kanzelhohe_Obs", "HohenpeissenbergDWD"}
POLAND = {"Warsaw_UW", "Strzyzow", "Belsk", "Raciborz", "Wroclaw_UWR", "POLWET_Rzecin", "Debrzyna_PULS"}
C_PL, C_OTHER, C_EXCL = "#2a78d6", "#eb6834", "#7d7d78"

# map colours (variant C)
LAND = "#dce8d2"
WATER = "#d3dee6"
BORDER = "#9a9f92"

DRAFT_SITES = {  # site: (lat, lon) - approximate, for the draft only
    "Warsaw_UW": (52.21, 20.98), "Strzyzow": (49.88, 21.86), "Belsk": (51.84, 20.79),
    "Raciborz": (50.08, 18.19), "Wroclaw_UWR": (51.11, 17.06), "POLWET_Rzecin": (52.76, 16.31),
    "Debrzyna_PULS": (53.95, 18.92),
    "Vienna_BOKU": (48.24, 16.33), "Melpitz": (51.53, 12.93), "Leipzig": (51.35, 12.43),
    "CLUJ_UBB": (46.77, 23.55), "MetObs_Lindenberg": (52.21, 14.12), "Greifswald_Univ": (54.09, 13.41),
    "Moldova": (47.00, 28.82), "Minsk": (53.92, 27.60), "Munich_University": (48.15, 11.57),
    "Kosetice_NAOK": (49.57, 15.08), "Timisoara": (45.74, 21.23), "Poprad-Ganovce": (49.03, 20.32),
    "Iasi_LOASL": (47.19, 27.56), "Brno_Airport": (49.15, 16.69), "Galati_Rexdan": (45.44, 28.03),
    "Sirmione_Museo_GC": (45.50, 10.61),
    "Kanzelhohe_Obs": (46.68, 13.90), "HohenpeissenbergDWD": (47.80, 11.01), "Garmisch_KIT": (47.48, 11.06),
    "KITcube_Bolzano": (46.50, 11.35), "Innsbruck_MUI": (47.26, 11.38), "KLOCX_Kolsass": (47.30, 11.64),
    "Sterzing_Airfield": (46.88, 11.46), "Zugspitze_KIT": (47.42, 10.98),
}
DRAFT_FULL = {  # full collocations (3 products + AERONET), summary_full.md 20.11.2026
    "Warsaw_UW": 16, "Strzyzow": 13, "Belsk": 13, "Vienna_BOKU": 12, "Melpitz": 12, "Leipzig": 11,
    "CLUJ_UBB": 10, "MetObs_Lindenberg": 10, "Raciborz": 10, "Greifswald_Univ": 9, "Moldova": 9, "Minsk": 6,
    "Munich_University": 6, "Wroclaw_UWR": 6, "POLWET_Rzecin": 5, "Kosetice_NAOK": 5, "Timisoara": 4,
    "Poprad-Ganovce": 4, "Debrzyna_PULS": 3, "Iasi_LOASL": 3, "Brno_Airport": 1, "Galati_Rexdan": 0,
    "Sirmione_Museo_GC": 0, "Kanzelhohe_Obs": 5, "HohenpeissenbergDWD": 3, "Garmisch_KIT": 2,
    "KITcube_Bolzano": 1, "Innsbruck_MUI": 1, "KLOCX_Kolsass": 0, "Sterzing_Airfield": 0, "Zugspitze_KIT": 0,
}

LABELS = {"Warsaw_UW": "Warsaw", "Wroclaw_UWR": "Wrocław", "Raciborz": "Racibórz", "Strzyzow": "Strzyżów",
          "POLWET_Rzecin": "Rzecin", "Debrzyna_PULS": "Debrzyna", "Belsk": "Belsk",
          "Munich_University": "Munich", "MetObs_Lindenberg": "Lindenberg", "Greifswald_Univ": "Greifswald",
          "Kosetice_NAOK": "Košetice", "CLUJ_UBB": "Cluj", "Iasi_LOASL": "Iași", "Vienna_BOKU": "Vienna",
          "Brno_Airport": "Brno", "Galati_Rexdan": "Galați", "Sirmione_Museo_GC": "Sirmione",
          "Timisoara": "Timișoara", "Moldova": "Chișinău", "Poprad-Ganovce": "Poprad-Gánovce"}
OFFSETS = {"Belsk": (6, -9), "Warsaw_UW": (6, 5), "Leipzig": (-6, -10), "Melpitz": (6, 2),
           "MetObs_Lindenberg": (6, 2), "Brno_Airport": (6, -8), "Vienna_BOKU": (6, -7),
           "Iasi_LOASL": (-6, 6), "Moldova": (-6, -9), "CLUJ_UBB": (-7, -8), "Galati_Rexdan": (-6, -6),
           "Poprad-Ganovce": (6, -7), "Strzyzow": (6, -3), "Kosetice_NAOK": (-6, 6), "Munich_University": (-6, 6),
           "Sirmione_Museo_GC": (6, 4)}
RIGHT_ALIGN = {"CLUJ_UBB", "Moldova", "Leipzig", "Iasi_LOASL", "Kosetice_NAOK", "Munich_University", "Galati_Rexdan"}


def short(name):
    return LABELS.get(name, name.replace("_", " "))


def load(argv):
    if len(argv) >= 3:
        s = pd.read_csv(argv[1])[["site", "lat", "lon"]]
        m = pd.read_csv(argv[2], low_memory=False)
        prods = [c[2:] for c in m.columns if c.startswith("n_") and not c.startswith("n_aeronet")]
        full = (m.n_aeronet > 0)
        for p in prods:
            full &= m[f"n_{p}"] > 0
        n = m[full].groupby("site").size()
        s = s[s.site.isin(m.site.unique())].copy()
        s["n_full"] = s.site.map(n).fillna(0).astype(int)
        return s, False
    rows = [{"site": k, "lat": v[0], "lon": v[1], "n_full": DRAFT_FULL.get(k, 0)} for k, v in DRAFT_SITES.items()]
    return pd.DataFrame(rows), True


def main(argv):
    s, draft = load(argv)
    out = argv[3] if len(argv) > 3 else ("fig01_study_area_draft" if draft else "fig01_study_area")
    w, so, e, n = BBOX
    s = s[(s.lon >= w) & (s.lon <= e) & (s.lat >= so) & (s.lat <= n)].copy()
    s["excluded"] = s.site.isin(MOUNTAIN)
    s["poland"] = s.site.isin(POLAND)

    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    # Mercator over exactly the analysis domain: the map frame is the domain boundary
    bm = Basemap(projection="merc", llcrnrlon=w, llcrnrlat=so, urcrnrlon=e, urcrnrlat=n,
                 lat_ts=51.5, resolution="i", ax=ax)
    bm.drawmapboundary(fill_color=WATER, linewidth=0.8, color="#555")
    bm.fillcontinents(color=LAND, lake_color=WATER, zorder=1)
    bm.drawcoastlines(linewidth=0.5, color=BORDER, zorder=2)
    bm.drawcountries(linewidth=0.55, color=BORDER, zorder=2)
    bm.drawparallels(np.arange(46, 59, 2), labels=[1, 0, 0, 0], linewidth=0.3, color="#c9c9c4",
                     fontsize=8, textcolor="#555", dashes=[2, 2], zorder=1.5)
    bm.drawmeridians(np.arange(10, 31, 5), labels=[0, 0, 0, 1], linewidth=0.3, color="#c9c9c4",
                     fontsize=8, textcolor="#555", dashes=[2, 2], zorder=1.5)

    def size(nf):
        return 18 + 14 * nf

    used = s[~s.excluded]
    for _, r in used.iterrows():
        x, y = bm(r.lon, r.lat)
        ax.scatter(x, y, s=size(r.n_full), color=C_PL if r.poland else C_OTHER, edgecolor="white",
                   linewidth=1.2, zorder=5)
        dx, dy = OFFSETS.get(r.site, (6, 2))
        ax.annotate(short(r.site), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                    color="#222", ha="right" if r.site in RIGHT_ALIGN else "left", va="center", zorder=6)
    exc = s[s.excluded]
    x, y = bm(exc.lon.values, exc.lat.values)
    ax.scatter(x, y, s=26, marker="^", facecolor="none", edgecolor=C_EXCL, linewidth=1.1, zorder=4)

    h = [Line2D([], [], marker="o", ls="", color=C_PL, mec="white", ms=8, label="AERONET site, Poland"),
         Line2D([], [], marker="o", ls="", color=C_OTHER, mec="white", ms=8, label="AERONET site, other"),
         Line2D([], [], marker="^", ls="", mfc="none", mec=C_EXCL, ms=7, label="excluded (mountain site)")]
    leg1 = ax.legend(handles=h, loc="upper left", frameon=True, framealpha=0.92, edgecolor="#ccc", fontsize=8)
    ax.add_artist(leg1)
    sz = [Line2D([], [], marker="o", ls="", color="#9aa3ad", mec="white", ms=np.sqrt(size(v)), label=str(v))
          for v in (1, 5, 10, 15)]
    ax.legend(handles=sz, title="Number of collocations with all three PACE products and AERONET",
              loc="upper center", bbox_to_anchor=(0.5, -0.05), frameon=False, fontsize=8, title_fontsize=8,
              ncol=4, columnspacing=2.0, handletextpad=0.4, borderpad=0.2)
    if draft:
        ax.set_title("DRAFT - approximate site coordinates", fontsize=9, color="#b00")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {out}.png/.pdf; sites used: {len(used)}, excluded: {len(exc)}")


if __name__ == "__main__":
    main(sys.argv)
