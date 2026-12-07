"""HARP2 seasonal AOD bias vs retrieved surface parameters (QA = 0, common sample, mountain sites excluded)."""
import sys, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.simplefilter("ignore")
f = sys.argv[1] if len(sys.argv) > 1 else "matchups_full.csv"
M = {"Garmisch_KIT","Zugspitze_KIT","Innsbruck_MUI","KITcube_Bolzano","KLOCX_Kolsass","Sterzing_Airfield","Kanzelhohe_Obs","HohenpeissenbergDWD"}
m = pd.read_csv(f, low_memory=False); m = m[~m.site.isin(M)]
c = m[(m.n_aeronet>0)&(m.n_SPEX_RTAP>0)&(m.n_OCI_UAA>0)&(m.n_HARP2_MAPOL>0)].copy()
c["time"] = pd.to_datetime(c.time, format="mixed")
c["season"] = c.time.dt.month.map({12:"DJF",1:"DJF",2:"DJF",3:"MAM",4:"MAM",5:"MAM",6:"JJA",7:"JJA",8:"JJA",9:"SON",10:"SON",11:"SON"})
c["dH"] = c.aod_HARP2_MAPOL - c.aeronet_aod550
c["dH_fine"] = np.nan
V = {"HARP2_MAPOL_kvol":"HARP2 BRDF volumetric kernel (kvol)", "HARP2_MAPOL_kgeo":"HARP2 BRDF geometric kernel (kgeo)",
     "HARP2_MAPOL_bpol":"HARP2 BPDF scaling (bpol)", "HARP2_MAPOL_fiso_550":"HARP2 isotropic reflectance 550 nm (fiso)",
     "HARP2_MAPOL_fiso_870":"HARP2 isotropic reflectance 870 nm (fiso)", "HARP2_MAPOL_ndvi":"HARP2 NDVI",
     "SPEX_RTAP_ross_thick":"SPEXone BRDF Ross-thick", "SPEX_RTAP_bpdf_scale":"SPEXone BPDF scaling"}
S = ["DJF","MAM","JJA","SON"]
L = ["# HARP2 seasonal AOD bias vs retrieved surface parameters", "",
     f"Common sample, mountain sites excluded, QA = 0: N = {len(c)}.", "",
     "## Seasonal medians", "", c.groupby("season")[list(V)+["dH"]].median().reindex(S).T.round(3).rename(index=V).to_markdown(), ""]
rows = []
for v, lab in V.items():
    d = c[[v,"dH","season"]].dropna().copy()
    d["rv"] = d.groupby("season")[v].transform(lambda x: x-x.median())
    d["rd"] = d.groupby("season").dH.transform(lambda x: x-x.median())
    rows.append({"variable": lab, "N": len(d), "Spearman r (all)": d[[v,"dH"]].corr(method="spearman").iloc[0,1],
                 "Spearman r (within season)": d[["rv","rd"]].corr(method="spearman").iloc[0,1]})
L += ["## Rank correlation of the HARP2 bias with surface parameters", "",
      "'Within season': both variables expressed as anomalies from their seasonal median.", "",
      pd.DataFrame(rows).round(2).to_markdown(index=False), ""]
# OLS: bias ~ season (+ surface)
def ols(cols):
    X = pd.get_dummies(c.season, drop_first=True).astype(float)
    for k in cols: X[k] = c[k]
    X["const"] = 1.0
    ok = X.notna().all(1) & c.dH.notna()
    y = c.dH[ok].values; A = X[ok].values
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - ((y - A@b)**2).sum()/((y-y.mean())**2).sum()
    return r2, dict(zip(X.columns, b))
r0, _ = ols([]); r1, b1 = ols(["HARP2_MAPOL_kvol"]); r2_, b2 = ols(["HARP2_MAPOL_kvol","HARP2_MAPOL_fiso_550"])
r3, b3 = ols(["HARP2_MAPOL_kvol","HARP2_MAPOL_fiso_550","HARP2_MAPOL_bpol"])
X = c[["HARP2_MAPOL_kvol","HARP2_MAPOL_fiso_550","HARP2_MAPOL_bpol"]].assign(const=1.0); ok = X.notna().all(1)
bb, *_ = np.linalg.lstsq(X[ok].values, c.dH[ok].values, rcond=None); yy = c.dH[ok].values
r_surf = 1 - ((yy - X[ok].values@bb)**2).sum()/((yy-yy.mean())**2).sum()
L += ["## Linear models of the HARP2 bias (explained variance R²)", "",
      "| model | R² |", "|---|---|",
      f"| season only | {r0:.3f} |", f"| surface only (kvol + fiso550 + bpol) | {r_surf:.3f} |",
      f"| season + kvol | {r1:.3f} |", f"| season + kvol + fiso550 | {r2_:.3f} |", f"| season + kvol + fiso550 + bpol | {r3:.3f} |", "",
      f"Coefficients (season + kvol + fiso550 + bpol): " + ", ".join(f"{k} = {v:+.3f}" for k, v in b3.items()), ""]
open("surface_harp2.md","w").write("\n".join(L)); print("\n".join(L))
# figure
from pace_style import SEASON_COLORS as COLS, SEASON_MARKERS as SMK
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#888"})
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, v in zip(axs, ["HARP2_MAPOL_kvol","HARP2_MAPOL_fiso_550","HARP2_MAPOL_bpol"]):
    ax.axhline(0, color="#999", lw=1)
    for s in S:
        d = c[c.season==s]
        ax.scatter(d[v], d.dH, s=26, marker=SMK[s], color=COLS[s], edgecolor="white", lw=0.8, label=s)
    ax.set_xlabel(V[v]); ax.grid(color="#eee", lw=0.6)
axs[0].set_ylabel("HARP2 − AERONET AOD 550 nm"); axs[0].legend(frameon=False, fontsize=8, title="season", title_fontsize=8)
fig.suptitle("HARP2 AOD bias vs retrieved surface parameters (QA = 0, common sample)", fontsize=10, color="#444")
fig.tight_layout(); fig.savefig("fig_harp2_surface.png", dpi=200)
