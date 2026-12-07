"""PACE vs AERONET collocations: AOD550 statistics, seasons, AOD bins, satellite-satellite, scatter plots.
Usage: python matchups_stats.py output/matchups_full.csv [output_dir]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

f = sys.argv[1] if len(sys.argv) > 1 else "matchups_full.csv"
out = Path(sys.argv[2] if len(sys.argv) > 2 else "results")
out.mkdir(exist_ok=True)

PRODS = {"SPEX_RTAP": "SPEXone RemoTAP", "OCI_UAA": "OCI UAA", "HARP2_MAPOL": "HARP2 FastMAPOL"}
from pace_style import COLORS, MARKERS
MOUNTAIN = {"Garmisch_KIT", "Zugspitze_KIT", "Innsbruck_MUI", "KITcube_Bolzano", "KLOCX_Kolsass",
            "Sterzing_Airfield", "Kanzelhohe_Obs", "HohenpeissenbergDWD"}
POLAND = {"Warsaw_UW", "Strzyzow", "Belsk", "Raciborz", "Wroclaw_UWR", "POLWET_Rzecin", "Debrzyna_PULS"}

m = pd.read_csv(f)
m["time"] = pd.to_datetime(m["time"], utc=True, format="mixed")
m["season"] = m["time"].dt.month.map({12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                                      6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"})
m["mountain"] = m.site.isin(MOUNTAIN)
m["poland"] = m.site.isin(POLAND)
m["has_aer"] = m.n_aeronet > 0
for p in PRODS:
    m[f"has_{p}"] = m[f"n_{p}"] > 0
m["all3"] = m.has_aer & m.has_SPEX_RTAP & m.has_OCI_UAA & m.has_HARP2_MAPOL


def stats(sat, ref):
    sat, ref = np.asarray(sat, float), np.asarray(ref, float)
    ok = np.isfinite(sat) & np.isfinite(ref)
    sat, ref = sat[ok], ref[ok]
    n = len(sat)
    if n < 3:
        return {"N": n}
    d = sat - ref
    ee = 0.05 + 0.15 * ref                           # MODIS Dark Target land expected-error envelope
    in_ee = np.mean(np.abs(d) <= ee)
    in_uaa = np.mean((d <= 0.06 + 0.15 * ref) & (d >= -0.05 - 0.10 * ref))  # obwiednia UAA (ATBD)
    r = np.corrcoef(sat, ref)[0, 1]
    # reduced-major-axis (RMA) regression - both variables with errors
    slope = np.sign(r) * np.std(sat) / np.std(ref)
    icpt = np.mean(sat) - slope * np.mean(ref)
    return {"N": n, "R": r, "bias": d.mean(), "bias_med": np.median(d), "bias_rel_%": 100 * d.mean() / ref.mean(),
            "MAE": np.abs(d).mean(), "RMSE": np.sqrt((d ** 2).mean()), "slope_RMA": slope, "icpt_RMA": icpt,
            "in_EE_DT_%": 100 * in_ee, "in_EE_UAA_%": 100 * in_uaa,
            "AOD_ref_med": np.median(ref), "AOD_sat_med": np.median(sat)}


def table(df, label):
    rows = []
    for p, name in PRODS.items():
        s = stats(df[f"aod_{p}"], df["aeronet_aod550"])
        rows.append({"sample": label, "product": name, **s})
    return rows


rows = []
base = m[m.has_aer]
rows += table(base, "all pairs with AERONET")
rows += table(base[~base.mountain], "pairs, no mountain sites")
rows += table(m[m.all3], "common sample (3 products + AERONET)")
c = m[m.all3 & ~m.mountain]
rows += table(c, "common, no mountain sites")
rows += table(c[c.poland], "common, no mountain sites, Poland")
rows += table(c[~c.poland], "common, no mountain sites, outside Poland")
T = pd.DataFrame(rows)

# seasons and AOD bins, common sample without mountain sites
srows = []
for s_ in ["DJF", "MAM", "JJA", "SON"]:
    for p, name in PRODS.items():
        d = c[c.season == s_]
        srows.append({"season": s_, "product": name, **stats(d[f"aod_{p}"], d["aeronet_aod550"])})
S = pd.DataFrame(srows)[["season", "product", "N", "bias", "RMSE", "R", "in_EE_DT_%"]]
bins = [0, 0.05, 0.1, 0.2, 1]
c = c.assign(aod_bin=pd.cut(c.aeronet_aod550, bins))
brows = []
for b, d in c.groupby("aod_bin", observed=True):
    for p, name in PRODS.items():
        brows.append({"AERONET AOD": str(b), "product": name, **stats(d[f"aod_{p}"], d["aeronet_aod550"])})
B = pd.DataFrame(brows)[["AERONET AOD", "product", "N", "bias", "bias_rel_%", "RMSE"]]

# satellite-satellite on the common sample
pairs = []
for a, b in [("SPEX_RTAP", "OCI_UAA"), ("SPEX_RTAP", "HARP2_MAPOL"), ("OCI_UAA", "HARP2_MAPOL")]:
    s = stats(c[f"aod_{b}"], c[f"aod_{a}"])
    pairs.append({"pair (y vs x)": f"{PRODS[b]} vs {PRODS[a]}", **{k: s[k] for k in ["N", "R", "bias", "RMSE", "slope_RMA", "icpt_RMA"]}})
P = pd.DataFrame(pairs)

fmt = lambda df: df.round(3).to_markdown(index=False)
md = ["# PACE vs AERONET – quick look at collocations (AOD 550 nm)", "",
      f"File: {Path(f).name}; collocations: {len(m)}, with AERONET: {int(m.has_aer.sum())}, "
      f"common sample of 3 products + AERONET: {int(m.all3.sum())} (without mountain sites: {int((m.all3 & ~m.mountain).sum())}).",
      "Criteria: radius 25 km, ±30 min, QA = 0, AERONET Level 1.5 (AOD550 from AOD500 and AE440–870). "
      "Satellite value = mean of valid pixels within the radius.",
      "Envelopes: EE_DT = ±(0.05 + 0.15·AOD) (MODIS Dark Target over land); EE_UAA = +0.06+0.15·AOD / −0.05−0.10·AOD (UAA ATBD).",
      "Regression: reduced major axis (RMA).", "",
      "## Statistics vs AERONET", "", fmt(T), "",
      "## Common sample without mountain sites – by season", "", fmt(S), "",
      "## Common sample without mountain sites – by AERONET AOD", "", fmt(B), "",
      "## Satellite vs satellite (common sample without mountain sites)", "", fmt(P), ""]
(out / "statistics.md").write_text("\n".join(md))
T.to_csv(out / "statistics.csv", index=False)

# --- scatter plots: common sample without mountain sites ---
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555"})
fig, axs = plt.subplots(1, 3, figsize=(12, 4.3), sharex=True, sharey=True)
lim = 0.5
xx = np.linspace(0, lim, 50)
for ax, (p, name) in zip(axs, PRODS.items()):
    x, y = c["aeronet_aod550"], c[f"aod_{p}"]
    ax.fill_between(xx, xx - (0.05 + 0.15 * xx), xx + (0.05 + 0.15 * xx), color="#e8e8e6", lw=0, zorder=0)
    ax.plot(xx, xx, color="#999", lw=1, zorder=1)
    ax.scatter(x, y, s=34, marker=MARKERS[p], color=COLORS[p], edgecolor="white", linewidth=1, alpha=0.9, zorder=3)
    s = stats(y, x)
    ax.text(0.03, 0.97, f"N = {s['N']}\nbias = {s['bias']:+.3f}\nRMSE = {s['RMSE']:.3f}\nR = {s['R']:.2f}\n"
                        f"within EE: {s['in_EE_DT_%']:.0f}%", transform=ax.transAxes, va="top", fontsize=9, color="#333")
    ax.set_title(name, color="#222", fontsize=11)
    ax.set_xlim(0, lim); ax.set_ylim(-0.05, lim)
    ax.set_xlabel("AERONET AOD 550 nm")
    ax.grid(color="#eee", lw=0.6)
axs[0].set_ylabel("PACE AOD 550 nm")
fig.suptitle("PACE vs AERONET, common sample (mountain sites excluded); grey band: EE ±(0.05 + 0.15·AOD)",
             fontsize=10, color="#555")
fig.tight_layout()
fig.savefig(out / "scatter_vs_aeronet.png", dpi=200)

# --- satelita vs satelita ---
fig, axs = plt.subplots(1, 3, figsize=(12, 4.3))
for ax, (a, b) in zip(axs, [("SPEX_RTAP", "OCI_UAA"), ("SPEX_RTAP", "HARP2_MAPOL"), ("OCI_UAA", "HARP2_MAPOL")]):
    ax.plot(xx, xx, color="#999", lw=1)
    ax.scatter(c[f"aod_{a}"], c[f"aod_{b}"], s=34, color="#5f6b7a", edgecolor="white", linewidth=1, alpha=0.9)
    ax.set_xlim(-0.05, lim); ax.set_ylim(-0.05, lim)
    ax.set_xlabel(f"{PRODS[a]} AOD 550 nm"); ax.set_ylabel(f"{PRODS[b]} AOD 550 nm")
    ax.grid(color="#eee", lw=0.6)
fig.suptitle("PACE products on common collocations (mountain sites excluded)", fontsize=10, color="#555")
fig.tight_layout()
fig.savefig(out / "scatter_sat_sat.png", dpi=200)

# --- bias vs AOD AERONET ---
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.axhline(0, color="#999", lw=1)
for p, name in PRODS.items():
    grp = c.groupby("aod_bin", observed=True)
    g = grp.apply(lambda d: (d[f"aod_{p}"] - d.aeronet_aod550).median(), include_groups=False)
    mids = grp["aeronet_aod550"].median().values   # median AERONET AOD in the bin
    ax.plot(mids, g.values, "-", marker=MARKERS[p], color=COLORS[p], lw=2, ms=8, mec="white", mew=1.5, label=name)
ax.set_xlabel("AERONET AOD 550 nm (bin median; bins <0.05, 0.05–0.1, 0.1–0.2, >0.2)")
ax.set_ylabel("median difference PACE − AERONET")
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
ax.grid(color="#eee", lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(out / "bias_vs_aod.png", dpi=200)
print("\n".join(md))
