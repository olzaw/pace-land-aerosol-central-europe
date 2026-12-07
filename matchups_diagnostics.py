"""PACE vs AERONET – diagnostics, spectral and microphysical comparison (matchups with extra_vars).
Usage: python matchups_diagnostics.py output/matchups_full.csv [output_dir]

"""
import sys
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.simplefilter("ignore", RuntimeWarning)
f = sys.argv[1] if len(sys.argv) > 1 else "matchups_full.csv"
out = Path(sys.argv[2] if len(sys.argv) > 2 else "results_v2")
out.mkdir(exist_ok=True)

P = {"SPEX_RTAP": "SPEXone RemoTAP", "OCI_UAA": "OCI UAA", "HARP2_MAPOL": "HARP2 FastMAPOL"}
from pace_style import COLORS as COL, MARKERS as MK
MK_BY_COL = {COL[k]: MK[k] for k in COL}
MOUNTAIN = {"Garmisch_KIT", "Zugspitze_KIT", "Innsbruck_MUI", "KITcube_Bolzano", "KLOCX_Kolsass",
            "Sterzing_Airfield", "Kanzelhohe_Obs", "HohenpeissenbergDWD"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555",
                     "axes.labelcolor": "#333", "axes.titlesize": 10})

m = pd.read_csv(f, low_memory=False)
m = m[~m.site.isin(MOUNTAIN)].copy()
m["time"] = pd.to_datetime(m["time"], utc=True, format="mixed")
m["season"] = m.time.dt.month.map({12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                                   6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"})
full = (m.n_aeronet > 0)
for p in P:
    full &= m[f"n_{p}"] > 0
c = m[full].copy()
A = c["aeronet_aod550"]
for p in P:
    c[f"d_{p}"] = c[f"aod_{p}"] - A

# AERONET AOD interpolated (log-log) to any wavelength
AW = np.array([340, 380, 440, 500, 675, 870, 1020])


def aer_at(df, wl):
    vals = np.log(df[[f"aeronet_aod{w}" for w in AW]].clip(lower=1e-4).values)
    x = np.log(AW)
    res = np.full(len(df), np.nan)
    for i, row in enumerate(vals):
        ok = np.isfinite(row)
        if ok.sum() >= 3:
            res[i] = np.exp(np.interp(np.log(wl), x[ok], row[ok]))
    return res


def st(sat, ref):
    sat, ref = np.asarray(sat, float), np.asarray(ref, float)
    ok = np.isfinite(sat) & np.isfinite(ref)
    sat, ref = sat[ok], ref[ok]
    if len(sat) < 5:
        return {"N": len(sat)}
    d = sat - ref
    return {"N": len(sat), "R": np.corrcoef(sat, ref)[0, 1], "bias": d.mean(), "bias_med": np.median(d),
            "RMSE": np.sqrt((d ** 2).mean()), "ref_med": np.median(ref), "sat_med": np.median(sat)}


def scatter(ax, x, y, color, lim, title, xlabel, ylabel, ee=None):
    xx = np.linspace(lim[0], lim[1], 50)
    if ee:
        ax.fill_between(xx, xx - ee(xx), xx + ee(xx), color="#e8e8e6", lw=0, zorder=0)
    ax.plot(xx, xx, color="#999", lw=1, zorder=1)
    ax.scatter(x, y, s=30, marker=MK_BY_COL.get(color, "o"), color=color, edgecolor="white", linewidth=0.9, alpha=0.9, zorder=3)
    s = st(y, x)
    if s["N"] >= 5:
        ax.text(0.03, 0.97, f"N = {s['N']}\nbias = {s['bias']:+.3f}\nRMSE = {s['RMSE']:.3f}\nR = {s['R']:.2f}",
                transform=ax.transAxes, va="top", fontsize=8, color="#333")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(color="#eee", lw=0.6)


md = ["# PACE vs AERONET – diagnostics, spectral and microphysical comparison", "",
      f"Input: {Path(f).name}. Mountain sites excluded. Common sample (all three products + AERONET): N = {len(c)}.",
      f"Period of collocations: {c.time.min():%Y-%m-%d} – {c.time.max():%Y-%m-%d}. AERONET Level 1.5.", ""]
fmt = lambda df: df.round(3).to_markdown(index=False)

# ---------------------------------------------------------------- 1. sensitivity (no recomputation)
rows = []
subsets = {
    "all (reference)": np.ones(len(c), bool),
    "OCI scene SD < 0.05": (c.sd_OCI_UAA < 0.05).values,
    "HARP2 scene SD < 0.05": (c.sd_HARP2_MAPOL < 0.05).values,
    "all three SD < 0.05": ((c.sd_OCI_UAA < 0.05) & (c.sd_HARP2_MAPOL < 0.05) & (c.sd_SPEX_RTAP < 0.05)).values,
    "OCI ≥ 10 pixels": (c.n_OCI_UAA >= 10).values,
    "OCI cloud fraction < 0.3": (c.OCI_UAA_cld_frac < 0.3).values,
    "≥ 3 AERONET obs. in window": (c.n_aeronet >= 3).values,
}
for name, msk in subsets.items():
    d = c[msk]
    for p, lab in P.items():
        s = st(d[f"aod_{p}"], d.aeronet_aod550)
        rows.append({"subset": name, "product": lab, **{k: s.get(k) for k in ["N", "bias", "RMSE", "R"]}})
S1 = pd.DataFrame(rows)
md += ["## 1. Sensitivity of AOD550 statistics to sample filters", "",
       "Filters that do not require re-running the collocation (radius, time window and QA variants do).", "",
       fmt(S1), ""]

# ---------------------------------------------------------------- 2. bias diagnostics
c["harp_ndvi_bin"] = pd.cut(c.HARP2_MAPOL_ndvi, [-1, 0.4, 0.55, 0.7, 1])
c["harp_wsa_bin"] = pd.cut(c.HARP2_MAPOL_wsa_670, [0, 0.05, 0.08, 0.12, 1])
c["oci_cf_bin"] = pd.cut(c.OCI_UAA_cld_frac, [-0.01, 0.1, 0.3, 0.6, 1.01])
tabs = []
for col, lab in [("harp_ndvi_bin", "HARP2 NDVI"), ("harp_wsa_bin", "HARP2 white-sky albedo 670 nm"),
                 ("season", "season")]:
    g = c.groupby(col, observed=True)["d_HARP2_MAPOL"].agg(["count", "mean", "median"]).reset_index()
    g.columns = [lab, "N", "bias_mean", "bias_median"]
    tabs.append((f"HARP2 AOD550 bias vs {lab}", g))
for col, lab in [("oci_cf_bin", "OCI aerosol cloud fraction"), ("season", "season")]:
    g = c.groupby(col, observed=True)["d_OCI_UAA"].agg(["count", "mean", "median", "std"]).reset_index()
    g.columns = [lab, "N", "bias_mean", "bias_median", "diff_SD"]
    tabs.append((f"OCI AOD550 bias vs {lab}", g))
corr = []
for p, cands in {"HARP2_MAPOL": ["HARP2_MAPOL_ndvi", "HARP2_MAPOL_wsa_670", "HARP2_MAPOL_wsa_870", "HARP2_MAPOL_chi2",
                                 "HARP2_MAPOL_nv_ref", "HARP2_MAPOL_fmf_550", "OCI_UAA_sza", "SPEX_RTAP_scat_min",
                                 "aeronet_sda_coarse500", "aeronet_ae440_870", "aeronet_aod550"],
                 "OCI_UAA": ["OCI_UAA_cld_frac", "sd_OCI_UAA", "n_OCI_UAA", "OCI_UAA_sza", "OCI_UAA_vza",
                             "aeronet_ae440_870", "aeronet_aod550"],
                 "SPEX_RTAP": ["SPEX_RTAP_chi2", "SPEX_RTAP_scat_min", "SPEX_RTAP_scat_max", "SPEX_RTAP_sza",
                               "SPEX_RTAP_height", "aeronet_sda_fine500", "aeronet_sda_coarse500",
                               "aeronet_ae440_870", "aeronet_aod550"]}.items():
    for v in cands:
        ok = c[[v, f"d_{p}"]].dropna()
        if len(ok) > 10:
            corr.append({"product": P[p], "variable": v, "N": len(ok),
                         "Spearman r (bias vs variable)": ok.corr(method="spearman").iloc[0, 1]})
C2 = pd.DataFrame(corr)
md += ["## 2. Bias diagnostics (AOD550, satellite − AERONET)", ""]
for t, g in tabs:
    md += [f"### {t}", "", fmt(g), ""]
md += ["### Rank correlation of the bias with candidate drivers", "", fmt(C2), ""]

fig, axs = plt.subplots(2, 2, figsize=(10, 7.5))
ax = axs[0, 0]
ax.axhline(0, color="#999", lw=1)
ax.scatter(c.HARP2_MAPOL_ndvi, c.d_HARP2_MAPOL, s=26, marker=MK["HARP2_MAPOL"], color=COL["HARP2_MAPOL"], edgecolor="white", lw=0.8)
ax.set_xlabel("HARP2 land NDVI"); ax.set_ylabel("HARP2 − AERONET AOD 550 nm"); ax.set_title("HARP2 bias vs NDVI")
ax = axs[0, 1]
ax.axhline(0, color="#999", lw=1)
ax.scatter(c.OCI_UAA_sza, c.d_HARP2_MAPOL, s=26, marker=MK["HARP2_MAPOL"], color=COL["HARP2_MAPOL"], edgecolor="white", lw=0.8)
ax.set_xlabel("solar zenith angle at overpass (°)"); ax.set_ylabel("HARP2 − AERONET AOD 550 nm")
ax.set_title("HARP2 bias vs solar zenith angle")
ax = axs[1, 0]
ax.axhline(0, color="#999", lw=1)
ax.scatter(c.OCI_UAA_cld_frac, c.d_OCI_UAA, s=26, marker=MK["OCI_UAA"], color=COL["OCI_UAA"], edgecolor="white", lw=0.8)
ax.set_xlabel("OCI aerosol cloud fraction in box"); ax.set_ylabel("OCI − AERONET AOD 550 nm")
ax.set_title("OCI bias vs cloud fraction")
ax = axs[1, 1]
ax.axhline(0, color="#999", lw=1)
seasons = ["DJF", "MAM", "JJA", "SON"]
for i, (p, lab) in enumerate(P.items()):
    med = [c.loc[c.season == s_, f"d_{p}"].median() for s_ in seasons]
    ax.plot(np.arange(4) + (i - 1) * 0.08, med, "-", marker=MK[p], color=COL[p], lw=2, ms=7, mec="white", mew=1.2, label=lab)
ax.set_xticks(range(4)); ax.set_xticklabels(seasons)
ax.set_ylabel("median difference vs AERONET, AOD 550 nm"); ax.set_title("Seasonal bias")
ax.legend(frameon=False, fontsize=8)
for a in axs.flat:
    a.grid(color="#eee", lw=0.6)
fig.tight_layout(); fig.savefig(out / "fig_bias_diagnostics.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 3. spectral AOD
spec_wl = {"SPEX_RTAP": [440, 490, 550, 670, 865], "HARP2_MAPOL": [440, 550, 670, 870],
           "OCI_UAA": [354, 388, 480, 550, 670]}
rows = []
for p, wls in spec_wl.items():
    for w in wls:
        col = f"{p}_aod_{w}"
        if col in c:
            ref = aer_at(c, w)
            s = st(c[col], ref)
            rows.append({"product": P[p], "wavelength_nm": w, **{k: s.get(k) for k in ["N", "bias", "bias_med", "RMSE", "R"]}})
S3 = pd.DataFrame(rows)
md += ["## 3. Spectral AOD vs AERONET (AERONET interpolated log-log to satellite wavelengths)", "", fmt(S3), ""]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for p, lab in P.items():
    d = S3[S3["product"] == lab]
    axs[0].plot(d.wavelength_nm, d.bias_med, "-", marker=MK[p], color=COL[p], lw=2, ms=7, mec="white", mew=1.2, label=lab)
    axs[1].plot(d.wavelength_nm, d.R, "-", marker=MK[p], color=COL[p], lw=2, ms=7, mec="white", mew=1.2, label=lab)
axs[0].axhline(0, color="#999", lw=1)
axs[0].set_ylabel("median difference vs AERONET (AOD)"); axs[1].set_ylabel("correlation coefficient R")
for a in axs:
    a.set_xlabel("wavelength (nm)"); a.grid(color="#eee", lw=0.6)
axs[0].legend(frameon=False, fontsize=8)
axs[0].set_title("Spectral AOD bias"); axs[1].set_title("Spectral AOD correlation")
fig.tight_layout(); fig.savefig(out / "fig_spectral_aod.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 4. size: AE, fine-mode AOD, FMF
c["OCI_UAA_ae480_670"] = -np.log(c.OCI_UAA_aod_480 / c.OCI_UAA_aod_670) / np.log(480 / 670)
c.loc[(c.OCI_UAA_aod_480 <= 0.02) | (c.OCI_UAA_aod_670 <= 0.02), "OCI_UAA_ae480_670"] = np.nan
for p in ["SPEX_RTAP", "HARP2_MAPOL"]:
    f440, f550 = c[f"{p}_aod_fine_440"], c[f"{p}_aod_fine_550"]
    c[f"{p}_fine500"] = np.exp(np.interp(0, [0, 1], [0, 0]) + np.log(f440) +
                               (np.log(f550) - np.log(f440)) * np.log(500 / 440) / np.log(550 / 440))
rows = []
for lab, sat, ref, cond in [
    ("SPEXone AE 440–870", c.SPEX_RTAP_ae440_870, c.aeronet_ae440_870, c.aeronet_aod440 > 0.1),
    ("HARP2 AE 440–870", c.HARP2_MAPOL_ae440_870, c.aeronet_ae440_870, c.aeronet_aod440 > 0.1),
    ("OCI AE 480–670 vs AERONET AE 440–675", c.OCI_UAA_ae480_670, c.aeronet_ae440_675, c.aeronet_aod440 > 0.1),
    ("SPEXone fine AOD 500 vs SDA", c.SPEX_RTAP_fine500, c.aeronet_sda_fine500, None),
    ("HARP2 fine AOD 500 vs SDA", c.HARP2_MAPOL_fine500, c.aeronet_sda_fine500, None),
    ("SPEXone FMF 550 vs SDA FMF 500", c.SPEX_RTAP_fmf_550, c.aeronet_sda_fmf500, c.aeronet_aod500 > 0.1),
    ("HARP2 FMF 550 vs SDA FMF 500", c.HARP2_MAPOL_fmf_550, c.aeronet_sda_fmf500, c.aeronet_aod500 > 0.1)]:
    msk = np.ones(len(c), bool) if cond is None else cond.values
    s = st(sat[msk], ref[msk])
    rows.append({"quantity": lab, "condition": "all" if cond is None else "AERONET AOD > 0.1",
                 **{k: s.get(k) for k in ["N", "bias", "RMSE", "R", "ref_med", "sat_med"]}})
S4 = pd.DataFrame(rows)
md += ["## 4. Particle size: Ångström exponent, fine-mode AOD, fine-mode fraction", "",
       "AE comparisons restricted to AERONET AOD440 > 0.1 (AE is ill-defined at very low AOD). "
       "Polarimeter fine AOD at 500 nm interpolated log-log from 440 and 550 nm.", "", fmt(S4), ""]
fig, axs = plt.subplots(2, 3, figsize=(12, 7.6))
hi = (c.aeronet_aod440 > 0.1).values
scatter(axs[0, 0], c.aeronet_ae440_870[hi], c.SPEX_RTAP_ae440_870[hi], COL["SPEX_RTAP"], (0, 2.5),
        "SPEXone RemoTAP", "AERONET AE 440–870", "satellite AE 440–870")
scatter(axs[0, 1], c.aeronet_ae440_870[hi], c.HARP2_MAPOL_ae440_870[hi], COL["HARP2_MAPOL"], (0, 2.5),
        "HARP2 FastMAPOL", "AERONET AE 440–870", "satellite AE 440–870")
scatter(axs[0, 2], c.aeronet_ae440_675[hi], c.OCI_UAA_ae480_670[hi], COL["OCI_UAA"], (-0.5, 3),
        "OCI UAA (AE 480–670)", "AERONET AE 440–675", "satellite AE 480–670")
scatter(axs[1, 0], c.aeronet_sda_fine500, c.SPEX_RTAP_fine500, COL["SPEX_RTAP"], (0, 0.4),
        "SPEXone fine-mode AOD 500 nm", "AERONET SDA fine-mode AOD 500 nm", "satellite fine-mode AOD 500 nm",
        ee=lambda x: 0.05 + 0.15 * x)
scatter(axs[1, 1], c.aeronet_sda_fine500, c.HARP2_MAPOL_fine500, COL["HARP2_MAPOL"], (0, 0.4),
        "HARP2 fine-mode AOD 500 nm", "AERONET SDA fine-mode AOD 500 nm", "satellite fine-mode AOD 500 nm",
        ee=lambda x: 0.05 + 0.15 * x)
hi5 = (c.aeronet_aod500 > 0.1).values
ax = axs[1, 2]
ax.plot([0, 1], [0, 1], color="#999", lw=1)
ax.scatter(c.aeronet_sda_fmf500[hi5], c.SPEX_RTAP_fmf_550[hi5], s=28, marker=MK["SPEX_RTAP"], color=COL["SPEX_RTAP"], edgecolor="white", lw=0.8, label="SPEXone")
ax.scatter(c.aeronet_sda_fmf500[hi5], c.HARP2_MAPOL_fmf_550[hi5], s=28, marker=MK["HARP2_MAPOL"], color=COL["HARP2_MAPOL"], edgecolor="white", lw=0.8, label="HARP2")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(color="#eee", lw=0.6)
ax.set_xlabel("AERONET SDA FMF 500 nm"); ax.set_ylabel("satellite FMF 550 nm"); ax.set_title("Fine-mode fraction (AOD500 > 0.1)")
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(out / "fig_size_ae_fine.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 5. SSA and microphysics vs inversions
inv = c[c.aeronet_inv_ssa440.notna()].copy()
md += ["## 5. Absorption and microphysics vs AERONET inversions (nearest inversion within ±3 h)", "",
       f"Collocations with an inversion: {len(inv)} of {len(c)}; median |Δt| = {inv.aeronet_inv_dt_min.abs().median():.0f} min; "
       f"inversion types: {inv.aeronet_inv_level.value_counts().to_dict()}.",
       "Caveat: AERONET SSA and refractive index are reliable only for AOD440 ≳ 0.4 (Level 2.0 criterion). "
       f"Median AERONET AOD440 in this sample: {inv.aeronet_aod440.median():.3f}; cases with AOD440 > 0.4: "
       f"{int((inv.aeronet_aod440 > 0.4).sum())}, > 0.2: {int((inv.aeronet_aod440 > 0.2).sum())}.", ""]
rows = []
for thr in [0.0, 0.2, 0.4]:
    d = inv[inv.aeronet_aod440 > thr]
    for lab, sat, ref in [("SPEXone SSA 440", "SPEX_RTAP_ssa_440", "aeronet_inv_ssa440"),
                          ("HARP2 SSA 440", "HARP2_MAPOL_ssa_440", "aeronet_inv_ssa440"),
                          ("SPEXone SSA 670 vs 675", "SPEX_RTAP_ssa_670", "aeronet_inv_ssa675"),
                          ("HARP2 SSA 670 vs 675", "HARP2_MAPOL_ssa_670", "aeronet_inv_ssa675"),
                          ("SPEXone Reff fine", "SPEX_RTAP_reff_fine", "aeronet_inv_reff_f"),
                          ("HARP2 Reff fine", "HARP2_MAPOL_reff_fine", "aeronet_inv_reff_f"),
                          ("SPEXone Reff coarse", "SPEX_RTAP_reff_coarse", "aeronet_inv_reff_c"),
                          ("HARP2 Reff coarse", "HARP2_MAPOL_reff_coarse", "aeronet_inv_reff_c"),
                          ("SPEXone fine volume", "SPEX_RTAP_vd_fine", "aeronet_inv_volc_f"),
                          ("HARP2 fine volume", "HARP2_MAPOL_vd_fine", "aeronet_inv_volc_f"),
                          ("SPEXone mr 550 vs 440", "SPEX_RTAP_mr_550", "aeronet_inv_mr440"),
                          ("HARP2 mr 550 vs 440", "HARP2_MAPOL_mr_550", "aeronet_inv_mr440")]:
        s = st(d[sat], d[ref])
        rows.append({"quantity": lab, "AERONET AOD440 >": thr, **{k: s.get(k) for k in ["N", "bias", "RMSE", "R", "ref_med", "sat_med"]}})
S5 = pd.DataFrame(rows)
md += [fmt(S5), ""]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.9))
for p in ["SPEX_RTAP", "HARP2_MAPOL"]:
    hi2 = inv.aeronet_aod440 > 0.2
    axs[0].scatter(inv.aeronet_inv_ssa440[~hi2], inv[f"{p}_ssa_440"][~hi2], s=22, marker=MK[p], facecolor="none",
                   edgecolor=COL[p], lw=0.9, alpha=0.7)
    axs[0].scatter(inv.aeronet_inv_ssa440[hi2], inv[f"{p}_ssa_440"][hi2], s=30, marker=MK[p], color=COL[p], edgecolor="white",
                   lw=0.8, label=P[p])
    axs[1].scatter(inv.aeronet_inv_reff_f, inv[f"{p}_reff_fine"], s=28, marker=MK[p], color=COL[p], edgecolor="white", lw=0.8, label=P[p])
    axs[2].scatter(inv.aeronet_inv_volc_f, inv[f"{p}_vd_fine"], s=28, marker=MK[p], color=COL[p], edgecolor="white", lw=0.8, label=P[p])
axs[0].plot([0.7, 1], [0.7, 1], color="#999", lw=1); axs[0].set_xlim(0.7, 1); axs[0].set_ylim(0.7, 1)
axs[0].set_xlabel("AERONET inversion SSA 440 nm"); axs[0].set_ylabel("satellite SSA 440 nm")
axs[0].set_title("SSA 440 nm (filled: AOD440 > 0.2)")
lim = (0.05, 0.35)
axs[1].plot(lim, lim, color="#999", lw=1); axs[1].set_xlim(lim); axs[1].set_ylim(lim)
axs[1].set_xlabel("AERONET fine-mode Reff (µm)"); axs[1].set_ylabel("satellite fine-mode Reff (µm)"); axs[1].set_title("Fine-mode effective radius")
vmax = np.nanpercentile(np.r_[inv.aeronet_inv_volc_f, inv.SPEX_RTAP_vd_fine, inv.HARP2_MAPOL_vd_fine], 98) * 1.1
axs[2].plot([0, vmax], [0, vmax], color="#999", lw=1); axs[2].set_xlim(0, vmax); axs[2].set_ylim(0, vmax)
axs[2].set_xlabel("AERONET fine-mode volume (µm³ µm⁻²)"); axs[2].set_ylabel("satellite fine-mode volume (µm³ µm⁻²)")
axs[2].set_title("Fine-mode volume concentration")
for a in axs:
    a.grid(color="#eee", lw=0.6)
axs[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(out / "fig_microphysics.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 6. OCI NUV products
nuv = c[c.OCI_UAA_ssa_nuv_388.notna()]
md += ["## 6. OCI near-UV products", "",
       f"NUV SSA available in {len(nuv)} of {len(c)} collocations (ATBD: SSA/ALH produced only for visible AOD ≥ 0.2); "
       f"median AERONET AOD550 where available: {nuv.aeronet_aod550.median():.3f} vs {c.aeronet_aod550.median():.3f} overall.", ""]
d = nuv[nuv.aeronet_inv_ssa440.notna()]
s = st(d.OCI_UAA_ssa_nuv_388, d.aeronet_inv_ssa440)
md += [f"OCI NUV SSA 388 vs AERONET inversion SSA 440 (different wavelengths, indicative only): N = {s.get('N')}, "
       f"bias = {s.get('bias', np.nan):+.3f}, R = {s.get('R', np.nan):.2f}.", ""]

(out / "statistics_v2.md").write_text("\n".join(md))
print("\n".join(md))
