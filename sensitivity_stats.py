#!/usr/bin/env python3
"""
Sensitivity of the AOD550 statistics to the collocation settings (common sample, mountain sites excluded).

Input: the matchup files written by run_sensitivity.sh (one per variant).
Output: sensitivity.csv, sensitivity.md and fig_sensitivity.png in the output directory.

Usage:
  python sensitivity_stats.py [--dir output] [--out results_sensitivity]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PRODS = {"SPEX_RTAP": "SPEXone RemoTAP", "HARP2_MAPOL": "HARP2 FastMAPOL", "OCI_UAA": "OCI UAA"}
from pace_style import COLORS as COL, MARKERS as MK
MOUNTAIN = {"Garmisch_KIT", "Zugspitze_KIT", "Innsbruck_MUI", "KITcube_Bolzano", "KLOCX_Kolsass",
            "Sterzing_Airfield", "Kanzelhohe_Obs", "HohenpeissenbergDWD"}
VARIANTS = [("matchups_full.csv", "reference (25 km, ±30 min, QA 0)"),
            ("matchups_full_r15.csv", "radius 15 km"),
            ("matchups_full_r35.csv", "radius 35 km"),
            ("matchups_full_dt15.csv", "AERONET window ±15 min"),
            ("matchups_full_dt60.csv", "AERONET window ±60 min"),
            ("matchups_full_harp_q01.csv", "HARP2 QA 0–1")]


def common(m):
    m = m[~m.site.isin(MOUNTAIN)]
    m = m.dropna(subset=["aeronet_aod550"] + [f"aod_{p}" for p in PRODS])
    return m


def stats(sat, ref):
    d = sat - ref
    return {"N": len(d), "bias": d.mean(), "median bias": d.median(), "RMSE": np.sqrt((d ** 2).mean()),
            "R": np.corrcoef(sat, ref)[0, 1], "within EE (%)": 100 * (d.abs() <= 0.05 + 0.15 * ref).mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="output")
    ap.add_argument("--out", default="results_sensitivity")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    rows = []
    for fn, lab in VARIANTS:
        f = Path(a.dir) / fn
        if not f.exists():
            print(f"missing: {f}")
            continue
        m = common(pd.read_csv(f, low_memory=False))
        for p, pl in PRODS.items():
            rows.append({"variant": lab, "product": pl, **stats(m[f"aod_{p}"], m.aeronet_aod550)})
    t = pd.DataFrame(rows)
    t.to_csv(out / "sensitivity.csv", index=False)
    (out / "sensitivity.md").write_text("# Sensitivity of the AOD550 statistics\n\n" + t.round(3).to_markdown(index=False) + "\n")

    labs = list(dict.fromkeys(t.variant))
    ylabels = [f"{v}  (N={int(t[t.variant == v].N.iloc[0])})" for v in labs]
    metrics = [("bias", "mean bias (AOD 550)"), ("RMSE", "RMSE (AOD 550)"), ("R", "correlation R"),
               ("within EE (%)", "within EE, %")]
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.4), sharey=True)
    fig.subplots_adjust(left=0.235, right=0.99, wspace=0.15, top=0.84, bottom=0.17)
    y = np.arange(len(labs))[::-1]
    for ax, (mcol, mlab) in zip(axs, metrics):
        vals = []
        for k, (p, pl) in enumerate(PRODS.items()):
            v = [t[(t.variant == lb) & (t["product"] == pl)][mcol].iloc[0] for lb in labs]
            vals += v
            ax.plot(v, y + (1 - k) * 0.2, MK[p], color=COL[p], label=pl, ms=6.5, ls="none", mec="white", mew=0.6)
        lo, hi = min(vals), max(vals); pad = 0.12 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        if mcol == "bias":
            ax.axvline(0, color="#888", lw=1)
        ax.set_xlabel(mlab); ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_yticks(y); axs[0].set_yticklabels(ylabels)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.6, 1.0))
    fig.savefig(out / "fig_sensitivity.png", dpi=200)
    print(f"Results -> {out}/sensitivity.csv, sensitivity.md, fig_sensitivity.png")


if __name__ == "__main__":
    main()
