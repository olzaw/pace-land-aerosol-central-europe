#!/usr/bin/env python3
"""
Comparison of the AOD550 statistics with AERONET Level 1.5 and Level 2.0 on the same cases.

Usage:
  python aeronet_l15_vs_l20.py output/matchups_full.csv output/matchups_full_l20.csv
"""
import sys
import numpy as np
import pandas as pd

PRODS = {"SPEX_RTAP": "SPEXone", "OCI_UAA": "OCI", "HARP2_MAPOL": "HARP2"}


def common(df):
    m = df["aeronet_aod550"].notna()
    for p in PRODS:
        m &= df[f"aod_{p}"].notna()
    return df[m]


def stats(sat, ref):
    d = sat - ref
    ee = np.abs(d) <= 0.05 + 0.15 * ref
    return {"N": len(d), "bias": d.mean(), "RMSE": np.sqrt((d ** 2).mean()),
            "R": np.corrcoef(sat, ref)[0, 1], "EE%": 100 * ee.mean()}


def main(f15, f20):
    a, b = common(pd.read_csv(f15)), pd.read_csv(f20)
    key = ["ref_granule", "site"]
    j = a.merge(b[key + ["aeronet_aod550"]].rename(columns={"aeronet_aod550": "aod550_l20"}), on=key, how="left")
    j = j.copy()
    has = j["aod550_l20"].notna()
    j["year"] = pd.to_datetime(j["time"], utc=True, format="mixed").dt.year
    print(f"Common sample L1.5: {len(j)}; with L2.0 available: {has.sum()} ({100 * has.mean():.0f}%)")
    print(j.groupby("year").apply(lambda g: f"{g['aod550_l20'].notna().sum()}/{len(g)}").to_string())
    s = j[has]
    print(f"\nDifference AERONET L2.0 - L1.5 (AOD550): mean {(s.aod550_l20 - s.aeronet_aod550).mean():+.4f}, "
          f"max |Δ| {(s.aod550_l20 - s.aeronet_aod550).abs().max():.4f}")
    rows = []
    for p, lab in PRODS.items():
        for lev, col in [("L1.5", "aeronet_aod550"), ("L2.0", "aod550_l20")]:
            rows.append({"product": lab, "AERONET": lev, **stats(s[f"aod_{p}"], s[col])})
    t = pd.DataFrame(rows).round(3)
    print("\nSame cases (subset with L2.0):\n" + t.to_string(index=False))
    t.to_csv("aeronet_l15_vs_l20.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
