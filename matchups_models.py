#!/usr/bin/env python3
"""
Additional analyses at the AERONET collocations (accuracy criteria, coarse mode, surface dependence, multivariate model).

Common sample: 3 products + AERONET, mountain sites excluded (N=168).
1. GCOS-245 accuracy fractions (breakthrough max(0.03,10%), threshold max(0.06,20%)) next to the MODIS EE.
2. Coarse-mode AOD of SPEXone and HARP2 at 500 nm versus SDA (same wavelength).
3. Bias of each product versus AERONET as a function of surface parameters (HARP2 isotropic
   reflectance at 550 nm, HARP2 NDVI): Spearman (raw and seasonal anomalies) and OLS slope,
   95% CI from a day-block bootstrap.
4. Multivariate model  dAOD = b0 + b1*rho_iso550 + b2*NDVI + b3*AOD_AERONET + season (+ rho x warm),
   coefficients with day-block bootstrap CI, R2, VIF  (HARP2, OCI, SPEXone).
5. HARP2 bias versus retrieval diagnostics (nv_ref, nv_dolp, chi2); OCI bias versus view zenith angle.
6. N of each inversion-based comparison (SSA, reff, volume, mr), by AERONET inversion level.
7. Supplementary table of the 168 collocations (CSV).

Usage:  python matchups_models.py output/matchups_full.csv [out_dir]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

EX = ['Garmisch_KIT', 'Zugspitze_KIT', 'Innsbruck_MUI', 'KITcube_Bolzano', 'KLOCX_Kolsass',
      'Sterzing_Airfield', 'Kanzelhohe_Obs', 'HohenpeissenbergDWD']
P = {'SPEX_RTAP': 'SPEXone', 'HARP2_MAPOL': 'HARP2', 'OCI_UAA': 'OCI'}
SEAS = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM', 6: 'JJA', 7: 'JJA', 8: 'JJA',
        9: 'SON', 10: 'SON', 11: 'SON'}
NB = 2000
rng = np.random.default_rng(42)


def loglog(x1, y1, x2, y2, x):
    """log-log interpolation of AOD between two wavelengths (NaN for non-positive values)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        a = np.log(y2 / y1) / np.log(x2 / x1)
        return y1 * (x / x1) ** a


def load(f):
    m = pd.read_csv(f, low_memory=False)
    m = m[~m.site.isin(EX)].dropna(subset=['aod_SPEX_RTAP', 'aod_HARP2_MAPOL', 'aod_OCI_UAA', 'aeronet_aod550']).copy()
    t = pd.to_datetime(m.time, utc=True, format='mixed')
    m['day'] = t.dt.date
    m['seas'] = t.dt.month.map(SEAS)
    m['warm'] = m.seas.isin(['MAM', 'JJA']).astype(float)
    for k in P:
        m['d_' + k] = m['aod_' + k] - m.aeronet_aod550
    return m.reset_index(drop=True)


def boot_days(m, fun):
    days = m.day.unique()
    g = {d: x for d, x in m.groupby('day')}
    est = fun(m)
    out = []
    for _ in range(NB):
        out.append(fun(pd.concat([g[d] for d in rng.choice(days, len(days))], ignore_index=True)))
    out = np.array(out, dtype=float)
    return est, np.nanquantile(out, 0.025, axis=0), np.nanquantile(out, 0.975, axis=0)


def anom(m, col):
    return m[col] - m.groupby('seas')[col].transform('median')


def ols(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    r = y[ok] - X[ok] @ b
    r2 = 1 - (r ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()
    return b, r2, ok.sum()


def vif(X):
    X = np.asarray(X, float)
    X = X[np.isfinite(X).all(1)]
    v = []
    for j in range(X.shape[1]):
        _, r2, _ = ols(X[:, j], np.delete(X, j, axis=1))
        v.append(1 / (1 - r2))
    return v


def main(f, out):
    out = Path(out)
    out.mkdir(exist_ok=True)
    m = load(f)
    L = [f'# Additional analyses at the AERONET collocations\n\nN = {len(m)}, days = {m.day.nunique()}, '
         f'sites = {m.site.nunique()}; day-block bootstrap, {NB} replicates\n']

    # 1. accuracy criteria
    tau = m.aeronet_aod550
    crit = {'MODIS EE ±(0.05+0.15τ)': 0.05 + 0.15 * tau,
            'GCOS breakthrough max(0.03, 10%)': np.maximum(0.03, 0.10 * tau),
            'GCOS threshold max(0.06, 20%)': np.maximum(0.06, 0.20 * tau),
            'GCOS goal max(0.02, 4%)': np.maximum(0.02, 0.04 * tau)}
    rows = []
    for c, lim in crit.items():
        r = {'criterion': c}
        for k, l in P.items():
            r[l] = 100 * (m['d_' + k].abs() <= lim).mean()
        rows.append(r)
    L += ['\n## 1. Fraction of collocations within accuracy criteria (%)\n',
          pd.DataFrame(rows).round(1).to_markdown(index=False), '\n']

    # 2. coarse mode at 500 nm
    sp_tot = loglog(490, m.SPEX_RTAP_aod_490, 550, m.SPEX_RTAP_aod_550, 500)
    sp_fin = loglog(440, m.SPEX_RTAP_aod_fine_440, 550, m.SPEX_RTAP_aod_fine_550, 500)
    ha_tot = loglog(440, m.HARP2_MAPOL_aod_440, 550, m.HARP2_MAPOL_aod_550, 500)
    ha_fin = loglog(440, m.HARP2_MAPOL_aod_fine_440, 550, m.HARP2_MAPOL_aod_fine_550, 500)
    sda_c = m.aeronet_sda_coarse500
    rows = []
    for name, c in [('SPEXone', sp_tot - sp_fin), ('HARP2', ha_tot - ha_fin)]:
        ok = np.isfinite(c) & np.isfinite(sda_c)
        rows.append({'product': name, 'N': ok.sum(), 'median sat': np.median(c[ok]), 'median SDA': np.median(sda_c[ok]),
                     'mean bias': (c[ok] - sda_c[ok]).mean(), 'R': np.corrcoef(c[ok], sda_c[ok])[0, 1],
                     'ratio of medians': np.median(c[ok]) / np.median(sda_c[ok])})
    sp_c550 = m.SPEX_RTAP_aod_550 - m.SPEX_RTAP_aod_fine_550
    L += ['\n## 2. Coarse-mode AOD at 500 nm (total minus fine, log-log interpolated) versus SDA\n',
          pd.DataFrame(rows).round(3).to_markdown(index=False),
          f'\n(for reference: median SPEXone coarse AOD at 550 nm = {np.nanmedian(sp_c550):.3f})\n']

    # 3. bias vs surface, each product vs AERONET
    surf = {'rho_iso550 (HARP2)': 'HARP2_MAPOL_fiso_550', 'NDVI (HARP2)': 'HARP2_MAPOL_ndvi',
            'BPDF scale (HARP2)': 'HARP2_MAPOL_bpol', 'kvol (HARP2)': 'HARP2_MAPOL_kvol'}
    rows = []
    for sl, sc in surf.items():
        if sc not in m:
            continue
        for k, l in P.items():
            d = m[['d_' + k, sc, 'seas', 'day']].dropna()
            rs = stats.spearmanr(d['d_' + k], d[sc])[0]
            rsa = stats.spearmanr(anom(d, 'd_' + k), anom(d, sc))[0]

            def slope(x, k=k, sc=sc):
                return np.polyfit(anom(x, sc), anom(x, 'd_' + k), 1)[0]
            e, lo, hi = boot_days(d, slope)
            rows.append({'surface variable': sl, 'product': l, 'N': len(d), 'r_s': rs, 'r_s anomalies': rsa,
                         'slope (anom.)': e, 'CI low': lo, 'CI high': hi})
    t3 = pd.DataFrame(rows)
    L += ['\n## 3. Bias versus AERONET as a function of surface parameters\n'
          'Slope of the bias on the surface variable after removing seasonal medians; per unit of the variable.\n',
          t3.round(3).to_markdown(index=False), '\n']

    # surface reflectance terciles (seasonal anomaly of rho not used: raw terciles, as in the text)
    q = pd.qcut(m.HARP2_MAPOL_fiso_550, 3, labels=['low', 'mid', 'high'])
    t = m.groupby(q, observed=True)[[f'd_{k}' for k in P]].median().rename(columns={f'd_{k}': l for k, l in P.items()})
    t['N'] = m.groupby(q, observed=True).size()
    L += ['\nMedian bias in terciles of HARP2 isotropic reflectance at 550 nm\n', t.round(3).to_markdown(), '\n']

    # 4. multivariate model
    L += ['\n## 4. Multivariate model of the bias\n'
          'dAOD = b0 + b1 rho_iso550 + b2 NDVI + b3 AOD_AERONET + seasonal dummies (ref. DJF) [+ b4 rho x warm]\n'
          'rho in units of 0.01 reflectance; NDVI in units of 0.1; AOD in units of 0.1.\n']
    m['rho'] = m.HARP2_MAPOL_fiso_550 / 0.01
    m['ndvi'] = m.HARP2_MAPOL_ndvi / 0.1
    m['tau'] = m.aeronet_aod550 / 0.1
    for s in ['MAM', 'JJA', 'SON']:
        m[s] = (m.seas == s).astype(float)
    m['rho_warm'] = (m.rho - m.rho.mean()) * m.warm
    specs = {'season only': ['MAM', 'JJA', 'SON'],
             'season + surface + AOD': ['rho', 'ndvi', 'tau', 'MAM', 'JJA', 'SON'],
             'season + surface + AOD + rho x warm': ['rho', 'ndvi', 'tau', 'MAM', 'JJA', 'SON', 'rho_warm']}
    d0 = m.dropna(subset=['rho', 'ndvi', 'tau'])
    for k, l in P.items():
        L.append(f'\n### {l}\n')
        rows = []
        for sn, cols in specs.items():
            def fit(x, cols=cols, k=k):
                b, r2, _ = ols(x['d_' + k].values, x[cols].values)
                return np.r_[b, r2]
            e, lo, hi = boot_days(d0, fit)
            names = ['intercept'] + cols + ['R2']
            for i, nm in enumerate(names):
                rows.append({'model': sn, 'term': nm, 'estimate': e[i], 'CI low': lo[i], 'CI high': hi[i]})
        L.append(pd.DataFrame(rows).round(4).to_markdown(index=False))
        L.append('\n')
    v = vif(d0[['rho', 'ndvi', 'tau', 'MAM', 'JJA', 'SON']].values)
    L.append('\nVIF (rho, NDVI, AOD, MAM, JJA, SON): ' + ', '.join(f'{x:.2f}' for x in v) + f'; N = {len(d0)}\n')

    # 5. retrieval diagnostics
    rows = []
    for k, col in [('HARP2_MAPOL', 'HARP2_MAPOL_nv_ref'), ('HARP2_MAPOL', 'HARP2_MAPOL_nv_dolp'),
                   ('HARP2_MAPOL', 'HARP2_MAPOL_chi2'), ('OCI_UAA', 'OCI_UAA_vza'),
                   ('SPEX_RTAP', 'SPEX_RTAP_chi2'), ('SPEX_RTAP', 'SPEX_RTAP_nview')]:
        if col not in m:
            continue
        d = m[['d_' + k, col, 'seas']].dropna()
        if d[col].nunique() < 3:
            continue
        rows.append({'product': P[k], 'variable': col.split('_', 2)[-1], 'N': len(d),
                     'median var': d[col].median(), 'r_s': stats.spearmanr(d['d_' + k], d[col])[0],
                     'r_s anomalies': stats.spearmanr(anom(d, 'd_' + k), anom(d, col))[0]})
    L += ['\n## 5. Bias versus retrieval diagnostics and viewing geometry\n',
          pd.DataFrame(rows).round(3).to_markdown(index=False), '\n']
    for col in ['HARP2_MAPOL_nv_ref', 'HARP2_MAPOL_nv_dolp']:
        if col in m:
            q = pd.qcut(m[col], 3, duplicates='drop')
            t = m.groupby(q, observed=True).agg(N=('d_HARP2_MAPOL', 'size'), median_bias=('d_HARP2_MAPOL', 'median'))
            L += [f'\nHARP2 bias in terciles of {col}\n', t.round(3).to_markdown(), '\n']

    # 6. N of inversion comparisons
    inv = m[m.aeronet_inv_ssa440.notna()]
    rows = []
    for lab, sat, ref, cond in [
            ('SSA440 SPEXone, AOD440>0.2', 'SPEX_RTAP_ssa_440', 'aeronet_inv_ssa440', inv.aeronet_inv_aod440 > 0.2),
            ('SSA440 HARP2, AOD440>0.2', 'HARP2_MAPOL_ssa_440', 'aeronet_inv_ssa440', inv.aeronet_inv_aod440 > 0.2),
            ('SSA440 SPEXone, all', 'SPEX_RTAP_ssa_440', 'aeronet_inv_ssa440', inv.aeronet_inv_aod440 > -1),
            ('SSA440 HARP2, all', 'HARP2_MAPOL_ssa_440', 'aeronet_inv_ssa440', inv.aeronet_inv_aod440 > -1),
            ('reff fine SPEXone', 'SPEX_RTAP_reff_fine', 'aeronet_inv_reff_f', inv.aeronet_inv_aod440 > -1),
            ('reff fine HARP2', 'HARP2_MAPOL_reff_fine', 'aeronet_inv_reff_f', inv.aeronet_inv_aod440 > -1),
            ('reff coarse SPEXone', 'SPEX_RTAP_reff_coarse', 'aeronet_inv_reff_c', inv.aeronet_inv_aod440 > -1),
            ('reff coarse HARP2', 'HARP2_MAPOL_reff_coarse', 'aeronet_inv_reff_c', inv.aeronet_inv_aod440 > -1),
            ('vol fine SPEXone', 'SPEX_RTAP_vd_fine', 'aeronet_inv_volc_f', inv.aeronet_inv_aod440 > -1),
            ('vol fine HARP2', 'HARP2_MAPOL_vd_fine', 'aeronet_inv_volc_f', inv.aeronet_inv_aod440 > -1),
            ('mr SPEXone (550 vs 440/675)', 'SPEX_RTAP_mr_550', 'aeronet_inv_mr440', inv.aeronet_inv_aod440 > -1),
            ('mr HARP2 (550 vs 440/675)', 'HARP2_MAPOL_mr_550', 'aeronet_inv_mr440', inv.aeronet_inv_aod440 > -1)]:
        d = inv[cond & inv[sat].notna() & inv[ref].notna()]
        rows.append({'comparison': lab, 'N': len(d),
                     'N inv. level 2.0': int((d.aeronet_inv_level.astype(str).str.startswith('2')).sum())})
    L += ['\n## 6. Sample size of the inversion-based comparisons\n',
          f'Inversion within ±3 h: {len(inv)} of {len(m)}; AOD440>0.4: {(inv.aeronet_inv_aod440 > 0.4).sum()}; '
          f'AOD440>0.2: {(inv.aeronet_inv_aod440 > 0.2).sum()}\n\n',
          pd.DataFrame(rows).to_markdown(index=False), '\n']

    # 7. supplementary table
    cols = ['time', 'site', 'ref_granule', 'aeronet_aod550', 'n_aeronet', 'aod_SPEX_RTAP', 'n_SPEX_RTAP', 'sd_SPEX_RTAP',
            'aod_HARP2_MAPOL', 'n_HARP2_MAPOL', 'sd_HARP2_MAPOL', 'aod_OCI_UAA', 'n_OCI_UAA', 'sd_OCI_UAA',
            'OCI_UAA_cld_frac', 'aeronet_ae440_870', 'aeronet_sda_fine500', 'aeronet_sda_coarse500']
    s = m[[c for c in cols if c in m]].sort_values('time')
    s.to_csv(out / 'supplementary_collocations.csv', index=False, float_format='%.4f')
    L.append(f'\n## 7. Supplementary table\n\nWritten: supplementary_collocations.csv ({len(s)} rows)\n')

    (out / 'stat_matchups_models.md').write_text('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'output/matchups_full.csv', sys.argv[2] if len(sys.argv) > 2 else 'results_matchups_models')
