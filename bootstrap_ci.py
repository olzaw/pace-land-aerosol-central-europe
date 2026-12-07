#!/usr/bin/env python3
"""
95 % confidence intervals of the AOD550 statistics for the common sample (3 products + AERONET, mountain sites excluded).
Day-block bootstrap (collocations at different sites on the same day are not independent), 4000 replicates by default.

Usage:
  python bootstrap_ci.py [output/matchups_full.csv] [--n 4000]
"""
import argparse
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("matchups", nargs="?", default="output/matchups_full.csv"); ap.add_argument("--n", type=int, default=4000); A = ap.parse_args()
m=pd.read_csv(A.matchups,low_memory=False)
EX=['Garmisch_KIT','Zugspitze_KIT','Innsbruck_MUI','KITcube_Bolzano','KLOCX_Kolsass','Sterzing_Airfield','Kanzelhohe_Obs','HohenpeissenbergDWD']
m=m[~m.site.isin(EX)].dropna(subset=['aod_SPEX_RTAP','aod_HARP2_MAPOL','aod_OCI_UAA','aeronet_aod550']).copy()
t=pd.to_datetime(m.time,utc=True,format='mixed'); m['day']=t.dt.date; m['mon']=t.dt.month
S={12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'}; m['seas']=m.mon.map(S)
P={'SPEX_RTAP':'SPEXone','HARP2_MAPOL':'HARP2','OCI_UAA':'OCI'}
print('N',len(m),'days',m.day.nunique(),'sites',m.site.nunique(), 'max per day',m.groupby('day').size().max())
def stats(d):
    o={}
    for k,l in P.items():
        e=d['aod_'+k]-d.aeronet_aod550
        o[l+'_bias']=e.mean(); o[l+'_rmse']=np.sqrt((e**2).mean()); o[l+'_R']=np.corrcoef(d['aod_'+k],d.aeronet_aod550)[0,1]
    o['RMSE H-S']=o['HARP2_rmse']-o['SPEXone_rmse']; o['RMSE O-S']=o['OCI_rmse']-o['SPEXone_rmse']; o['RMSE H-O']=o['HARP2_rmse']-o['OCI_rmse']
    o['R S-O']=o['SPEXone_R']-o['OCI_R']; o['R S-H']=o['SPEXone_R']-o['HARP2_R']
    h=d.aod_HARP2_MAPOL-d.aeronet_aod550
    o['HARP2 bias warm-cold']=h[d.seas.isin(['MAM','JJA'])].mean()-h[d.seas.isin(['DJF','SON'])].mean()
    return o
rng=np.random.default_rng(42); days=m.day.unique(); g={dd:x for dd,x in m.groupby('day')}
est=stats(m); B=A.n; bs=[]
for b in range(B):
    pick=rng.choice(days,len(days)); bs.append(stats(pd.concat([g[x] for x in pick])))
bs=pd.DataFrame(bs)
print('\n=== whole sample: estimate [95% CI, day-block bootstrap] ===')
for c in bs: print(f'{c:22s} {est[c]:+.3f} [{bs[c].quantile(.025):+.3f}, {bs[c].quantile(.975):+.3f}]  P(<=0)={(bs[c]<=0).mean():.3f}')
print('\n=== by season: bias / RMSE with 95% CI ===')
for se in ['DJF','MAM','JJA','SON']:
    d=m[m.seas==se]; gd={dd:x for dd,x in d.groupby('day')}; dd_=d.day.unique(); e0=stats(d); r=[]
    for b in range(2000):
        r.append(stats(pd.concat([gd[x] for x in rng.choice(dd_,len(dd_))])))
    r=pd.DataFrame(r)
    line=[f'{se} N={len(d)} days={len(dd_)}']
    for l in P.values():
        line.append(f"{l}: bias {e0[l+'_bias']:+.3f} [{r[l+'_bias'].quantile(.025):+.3f},{r[l+'_bias'].quantile(.975):+.3f}] RMSE {e0[l+'_rmse']:.3f} [{r[l+'_rmse'].quantile(.025):.3f},{r[l+'_rmse'].quantile(.975):.3f}]")
    print(' | '.join(line))
