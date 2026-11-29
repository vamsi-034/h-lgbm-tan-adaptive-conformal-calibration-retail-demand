"""Block bootstrap for Section 6.1 (TCSST-26-779, rev7, calendar-order ACI).
Resamples series, seeds and calendar blocks (14 days on UCI and M5, 2 months on Car Parts;
empty blocks dropped), 5,000 draws, seed 0. Reads results/rev7/predictions, results/rev7/run_meta
and results/rev3/predictions_tsbmix. Writes results/rev7/block_bootstrap_rev7.csv.
Run from anywhere:  python code/block_bootstrap_rev7.py
"""
import pandas as pd, numpy as np, json, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # repository root
R7 = str(ROOT / 'results' / 'rev7'); R3 = str(ROOT / 'results')
OUT = ROOT / 'results' / 'rev7' / 'block_bootstrap_rev7.csv'
def pin(y,a,b,c):
    t=0
    for q,x in ((0.1,a),(0.5,b),(0.9,c)):
        e=y-x; t=t+np.maximum(q*e,(q-1)*e)
    return t/3
def load(ds):
    runs=[]
    for f in sorted(glob.glob(f'{R7}/predictions/{ds}_o*_s*.csv.gz')):
        o,s=f.split('_o')[1].split('.')[0].split('_s'); o=int(o); s=int(s)
        m=json.load(open(f'{R7}/run_meta/{ds}_o{o}_s{s}.json'))
        p=pd.read_csv(f); p['date']=pd.to_datetime(p['date'])
        runs.append(dict(o=o,s=s,S1=m['S1'],p=p))
    return runs
rng=np.random.default_rng(0); B=5000
out=[]
for ds,bf in [('uci','14D'),('carparts','2M'),('m5','14D')]:
    runs=load(ds)
    tsb={o:pd.read_csv(f'{R3}/rev3/predictions_tsbmix/{ds}_o{o}.csv.gz',parse_dates=['date']) for o in range(3)}
    allser=sorted(set().union(*[set(r['p'].series_id) for r in runs])); sidx={s:i for i,s in enumerate(allser)}
    d0=min(r['p'].date.min() for r in runs)
    def blk(d):
        if bf=='14D': return ((d-d0).dt.days//14).values
        return (((d.dt.year-d0.year)*12+d.dt.month-d0.month)//2).values
    used=sorted(set().union(*[set(blk(r['p'].date)) for r in runs])); bmap={b:i for i,b in enumerate(used)}
    _blk=blk; blk=lambda d: np.array([bmap[b] for b in _blk(d)])
    nb=len(used); seeds=sorted({r['s'] for r in runs})
    comps={}
    for r in runs:
        p=r['p'].copy()
        t=tsb[r['o']][['series_id','date','q10','q50','q90']].rename(columns={'q10':'t10','q50':'t50','q90':'t90'})
        p=p.merge(t,on=['series_id','date'],how='left'); assert p.t50.notna().all(), ds
        S=r['S1']; y=p.y.values
        sp=lambda a: pin(y,p['q10_'+a],p['q50_'+a],p['q90_'+a]).values/S
        d={'MASE(Hurdle-only) − MASE(Hybrid)': (np.abs(y-p.point_hard)-np.abs(y-p.point_hybrid)).values/S,
           'SPL(Mixture) − SPL(Hybrid)': sp('mixture')-sp('hybrid'),
           'SPL(Mixture) − SPL(Soft + ACI)': sp('mixture')-sp('soft_aci'),
           'SPL(Mixture) − SPL(Soft + additive ACI pos)': sp('mixture')-sp('soft_addaci_pos'),
           'SPL(Mixture) − SPL(TSB-empirical mixture)': sp('mixture')-pin(y,p.t10,p.t50,p.t90).values/S}
        si=p.series_id.map(sidx).values; bi=blk(p.date)
        N=np.zeros((len(allser),nb)); np.add.at(N,(si,bi),1)
        for k,v in d.items():
            D=np.zeros((len(allser),nb)); np.add.at(D,(si,bi),v)
            comps.setdefault(k,[]).append((seeds.index(r['s']),D,N))
    ns,nk=len(allser),len(seeds)
    WS=rng.multinomial(ns,[1/ns]*ns,size=B); WB=rng.multinomial(nb,[1/nb]*nb,size=B); WK=rng.multinomial(nk,[1/nk]*nk,size=B)
    for k,lst in comps.items():
        point=np.mean([D.sum()/N.sum() for _,D,N in lst])
        num=np.zeros((B,len(lst))); den=np.zeros((B,len(lst))); wk=np.zeros((B,len(lst)))
        for j,(si,D,N) in enumerate(lst):
            num[:,j]=np.einsum('bs,sc,bc->b',WS,D,WB); den[:,j]=np.einsum('bs,sc,bc->b',WS,N,WB); wk[:,j]=WK[:,si]
        stats=(wk*num/np.where(den>0,den,np.nan)).sum(1)/wk.sum(1)
        lo,hi=np.nanpercentile(stats,[2.5,97.5]); out.append((ds,k,point,lo,hi,nb))
        print(f'{ds:9s} {k:45s} {point:+.4f}  [{lo:+.4f}, {hi:+.4f}]  blocks={nb}',flush=True)
pd.DataFrame(out,columns=['dataset','comparison','mean','lo','hi','n_blocks']).to_csv(OUT,index=False)
print('written', OUT)
