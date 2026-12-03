"""Summarize measured run records without imputing missing observations."""
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from .search import hv

def read(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def paired(a,b):
    pairs=sorted(set(a)&set(b)); x=np.array([a[s] for s in pairs]); y=np.array([b[s] for s in pairs]); d=x-y; n=len(d)
    if n==0:return {'n':0}
    result={'n':n,'mean_a':float(x.mean()),'mean_b':float(y.mean()),'difference':float(d.mean()),'relative_pct':float(100*d.mean()/y.mean()) if y.mean()!=0 else None}
    if n>=2:
        sd=float(d.std(ddof=1)); half=float(stats.t.ppf(.975,n-1)*sd/math.sqrt(n)); result.update(sd=sd,ci_low=float(d.mean()-half),ci_high=float(d.mean()+half),p=float(stats.ttest_rel(x,y).pvalue) if sd>0 else None)
    return result

def holm(ps):
    order=sorted(ps,key=ps.get); running=0.; out={}
    for i,k in enumerate(order):running=max(running,min(1,(len(order)-i)*ps[k]));out[k]=running
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True); allrows=[]; checkpoints=[]; status=[]
    for path in sorted(Path(a.root).rglob('summary.jsonl')):
        s=read(path)[-1]; m=read(path.parent/'manifest.jsonl')[0]; dataset=Path(m['data']).name; seed=int(m['config']['seed']); variant=m['config']['variant']; status.append(dict(dataset=dataset,seed=seed,variant=variant,status=s['status'],run=str(path.parent))); ev=read(path.parent/'evaluations.jsonl');
        for t in (21600,43200,float(m['config']['budget'])):
            vals=[r['f'] for r in ev if r['status']=='ok' and r['fidelity']=='full' and r['completed']<=t]; checkpoints.append(dict(dataset=dataset,seed=seed,variant=variant,seconds=t,hv=hv(vals),completed_full=len(vals)))
        if s['status']!='ok':continue
        for c,metrics in s['test'].items():
            for k,v in metrics.items():
                if v is not None:allrows.append(dict(dataset=dataset,seed=seed,variant=variant,condition=c,metric=k,value=v))
    df=pd.DataFrame(allrows);pd.DataFrame(status).to_csv(out/'status.csv',index=False);pd.DataFrame(checkpoints).to_csv(out/'checkpoints.csv',index=False)
    if df.empty:raise SystemExit('No completed measured runs; no result tables generated.')
    key=['dataset','seed','variant','condition','metric']; assert not df.duplicated(key).any(),'Duplicate run IDs; separate runs or resolve duplicates.'
    df.to_csv(out/'run_metrics.csv',index=False); df.groupby(['dataset','variant','condition','metric']).value.agg(['count','mean','std']).to_csv(out/'aggregates.csv'); effects=[]
    for (dataset,condition,metric),g in df.groupby(['dataset','condition','metric']):
        base=g[g.variant=='A0'].set_index('seed').value.to_dict()
        for v,h in g[g.variant!='A0'].groupby('variant'):
            effects.append(dict(dataset=dataset,condition=condition,metric=metric,variant=v,**paired(h.set_index('seed').value.to_dict(),base)))
    result=pd.DataFrame(effects)
    if not result.empty and 'p' in result:
        result['p_holm']=np.nan
        for _,g in result.groupby(['dataset','condition','metric']):
            adj=holm(g.p.dropna().to_dict());
            for j,v in adj.items():result.loc[j,'p_holm']=v
    result.to_csv(out/'paired_effects.csv',index=False)
if __name__=='__main__':main()
