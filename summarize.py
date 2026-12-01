"""Summarize actual JSON runs. Does not invent or impute missing measurements."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.stats import t,wilcoxon,rankdata

def variant(c):
    flags=['no_robust','no_diversity','fixed_rates','uniform_credit','cost_blind_credit','utility_promotion']
    return c['policy']+''.join('+'+f for f in flags if c.get(f))
def mean_ci(x):
    x=np.asarray(x,float);n=len(x);m=x.mean();w=t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
    return m,m-w,m+w

def main():
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--out',default='summary');args=p.parse_args();rows=[]
    for path in pathlib.Path(args.root).rglob('*.json'):
        z=json.loads(path.read_text());c=z['config'];d=c['kind'];v=variant(c)
        for cohort,metrics in z['test'].items():
            rows.append(dict(dataset=d,variant=v,seed=c['seed'],cohort=cohort,**metrics,params=z['best']['params'],validation_hv=z['history'][-1]['hv'] if z['history'] else np.nan,evaluation_seconds=z['evaluation_seconds'],calibration_seconds=z['calibration_seconds'],postcal_seconds=z['evaluation_seconds']-z['calibration_seconds'],retrain_seconds=z['final_train_seconds'],test_seconds=z['test_seconds'],wall_seconds=z.get('wall_seconds',np.nan),device=z['device']))
    if not rows:raise SystemExit('No measured JSON outputs found')
    df=pd.DataFrame(rows);keys=['dataset','variant','seed','cohort'];assert not df.duplicated(keys).any(),'Duplicate run identity';out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True);df.to_csv(out/'run_metrics.csv',index=False);summary=[]
    for (d,v,c),g in df.groupby(['dataset','variant','cohort']):
        for m in ['ndcg','hr','mrr','precision','ild','coverage','novelty','p95_ms','params','validation_hv','evaluation_seconds','calibration_seconds','postcal_seconds','retrain_seconds','test_seconds','wall_seconds']:
            x=g[m].dropna().to_numpy();
            if not len(x):continue
            a,b,e=mean_ci(x);summary.append(dict(dataset=d,variant=v,cohort=c,metric=m,n=len(x),mean=a,ci_low=b,ci_high=e))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False);tests=[];rng=np.random.default_rng(2026)
    for dataset,g in df[df.cohort=='warm'].groupby('dataset'):
        for v in ['fixed','random']:
            a=g[g.variant=='adaptive'].set_index('seed').ndcg;b=g[g.variant==v].set_index('seed').ndcg;pair=pd.concat([a,b],axis=1).dropna();x=pair.iloc[:,0].to_numpy()-pair.iloc[:,1].to_numpy();
            if len(x)<2:continue
            nz=x[x!=0];pv=wilcoxon(x).pvalue if len(nz) else 1.;rank=rankdata(abs(nz));effect=float(np.sum(np.sign(nz)*rank)/rank.sum()) if len(nz) else 0.;bs=rng.choice(x,(10000,len(x)),replace=True).mean(1);lo,hi=np.quantile(bs,[.025,.975]);tests.append(dict(dataset=dataset,comparison='adaptive vs '+v,n=len(x),mean_delta=x.mean(),bootstrap_low=lo,bootstrap_high=hi,rank_biserial=effect,p=pv))
    if tests:
        a=pd.DataFrame(tests);ix=np.argsort(a.p.to_numpy());adj=np.minimum.accumulate((a.p.to_numpy()[ix]*len(a)/np.arange(1,len(a)+1))[::-1])[::-1];v=np.empty(len(a));v[ix]=np.minimum(adj,1);a['p_bh']=v;a.to_csv(out/'paired_tests.csv',index=False)
if __name__=='__main__':main()
