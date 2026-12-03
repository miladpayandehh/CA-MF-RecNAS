"""Plot measured records only. No fallback values, extrapolated curves or invented intervals."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .report import read
from .search import hv,nondominated
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'savefig.dpi':600})
def save(fig,path):fig.tight_layout();fig.savefig(path,bbox_inches='tight');plt.close(fig)
def main():
    p=argparse.ArgumentParser();p.add_argument('reports');p.add_argument('--runs',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=Path(a.reports);out=Path(a.out);out.mkdir(exist_ok=True,parents=True);m=pd.read_csv(d/'run_metrics.csv');ef=pd.read_csv(d/'paired_effects.csv') if (d/'paired_effects.csv').stat().st_size>1 else pd.DataFrame();runs=Path(a.runs)
    for ds,g in m.groupby('dataset'):
        name=Path(ds).stem; dest=out/name;dest.mkdir(exist_ok=True)
        f,ax=plt.subplots(1,2,figsize=(8,3))
        for c,x in zip(['warm','cold3'],ax):
            q=g[(g.condition==c)&(g.metric=='ndcg10')].groupby('variant').value.agg(['mean','std']);x.bar(q.index,q['mean'],yerr=q['std'].fillna(0) if q['std'].notna().all() else None);x.tick_params(axis='x',rotation=90);x.set(title=c,ylabel='NDCG@10')
        save(f,dest/'ranking.png')
        f,ax=plt.subplots(figsize=(6,3));
        for s,b in g[(g.metric=='ndcg10')&g.condition.str.startswith('oracle_cold')].groupby('variant'):
            h=b.groupby('condition').value.mean();x=[int(k.replace('oracle_cold','')) for k in h.index];ax.plot(x,h.values,'o-',label=s)
        if ax.lines:ax.set(xlabel='Support cap',ylabel='NDCG@10');ax.legend();save(f,dest/'controlled_support.png')
        else:plt.close(f)
        if not ef.empty and {'ci_low','ci_high'}<=set(ef.columns):
            q=ef[(ef.dataset==ds)&(ef.condition=='warm')&(ef.metric=='ndcg10')].dropna(subset=['ci_low','ci_high']);
            if len(q):
                f,ax=plt.subplots(figsize=(6,max(2,len(q)*.35)));y=np.arange(len(q));ax.errorbar(q.difference,y,xerr=[q.difference-q.ci_low,q.ci_high-q.difference],fmt='o');ax.axvline(0,ls='--',color='gray');ax.set(yticks=y,yticklabels=[f'{v} (n={n})' for v,n in zip(q.variant,q.n)],xlabel='Paired NDCG@10 difference (variant - A0)');save(f,dest/'paired_ranking.png')
    for path in runs.rglob('evaluations.jsonl'):
        rows=[r for r in read(path) if r['status']=='ok' and r['fidelity']=='full'];
        if not rows:continue
        dest=out/'archives'/str(path.parent.relative_to(runs));dest.mkdir(parents=True,exist_ok=True);rows=sorted(rows,key=lambda x:x['completed']);f,ax=plt.subplots(figsize=(6,3));ax.step([0]+[r['completed']/3600 for r in rows],[0]+[hv([r['f'] for r in rows[:i+1]]) for i in range(len(rows))],where='post');ax.set(xlabel='Completed wall time (h)',ylabel='Validation HV');save(f,dest/'hypervolume.png');a=np.array([[1-r['f'][0],r['params'],r['latency']] for r in rows]);idx=nondominated([r['f'] for r in rows]);f,axes=plt.subplots(1,3,figsize=(10,3));labels=['Utility','Parameters','p95 latency (ms)'];
        for ax,(i,j) in zip(axes,[(1,0),(2,0),(1,2)]):ax.scatter(a[:,i],a[:,j],s=12,alpha=.4);ax.scatter(a[idx,i],a[idx,j],s=25,facecolors='none',edgecolors='black');ax.set(xlabel=labels[i],ylabel=labels[j]);
        save(f,dest/'pareto.png')
if __name__=='__main__':main()
