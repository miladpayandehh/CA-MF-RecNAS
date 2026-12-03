import time, math
import numpy as np
import torch
from .data import history_view,pad

def similarity(sig,ids):
    s=sig[ids]; a=np.clip(s@s.T,0,1); invalid=np.linalg.norm(s,axis=1)==0; a[invalid,:]=1; a[:,invalid]=1; return a

def rerank(scores,ids,sig,lam,k=20):
    if len(ids)==0:return []
    z=(scores-scores.min())/max(float(scores.max()-scores.min()),1e-12); rho=similarity(sig,ids); red=np.zeros(len(ids)); available=np.ones(len(ids),bool); out=[]
    for _ in range(min(k,len(ids))):
        x=(1-lam)*z-lam*red; x[~available]=-np.inf; j=int(np.argmax(x)); out.append(int(ids[j])); available[j]=False; red=np.maximum(red,rho[j])
    return out

def shortlist(q,emb,excluded,M=100,chunk=4096):
    ids=np.empty(0,np.int64); scores=np.empty(0,np.float32)
    for start in range(1,len(emb),chunk):
        s=(emb[start:start+chunk]@q).detach().cpu().numpy(); ii=np.arange(start,start+len(s)); keep=np.array([i not in excluded for i in ii]); ids=np.r_[ids,ii[keep]]; scores=np.r_[scores,s[keep]]; order=np.lexsort((ids,-scores))[:M]; ids,scores=ids[order],scores[order]
    return scores,ids

def evaluate(model,queries,sig,counts,device,seed,cap=None,retention=1.,oracle=False,metadata=None,lam=None):
    model.eval(); rows=[]; covered=set(); total=counts.sum(); ni=len(counts)-1
    with torch.inference_mode():
        for query in queries:
            h,excluded=history_view(query,cap,retention,seed,oracle); target=query['target']; assert target not in excluded
            if device.type=='cuda':torch.cuda.synchronize()
            t=time.perf_counter(); u=torch.tensor([query['user']],device=device); x=torch.tensor([pad(h,model.T)],device=device); q=model(u,x)[0]; scores,ids=shortlist(q,model.items.weight,excluded); ranking=rerank(scores,ids,sig,model.g.lam if lam is None else lam)
            if device.type=='cuda':torch.cuda.synchronize()
            elapsed=(time.perf_counter()-t)*1000; rank=ranking.index(target)+1 if target in ranking else None; top=ranking[:10]; covered.update(top); rho=similarity(sig,top); pairs=len(top)*(len(top)-1)//2; ild=float((1-rho[np.triu_indices(len(top),1)]).mean()) if pairs else 0.; novelty=float(np.mean(-np.log2((counts[top]+1)/(total+ni)))) if top else 0.; meta=[]
            if metadata is not None:
                for j,i in enumerate(top):
                    for l in top[j+1:]:
                        a,b=metadata.get(i,set()),metadata.get(l,set())
                        if a and b:meta.append(1-len(a&b)/len(a|b))
            r={'uid':query['uid'],'rank':rank,'support':len(h),'eligible':ni-len(excluded),'list':ranking,'ild':ild,'novelty':novelty,'meta_ild':float(np.mean(meta)) if meta else None,'meta_pairs':len(meta),'pairs':pairs,'ms':elapsed,'shortlist_hit':int(target in ids)}
            for k in (5,10,20):
                hit=int(rank is not None and rank<=k); r[f'hr{k}']=hit; r[f'ndcg{k}']=hit/math.log2(rank+1) if hit else 0.; r[f'mrr{k}']=hit/rank if hit else 0.
            rows.append(r)
    if not rows: raise ValueError('Required cohort empty')
    keys=['ild','novelty','shortlist_hit']+[f'{m}{k}' for m in ['hr','ndcg','mrr'] for k in (5,10,20)]; metrics={k:float(np.mean([r[k] for r in rows])) for k in keys}; valid=[r['meta_ild'] for r in rows if r['meta_ild'] is not None]; metrics.update(n=len(rows),coverage=len(covered)/ni,p95=float(np.quantile([r['ms'] for r in rows],.95)),meta_ild=float(np.mean(valid)) if valid else None,meta_coverage=sum(r['meta_pairs'] for r in rows)/max(1,sum(r['pairs'] for r in rows)))
    return metrics,rows

def latency_panel(model,queries,sig,device,lam=None):
    """20 untimed warm-ups, three timed passes over up to 256 fixed warm queries."""
    from .data import stable
    panel=sorted(queries,key=lambda q:stable('latency:'+q['uid']))[:256]
    if not panel:raise ValueError('Empty latency panel')
    model.eval(); times=[]
    def one(q):
        h,exclude=history_view(q); u=torch.tensor([q['user']],device=device); x=torch.tensor([pad(h,model.T)],device=device); v=model(u,x)[0]; s,ids=shortlist(v,model.items.weight,exclude); rerank(s,ids,sig,model.g.lam if lam is None else lam)
    with torch.inference_mode():
        for j in range(20):one(panel[j%len(panel)])
        if device.type=='cuda':torch.cuda.synchronize()
        for _ in range(3):
            for q in panel:
                if device.type=='cuda':torch.cuda.synchronize()
                t=time.perf_counter();one(q)
                if device.type=='cuda':torch.cuda.synchronize()
                times.append((time.perf_counter()-t)*1000)
    return {'p50':float(np.quantile(times,.5)),'p95':float(np.quantile(times,.95)),'p99':float(np.quantile(times,.99)),'throughput':1000/float(np.mean(times)),'timed_queries':len(times)}
