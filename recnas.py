"""Reference implementation of revised CA-MF-RecNAS. No benchmark results bundled."""
import argparse, dataclasses, hashlib, json, math, random, time, pathlib, gzip
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

@dataclasses.dataclass(frozen=True)
class Arch:
    d:int; enc:str; blocks:tuple; width:int; dropout:float; tau:float; lam:float
    def __post_init__(self):
        assert self.d in (16,32,64,128,256) and self.enc in ('product','concat','attn','mean')
        assert 1<=len(self.blocks)<=8 and self.width in (64,128,256,512)
        assert self.dropout in (0.,.1,.2,.3,.5) and self.tau in (1.,3.,5.,10.) and self.lam in (0.,.1,.25,.5)
        for b,a,k in self.blocks:
            assert b in ('mlp','attn','dwc','gcn') and a in ('relu','elu','gelu')
            assert k in ((1,2,4,8) if b=='attn' else (1,3,5) if b=='dwc' else (1,)) and (b!='attn' or self.d%k==0)

def block(r):
    b=r.choice(('mlp','attn','dwc','gcn')); return (b,r.choice(('relu','elu','gelu')),r.choice((1,2,4,8) if b=='attn' else (1,3,5) if b=='dwc' else (1,)))
def sample(r):
    return Arch(r.choice((16,32,64,128,256)),r.choice(('product','concat','attn','mean')),tuple(block(r) for _ in range(r.randint(1,8))),r.choice((64,128,256,512)),r.choice((0.,.1,.2,.3,.5)),r.choice((1.,3.,5.,10.)),r.choice((0.,.1,.25,.5)))
def child(a,b,op,pc,pm,r):
    x=dataclasses.asdict(a); y=dataclasses.asdict(b)
    if r.random()<pc:
        if op==0:
            for k in x:
                if r.random()<.5: x[k]=y[k]
        elif op==1:
            x['blocks']=(a.blocks[:r.randint(1,len(a.blocks))]+b.blocks[r.randrange(len(b.blocks)):])[:8]
        else:
            for k in ('d','enc','width','dropout','tau','lam'): x[k]=y[k]
    z=dataclasses.asdict(sample(r))
    for k in x:
        if r.random()<pm: x[k]=z[k]
    return Arch(**x)

def seedall(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def load(path,kind):
    if kind=='ml100k': df=pd.read_csv(path,sep='\t',names=['u','i','r','t'])
    elif kind=='ml1m': df=pd.read_csv(path,sep='::',engine='python',names=['u','i','r','t'],encoding='latin1')
    elif kind=='amazon':
        if str(path).endswith('.csv'): df=pd.read_csv(path,names=['i','u','r','t'])
        else:
            with gzip.open(path,'rt') as f:
                df=pd.DataFrame((z['reviewerID'],z['asin'],z['overall'],z['unixReviewTime']) for z in map(json.loads,f)); df.columns=['u','i','r','t']
    else: df=pd.read_csv(path)
    return df

def split(df,seed=17):
    df=df.loc[df.r>=4,['u','i','t']].dropna().sort_values(['t','u','i']).drop_duplicates(['u','i'],keep='first')
    t0,t1=np.quantile(df.t,[.7,.85],method='higher')
    if t0>=t1: raise ValueError('Time cutoffs coincide')
    def cohort(u): return int(hashlib.sha256(f'{seed}:{u}'.encode()).hexdigest()[:8],16)%10
    df['c']=df.u.map(cohort); pre=df[(df.t<t0)&(df.c>=2)]
    us={u:j+1 for j,u in enumerate(sorted(pre.u.unique()))}; items={i:j+1 for j,i in enumerate(sorted(pre.i.unique()))}
    train=defaultdict(list)
    for u,i,t in pre[['u','i','t']].itertuples(index=False): train[us[u]].append((items[i],int(t)))
    queries={}; skipped={}
    for name,lo,hi,c in [('val',t0,t1,0),('test',t1,float('inf'),1)]:
        q=[]; nskip=0
        for u,g in df[(df.c==c)|(df.c>=2)].groupby('u'):
            events=list(g[['i','t']].itertuples(index=False,name=None)); window=[(i,t) for i,t in events if lo<=t<hi]
            if not window: continue
            i,t=window[-1] # last event in window, strict preceding support
            uid=us.get(u,0)
            if i not in items or (cohort(u)>=2 and not uid): nskip+=1; continue
            hist=[items[j] for j,s in events if s<t and j in items]
            q.append((uid,hist,items[i],str(u)))
        queries[name]=q; skipped[name]=nskip
    if not train or not queries['val'] or not queries['test']: raise ValueError('Empty train/validation/test')
    # Fixed item signatures: signed hash of training-user incidences, never test data.
    sig=np.zeros((len(items)+1,64),np.float32); counts=np.zeros(len(items)+1,np.int64)
    for u,events in train.items():
        h=int(hashlib.sha256(str(u).encode()).hexdigest()[:16],16)
        for i,_ in events: sig[i,h%64]+=1 if (h//64)%2 else -1; counts[i]+=1
    sig/=np.maximum(np.linalg.norm(sig,axis=1,keepdims=True),1e-12)
    return train,queries,len(us),len(items),sig,counts,{'cutoffs':[float(t0),float(t1)],'users':len(us),'items':len(items),'train_edges':sum(map(len,train.values())),'skipped':skipped,'query_counts':{k:len(v) for k,v in queries.items()}}

class Layer(nn.Module):
    def __init__(self,d,spec):
        super().__init__(); self.b,a,k=spec; self.act={'relu':F.relu,'elu':F.elu,'gelu':F.gelu}[a]; self.norm=nn.LayerNorm(d)
        if self.b=='attn': self.f=nn.MultiheadAttention(d,k,batch_first=True)
        elif self.b=='dwc': self.f=nn.Sequential(nn.Conv1d(d,d,k,padding=k//2,groups=d),nn.Conv1d(d,d,1))
        else: self.f=nn.Linear(d,d)
    def forward(self,x,mask):
        if self.b=='attn': z=self.f(x,x,x,key_padding_mask=~mask,need_weights=False)[0]
        elif self.b=='dwc': z=self.f(x.transpose(1,2)).transpose(1,2)
        elif self.b=='gcn':
            # normalized star: the first node is the center; history tokens are leaves.
            n=mask[:,1:].sum(1,keepdim=True).clamp_min(1).sqrt().unsqueeze(-1)
            z=torch.cat([(x[:,1:]*mask[:,1:,None]).sum(1,keepdim=True)/n, x[:,:1].expand(-1,x.shape[1]-1,-1)/n],1); z=self.f(z)
        else: z=self.f(x)
        return self.norm(x+self.act(z))*mask.unsqueeze(-1)

class Model(nn.Module):
    def __init__(self,a,U,I,T):
        super().__init__(); self.a=a; d=a.d
        self.user=nn.Embedding(U+1,d,padding_idx=0); self.item=nn.Embedding(I+1,d,padding_idx=0); self.prior=nn.Parameter(torch.zeros(d)); self.pos=nn.Embedding(T,d)
        self.concat=nn.Linear(2*d,d) if a.enc=='concat' else None; self.att=nn.Linear(d,1) if a.enc=='attn' else None
        self.layers=nn.ModuleList(Layer(d,b) for b in a.blocks)
        self.head=nn.Sequential(nn.Linear(d,a.width),nn.GELU(),nn.Dropout(a.dropout),nn.Linear(a.width,d))
    def forward(self,u,h):
        a=self.a; m=h!=0; n=m.sum(1,keepdim=True); v=self.item(h); prior=self.prior.expand(len(u),-1); g=n/(n+a.tau)
        mean=(v*m.unsqueeze(-1)).sum(1)/n.clamp_min(1)
        base=(u!=0).float().unsqueeze(-1)*g*self.user(u)+(1-(u!=0).float().unsqueeze(-1)*g)*prior
        if a.enc=='product': c=base+g*(base*mean)
        elif a.enc=='concat': c=base+g*self.concat(torch.cat((base,mean),-1))
        elif a.enc=='attn':
            logits=self.att(v).squeeze(-1).masked_fill(~m,-1e9); w=torch.softmax(logits,1)*m; c=base+g*(w.unsqueeze(-1)*v).sum(1)
        else: c=base+g*mean
        x=torch.cat((c[:,None],(v+self.pos(torch.arange(h.shape[1],device=h.device)))*m[:,:,None]),1); mask=torch.cat((torch.ones_like(m[:,:1]),m),1)
        for layer in self.layers: x=layer(x,mask)
        return self.head(x[:,0])

def pad(h,T):
    h=h[-T:]; return h+[0]*(T-len(h))

def train_model(a,train,U,I,T,epochs,fraction,seed,device,robust=True):
    seedall(seed); rng=np.random.default_rng(seed); model=Model(a,U,I,T).to(device); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    # Timestamp ties excluded from prefix; negatives exclude all observed training positives.
    examples=[]; positives={u:{i for i,t in v} for u,v in train.items()}
    for u,v in train.items():
        if len(positives[u])==I: continue
        chosen=np.sort(rng.choice(len(v),max(1,math.ceil(fraction*len(v))),replace=False))
        kept=[v[k] for k in chosen]; seen=[]; j=0
        for i,t in kept:
            while j<len(kept) and kept[j][1]<t: seen.append(kept[j][0]); j+=1
            examples.append((u,tuple(seen[-T:]),i))
    if not examples: raise ValueError('No training examples')
    for epoch in range(epochs):
        model.train()
        for ids in np.array_split(rng.permutation(len(examples)),max(1,math.ceil(len(examples)/256))):
            batch=[examples[k] for k in ids]; uu=[]; hh=[]; pp=[]; nn_= []
            for u,h,i in batch:
                j=int(rng.integers(1,I+1))
                while j in positives[u]: j=int(rng.integers(1,I+1))
                hh.append(pad(list(h),T)); uu.append(u); pp.append(i); nn_.append(j)
            u,h,p,n=[torch.tensor(x,device=device) for x in (uu,hh,pp,nn_)]; q=model(u,h); loss=F.softplus((q*(model.item(n)-model.item(p))).sum(1)).mean()
            if robust:
                h2=h.masked_fill(torch.rand(h.shape,device=device)<.5,0); u2=u.masked_fill(torch.rand(u.shape,device=device)<.5,0); q2=model(u2,h2)
                loss=loss+.5*F.softplus((q2*(model.item(n)-model.item(p))).sum(1)).mean()+.1*F.mse_loss(F.normalize(q2,dim=1),F.normalize(q.detach(),dim=1))
            opt.zero_grad(); loss.backward(); opt.step()
    return model

def rerank(ids,scores,sig,lam,k=10):
    if len(ids)==0:return []
    ids=np.asarray(ids); s=np.asarray(scores); s=(s-s.min())/max(float(s.max()-s.min()),1e-12); chosen=[]; remain=np.ones(len(ids),bool); red=np.zeros(len(ids))
    for _ in range(min(k,len(ids))):
        v=(1-lam)*s-lam*red; j=int(np.argmax(np.where(remain,v,-np.inf))); chosen.append(int(ids[j])); remain[j]=False; red=np.maximum(red,np.clip(sig[ids]@sig[ids[j]],0,1))
    return chosen

@torch.no_grad()
def evaluate(model,queries,I,T,sig,counts,device,k=10,support=None,retention=1.,seed=17,lam=None):
    model.eval(); rows=[]; catalog=set(); rng=np.random.default_rng(seed); times=[]
    if lam is None: lam=model.a.lam
    for uid,h,target,user in queries:
        full=set(h); h=list(h)
        if retention<1: h=[i for i in h if rng.random()<retention]
        if support is not None: h=h[-support:] if support else []
        start=time.perf_counter(); u=torch.tensor([uid],device=device); x=torch.tensor([pad(h,T)],device=device); q=model(u,x); scored=[]
        # Chunked exact scoring with deterministic tie-breaking; maintain best 100 per chunk.
        for lo in range(1,I+1,4096):
            hi=min(lo+4096,I+1); s=(q@model.item.weight[lo:hi].T).flatten().cpu().numpy(); ids=np.arange(lo,hi); s[np.isin(ids,list(full))]=-np.inf; valid=np.isfinite(s); ids=ids[valid]; s=s[valid]; ix=np.lexsort((ids,-s))[:100]; scored.extend(zip(ids[ix].tolist(),s[ix].tolist()))
        scored=sorted(scored,key=lambda z:(-z[1],z[0]))[:100]; ids=[z[0] for z in scored]; scores=[z[1] for z in scored]; top=rerank(ids,scores,sig,lam,k); times.append(time.perf_counter()-start); catalog.update(top)
        rank=top.index(target)+1 if target in top else None; hr=float(rank is not None); dcg=1/math.log2(rank+1) if rank else 0.; rr=1/rank if rank else 0.
        sims=sig[top]@sig[top].T; ild=float(1-np.clip(sims[np.triu_indices(len(top),1)],0,1).mean()) if len(top)>1 else 0.
        novelty=float(np.mean(-np.log2((counts[top]+1)/(counts.sum()+I)))) if top else 0.
        rows.append({'user':user,'cold':uid==0,'n_support':len(h),'hr':hr,'ndcg':dcg,'mrr':rr,'precision':hr/k,'ild':ild,'novelty':novelty})
    if not rows: raise ValueError('Empty queries')
    f=pd.DataFrame(rows); out={c:float(f[c].mean()) for c in ('hr','ndcg','mrr','precision','ild','novelty')}; out['coverage']=len(catalog)/I; out['p95_ms']=float(np.quantile(times,.95)*1000); return out,rows

# Exact dominated volume for minimization, via recursive coordinate sweep.
def hv(points,ref=(1.,1.,1.)):
    p=np.asarray(points,float).reshape(-1,len(ref)); r=np.asarray(ref,float); p=p[np.all(p<r,axis=1)]
    if not len(p): return 0.
    if len(ref)==1: return float(r[0]-p[:,0].min())
    xs=np.unique(np.r_[p[:,0],r[0]]); return float(sum((b-a)*hv(p[p[:,0]<=a,1:],r[1:]) for a,b in zip(xs[:-1],xs[1:])))
def fronts(p):
    x=np.asarray(p); todo=list(range(len(x))); out=[]
    while todo:
        f=[i for i in todo if not any(np.all(x[j]<=x[i]) and np.any(x[j]<x[i]) for j in todo if j!=i)]; out.append(f); fs=set(f); todo=[i for i in todo if i not in fs]
    return out

def select(records,N):
    fs=fronts([z['f'] for z in records]); out=[]
    for f in fs:
        if len(out)+len(f)<=N: out.extend(f); continue
        a=np.array([records[i]['f'] for i in f]); dist=np.zeros(len(f))
        for j in range(a.shape[1]):
            o=np.argsort(a[:,j]); dist[o[[0,-1]]]=np.inf; span=a[o[-1],j]-a[o[0],j]
            if span>0: dist[o[1:-1]]+=(a[o[2:],j]-a[o[:-2],j])/span
        out.extend([f[i] for i in np.argsort(-dist,kind='stable')[:N-len(out)]]); break
    return [records[i] for i in out]
def feat(a,rec):
    return [rec['utility'],math.log1p(rec['params']),math.log1p(rec['p95_ms']),a.d,a.width,len(a.blocks),a.tau,a.lam,a.dropout]+[sum(b[0]==k for b in a.blocks) for k in ('mlp','gcn','attn','dwc')]
def objective(u,p,ms): return [1-u,p/(p+1e6),ms/(ms+10.)]
def fuzzy(h,g):
    # Continuous triangular/shoulder input sets, singleton Sugeno outputs.
    def weights(x,l,m,r): return np.array([np.clip((m-x)/(m-l),0,1),max(0,1-abs(x-m)/(m-l if x<=m else r-m)),np.clip((x-m)/(r-m),0,1)])
    w=np.outer(weights(h,0,.05,.15),weights(g,.1,.4,.7)); pc=np.array([[.9,.9,.7],[.9,.7,.7],[.7,.7,.55]]); pm=np.array([[.25,.1,.1],[.1,.1,.02],[.1,.02,.02]])
    return float((w*pc).sum()/w.sum()),float((w*pm).sum()/w.sum())
def gd(pop):
    def tokens(a):return [a.d,a.enc,a.width,a.dropout,a.tau,a.lam]+list(a.blocks)
    def lev(a,b):
        prev=list(range(len(b)+1))
        for i,x in enumerate(a,1):
            curr=[i]+[0]*len(b)
            for j,y in enumerate(b,1): curr[j]=min(curr[j-1]+1,prev[j]+1,prev[j-1]+(x!=y))
            prev=curr
        return prev[-1]/max(len(a),len(b))
    a=[tokens(x['a']) for x in pop]; return float(np.mean([lev(x,y) for i,x in enumerate(a) for y in a[i+1:]])) if len(a)>1 else 0.

def search(data,args):
    train,qs,U,I,sig,counts,stats=data; r=random.Random(args.seed); dev=args.device; T=args.history; log=[]; elapsed=0.; full=[]; low=[]; cache={}; robust=not args.no_robust
    def evaluate_arch(a,fidelity):
        nonlocal elapsed
        key=(a,fidelity)
        if key in cache:return cache[key]
        t=time.perf_counter(); model=train_model(a,train,U,I,T,args.low_epochs if fidelity=='low' else args.full_epochs,args.fraction if fidelity=='low' else 1.,args.seed,dev,robust)
        # Validation only. Stress quality on unseen users and masked histories.
        warm=[z for z in qs['val'] if z[0]]; cold=[z for z in qs['val'] if not z[0]]
        if not warm or not cold: raise ValueError('Validation requires warm and cold users')
        m,_=evaluate(model,warm,I,T,sig,counts,dev,lam=0 if args.no_diversity else None); c,_=evaluate(model,cold,I,T,sig,counts,dev,support=3,lam=0 if args.no_diversity else None); s,_=evaluate(model,warm,I,T,sig,counts,dev,retention=.25,lam=0 if args.no_diversity else None)
        quality=.5*m['ndcg']+.25*c['ndcg']+.25*s['ndcg']; utility=.9*quality+.1*m['ild'] if not args.no_diversity else quality
        cost=time.perf_counter()-t; elapsed+=cost; p=sum(x.numel() for x in model.parameters()); z={'a':a,'utility':utility,'params':p,'p95_ms':m['p95_ms'],'f':objective(utility,p,m['p95_ms']),'cost':cost,'metrics':m,'cold':c,'sparse':s,'fidelity':fidelity}; cache[key]=z; log.append(z); return z
    # Fixed calibration split: fit 60%, residual 40%; no search points in calibration.
    C=[]; used=set()
    while len(C)<args.calibration:
        a=sample(r)
        if a not in used: used.add(a); C.append(a)
    pairs=[(evaluate_arch(a,'low'),evaluate_arch(a,'full')) for a in C]; nfit=max(2,int(.6*len(C))); nfit=min(nfit,len(C)-1); X=np.array([feat(a,z) for a,(z,_) in zip(C,pairs)]); Y=np.array([b['f']+[math.log(max(b['cost'],1e-6))] for _,b in pairs]); scaler=StandardScaler().fit(X[:nfit]); reg=Ridge(alpha=1.).fit(scaler.transform(X[:nfit]),Y[:nfit]); resid=Y[nfit:]-reg.predict(scaler.transform(X[nfit:])); full=[b for _,b in pairs]; pop=select([a for a,_ in pairs],args.population); prob=np.ones(3)/3; ema=np.zeros(3); history=[]; prev=hv([z['f'] for z in full]); progress=0.
    for gen in range(args.generations):
        if elapsed>=args.budget:break
        pc,pm=fuzzy(progress,gd(pop)) if args.policy=='adaptive' and not getattr(args,'fixed_rates',False) else (.7,.1); groups=[[],[],[]]; common=[z['f'] for z in pop]; basehv=hv(common); slots=np.full(3,2); slots+=np.random.default_rng(args.seed+gen).multinomial(args.population-6,prob)
        for op,num in enumerate(slots):
            for _ in range(num):
                if elapsed>=args.budget:break
                for retry in range(100):
                    a,b=r.choices(pop,k=2); c=sample(r) if args.policy=='random' else child(a['a'],b['a'],op,pc,pm,r)
                    if c not in used:break
                else:continue
                used.add(c); groups[op].append(evaluate_arch(c,'low'))
        new=[z for g in groups for z in g]; low.extend(new)
        if not new:break
        rewards=np.array([(hv(common+[z['f'] for z in g])-basehv)/(sum(z['cost'] for z in g)+1e-9) if g else 0 for g in groups]); 
        if getattr(args,'cost_blind_credit',False): rewards=np.array([hv(common+[z['f'] for z in g])-basehv for g in groups])
        ema=.7*ema+.3*rewards
        if args.policy=='adaptive' and not getattr(args,'uniform_credit',False):
            good=(ema>ema.mean())&(ema>0)
            if good.any():prob=.9*prob+.1*good/good.sum()
        pop=select(pop+new,args.population); ref=[z['f'] for z in full]; h0=hv(ref)
        def score(z):
            pred=reg.predict(scaler.transform([feat(z['a'],z)]))[0]; draws=np.clip(pred[:3]+resid[:,:3],0,1); gain=np.array([hv(ref+[x.tolist()])-h0 for x in draws]); cost=math.exp(np.clip(pred[3]+np.median(resid[:,3]),-20,30)); return max(0,float(np.quantile(gain,.1)))/(cost+1e-9)
        if args.policy=='adaptive' and not getattr(args,'utility_promotion',False): ranked=sorted(new,key=lambda z:(score(z),z['utility']),reverse=True)
        elif args.policy=='random': ranked=r.sample(new,len(new))
        else:ranked=sorted(new,key=lambda z:z['utility'],reverse=True)
        for z in ranked[:args.promote]:
            if elapsed>=args.budget:break
            full.append(evaluate_arch(z['a'],'full'))
        now=hv([z['f'] for z in full]); progress=(now-prev)/max(prev,1e-8); prev=now; history.append({'generation':gen,'hv':now,'eval_seconds':elapsed,'prob':prob.tolist(),'pc':pc,'pm':pm,'gd':gd(pop),'evaluated_slots':[len(g) for g in groups],'reward':rewards.tolist()})
    # Validation-only fixed scalar decision; archive also returned.
    best=min(full,key=lambda z:.7*z['f'][0]+.15*z['f'][1]+.15*z['f'][2]); t=time.perf_counter(); model=train_model(best['a'],train,U,I,T,args.full_epochs,1.,args.seed,dev,robust); final_train=time.perf_counter()-t; test={}; raw={}; t=time.perf_counter()
    for label,query,kwargs in [('warm',[z for z in qs['test'] if z[0]],{}),('cold0',[z for z in qs['test'] if not z[0]],{'support':0}),('cold1',[z for z in qs['test'] if not z[0]],{'support':1}),('cold3',[z for z in qs['test'] if not z[0]],{'support':3}),('cold5',[z for z in qs['test'] if not z[0]],{'support':5}),('sparse25',[z for z in qs['test'] if z[0]],{'retention':.25}),('sparse50',[z for z in qs['test'] if z[0]],{'retention':.5})]:
        if query:test[label],raw[label]=evaluate(model,query,I,T,sig,counts,dev,lam=0 if args.no_diversity else None,**kwargs)
    def serialize(z):return {**z,'a':dataclasses.asdict(z['a'])}
    return {'config':vars(args),'split':stats,'best':serialize(best),'archive':[serialize(full[i]) for i in fronts([z['f'] for z in full])[0]],'evaluations':[serialize(z) for z in log],'history':history,'test':test,'per_user':raw,'calibration_seconds':sum(a['cost']+b['cost'] for a,b in pairs),'evaluation_seconds':elapsed,'final_train_seconds':final_train,'test_seconds':time.perf_counter()-t,'device':str(dev),'torch':torch.__version__}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--kind',choices=['ml100k','ml1m','amazon','csv'],required=True); p.add_argument('--out',required=True); p.add_argument('--seed',type=int,default=17); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--policy',choices=['adaptive','fixed','random'],default='adaptive'); p.add_argument('--population',type=int,default=40); p.add_argument('--generations',type=int,default=80); p.add_argument('--calibration',type=int,default=30); p.add_argument('--promote',type=int,default=4); p.add_argument('--low-epochs',type=int,default=5); p.add_argument('--full-epochs',type=int,default=50); p.add_argument('--fraction',type=float,default=.2); p.add_argument('--history',type=int,default=50); p.add_argument('--budget',type=float,default=86400); p.add_argument('--no-robust',action='store_true'); p.add_argument('--no-diversity',action='store_true'); p.add_argument('--fixed-rates',action='store_true'); p.add_argument('--uniform-credit',action='store_true'); p.add_argument('--cost-blind-credit',action='store_true'); p.add_argument('--utility-promotion',action='store_true'); args=p.parse_args(); assert args.population>=6 and args.calibration>=6 and args.history>=1 and args.promote>=1 and 0<args.fraction<=1
    seedall(args.seed); torch.set_num_threads(min(4,torch.get_num_threads())); start=time.perf_counter(); data=split(load(args.data,args.kind)); out=search(data,args); out['wall_seconds']=time.perf_counter()-start; out['data_sha256']=hashlib.file_digest(open(args.data,'rb'),'sha256').hexdigest(); out['hardware']=torch.cuda.get_device_name(args.device) if str(args.device).startswith('cuda') else __import__('platform').processor(); path=pathlib.Path(args.out); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
