import hashlib, math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SALT='CA-MF-RecNAS-split-v1'
def stable(s): return int.from_bytes(hashlib.sha256(str(s).encode()).digest()[:8], 'big')
def cohort(u):
    z=stable(SALT+':'+str(u))%100
    return 'warm' if z<80 else 'cold_val' if z<90 else 'cold_test'
def load(path, kind):
    sep={'ml100k':'\t','ml1m':'::','amazon':','}[kind]
    df=pd.read_csv(path,sep=sep,engine='python' if kind=='ml1m' else 'c',header=None,names=['i','u','rating','t'] if kind=='amazon' else ['u','i','rating','t'],dtype={'u':str,'i':str})
    df['rating']=pd.to_numeric(df.rating,errors='coerce'); df['t']=pd.to_numeric(df.t,errors='coerce')
    return df.dropna().loc[lambda x: np.isfinite(x.rating)&np.isfinite(x.t)&(x.rating>=4)].sort_values(['t','u','i'],kind='stable').drop_duplicates(['u','i']).reset_index(drop=True)

def split(df):
    times=np.sort(df.t.to_numpy()); t0,t1=[times[math.ceil(q*len(times))-1] for q in (.70,.85)]
    df=df.assign(cohort=df.u.map(cohort)); tr=df[(df.cohort=='warm')&(df.t<t0)]
    users={u:j+1 for j,u in enumerate(sorted(tr.u.unique()))}; items={i:j+1 for j,i in enumerate(sorted(tr.i.unique()))}
    histories=defaultdict(list)
    for r in tr.itertuples(): histories[users[r.u]].append((int(r.t),items[r.i]))
    queries={'val':[], 'test':[]}; exclusions=Counter(); initial=Counter()
    for u,g in df.groupby('u',sort=False):
        c=cohort(u)
        for name,lo,hi in [('val',t0,t1),('test',t1,np.inf)]:
            if c not in ('warm','cold_'+name): continue
            w=g[(g.t>=lo)&(g.t<hi)]
            if w.empty: continue
            target=w.sort_values(['t','i'],ascending=[False,True]).iloc[0]; key=f'{name}_{c}'; initial[key]+=1
            if target.i not in items or (c=='warm' and u not in users): exclusions[key]+=1; continue
            prefix=g[g.t<target.t].sort_values(['t','i']); h=[items[i] for i in prefix.i if i in items]
            queries[name].append({'user':users.get(u,0),'uid':u,'cohort':c,'target':items[target.i],'history':h,'removed':len(prefix)-len(h)})
    sig=np.zeros((len(items)+1,64),np.float32); counts=np.zeros(len(items)+1,np.int64)
    for u,events in histories.items():
        h=stable('signature:'+str(u)); bucket=h%64; sign=1 if (h//64)%2 else -1
        for _,i in events: sig[i,bucket]+=sign; counts[i]+=1
    norms=np.linalg.norm(sig,axis=1,keepdims=True); sig/=np.maximum(norms,1e-12)
    stats={'positive_users':int(df.u.nunique()),'positive_items':int(df.i.nunique()),'positive_edges':len(df),'train_users':len(users),'train_items':len(items),'train_edges':len(tr),'t0':float(t0),'t1':float(t1),'initial':dict(initial),'excluded':dict(exclusions),'queries':{k:len(v) for k,v in queries.items()}}
    return histories,users,items,queries,sig,counts,stats

def history_view(q,cap=None,retention=1.,seed=17,oracle=False):
    full=q['history']; h=full if cap is None else (full[-cap:] if cap else [])
    if retention<1:
        rng=np.random.default_rng(stable(f'{seed}:{q["uid"]}:mask')); h=[i for i in h if rng.random()<retention]
    return h, set(full if oracle else h)

def pad(h,T=50):
    h=h[-T:]; return h+[0]*(T-len(h))

class Pairs(Dataset):
    def __init__(self,histories,n_items,fraction,seed,T=50):
        self.T=T; self.n_items=n_items; self.rows=[]; self.seen={u:{i for _,i in h} for u,h in histories.items()}
        rng=np.random.default_rng(seed)
        for u,events in histories.items():
            if len(self.seen[u])==n_items: continue
            if fraction<1: events=[events[j] for j in sorted(rng.choice(len(events),max(1,math.ceil(fraction*len(events))),replace=False))]
            events=sorted(events); prefix=[]; j=0
            while j<len(events):
                k=j+1
                while k<len(events) and events[k][0]==events[j][0]: k+=1
                for _,i in events[j:k]: self.rows.append((u,tuple(prefix[-T:]),i))
                prefix.extend(i for _,i in events[j:k]); j=k
    def __len__(self): return len(self.rows)
    def __getitem__(self,j):
        u,h,p=self.rows[j]; n=int(torch.randint(1,self.n_items+1,()).item())
        while n in self.seen[u]: n=int(torch.randint(1,self.n_items+1,()).item())
        return u,torch.tensor(pad(list(h),self.T)),p,n
