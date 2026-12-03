import math
import numpy as np
from .model import Gene

def random_gene(rng):
    pick=lambda a:a[int(rng.integers(len(a)))]; blocks=[]
    for _ in range(int(rng.integers(1,9))):
        k=pick(['mlp','attention','depthwise','graph']); blocks.append((k,pick(['relu','elu','gelu']),pick([1,2,4,8]) if k=='attention' else pick([1,3,5]) if k=='depthwise' else 0))
    return Gene(pick([16,32,64,128,256]),pick(['product','concat','attention','mean']),tuple(blocks),pick([64,128,256,512]),pick([0,.1,.2,.3,.5]),pick([1,3,5,10]),pick([0,.1,.25,.5]))

def nondominated(points):
    a=np.asarray(points,float); return [i for i,x in enumerate(a) if not np.any(np.all(a<=x,axis=1)&np.any(a<x,axis=1))]
def hv(points,dim=3):
    a=np.asarray(points,float)
    if a.size==0:return 0.
    a=a.reshape(-1,dim); a=a[np.all(a<1,axis=1)];
    if not len(a):return 0.
    if dim==1:return float(1-a.min())
    xs=np.unique(np.r_[a[:,0],1.]); return float(sum((r-l)*hv(a[a[:,0]<=l,1:],dim-1) for l,r in zip(xs[:-1],xs[1:])))
def distance(a,b):
    x,y=a.tokens(),b.tokens(); prev=list(range(len(y)+1))
    for i,p in enumerate(x,1):
        row=[i]
        for j,q in enumerate(y,1): row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(p!=q)))
        prev=row
    return prev[-1]/max(len(x),len(y))
def fuzzy(h,g):
    def m(x,l,c,r):
        lo=np.clip((c-x)/(c-l),0,1); hi=np.clip((x-c)/(r-c),0,1); return np.array([lo,1-lo-hi,hi])
    rules=np.array([[[.9,.25],[.9,.1],[.7,.1]],[[.9,.1],[.7,.1],[.7,.02]],[[.7,.1],[.7,.02],[.55,.02]]]); return np.einsum('i,j,ijk->k',m(h,0,.05,.15),m(g,.1,.4,.7),rules)
def child(a,b,op,pc,pm,rng):
    x=list(a.__dict__.values()); y=list(b.__dict__.values()); fresh=list(random_gene(rng).__dict__.values())
    if rng.random()<pc:
        if op==0: x=[p if rng.random()<.5 else q for p,q in zip(x,y)]
        elif op==1:
            pairs=[p[:i]+q[j:] for p,q in [(a.blocks,b.blocks)] for i in range(len(p)+1) for j in range(len(q)+1) if 1<=len(p[:i]+q[j:])<=8]; x[2]=pairs[int(rng.integers(len(pairs)))]
        else:
            j=int(rng.choice([0,1,3,4,5,6])); x[j]=y[j]
    x=[z if rng.random()<pm else p for p,z in zip(x,fresh)]; return Gene(*x)
def survivors(rows,N):
    remaining=list(rows); out=[]
    while remaining and len(out)<N:
        idx=nondominated([r['f'] for r in remaining]); front=[remaining[i] for i in idx]; selected=set(idx); remaining=[r for i,r in enumerate(remaining) if i not in selected]
        if len(out)+len(front)<=N:out.extend(front);continue
        f=np.asarray([r['f'] for r in front]); d=np.zeros(len(front))
        for j in range(3):
            o=np.argsort(f[:,j],kind='stable'); d[o[[0,-1]]]=np.inf; span=f[o[-1],j]-f[o[0],j]
            if span>0:d[o[1:-1]]+=(f[o[2:],j]-f[o[:-2],j])/span
        out.extend(front[i] for i in sorted(range(len(front)),key=lambda i:(-d[i],front[i]['gene'].key()))[:N-len(out)])
    return out

def features(row):
    g=row['gene']; return np.array([1-row['f'][0],np.log(max(row['latency'],1e-12)),np.log(row['params']),g.d,len(g.blocks),g.dropout,g.head,g.tau,g.lam,*[sum(b[0]==k for b in g.blocks) for k in ['mlp','attention','depthwise','graph']],*[int(g.encoder==k) for k in ['product','concat','attention','mean']],*[sum(b[1]==k for b in g.blocks) for k in ['relu','elu','gelu']]])
class Calibrator:
    def fit(self,pairs,rng):
        x=np.stack([features(a) for a,b in pairs]); y=np.array([[b['f'][0],b['f'][2],np.log(max(b['cost'],1e-12))] for a,b in pairs]); order=rng.permutation(len(x)); n=int(.6*len(x)); a,b=order[:n],order[n:]; self.mu=x[a].mean(0); self.sd=x[a].std(0); self.sd[self.sd==0]=1; z=(x-self.mu)/self.sd; self.intercept=y[a].mean(0); self.w=np.linalg.solve(z[a].T@z[a]+n*np.eye(z.shape[1]),z[a].T@(y[a]-self.intercept)); self.residual=y[b]-(z[b]@self.w+self.intercept); self.residual_x=z[b]; return self
    def predict(self,row,variant='A0'):
        z=(features(row)-self.mu)/self.sd; y=z@self.w+self.intercept; e=self.residual
        if variant=='A11':e=np.zeros_like(e)
        if variant=='A18':e=e[np.argsort(np.linalg.norm(self.residual_x-z,axis=1))[:min(12,len(e))]]; e=np.resize(e,self.residual.shape)
        xy=np.clip(y[:2]+e[:,:2],0,1); return np.column_stack([xy[:,0],np.full(len(e),row['f'][1]),xy[:,1]]),float(np.exp(np.clip(y[2]+np.median(e[:,2]),-20,20)))
def promote(rows,archive,cal,variant='A0',cap=4):
    refs=[[r['f'] for r in archive] for _ in cal.residual]; chosen=[]; rows=list(rows); pred={r['gene'].key():cal.predict(r,variant) for r in rows}
    while rows and len(chosen)<cap:
        h=[hv(a) for a in refs]; gains=[]
        for r in rows:
            coords,cost=pred[r['gene'].key()]; gs=np.array([max(0,hv(a+[v])-z) for a,v,z in zip(refs,coords,h)]); gains.append((float(gs.mean() if variant=='A17' else np.quantile(gs,.1))/(cost+1e-9),float(gs.mean())/(cost+1e-9),cost))
        if max(x[0] for x in gains)>0: key=lambda i:(-gains[i][0],gains[i][2],rows[i]['f'][0],rows[i]['gene'].key())
        elif max(x[1] for x in gains)>0:key=lambda i:(-gains[i][1],gains[i][2],rows[i]['gene'].key())
        else:
            ref=archive+chosen; key=lambda i:(-min([distance(rows[i]['gene'],r['gene']) for r in ref] or [0]),gains[i][2],rows[i]['gene'].key())
        r=rows.pop(min(range(len(rows)),key=key));chosen.append(r)
        if variant!='A10':
            for a,v in zip(refs,pred[r['gene'].key()][0]):a.append(v)
    return chosen
