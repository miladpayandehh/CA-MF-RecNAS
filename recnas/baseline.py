"""Classical comparison implementations. Cold MF uses explicit history pooling."""
import numpy as np
import torch
from torch import nn
from scipy.sparse import csr_matrix, diags

class Popularity:
    def __init__(self,counts):self.counts=np.asarray(counts,float)
    def score(self,user,history):return self.counts.copy()

class BPRMF(nn.Module):
    def __init__(self,nu,ni,d=64):
        super().__init__();self.u=nn.Embedding(nu+1,d,padding_idx=0);self.i=nn.Embedding(ni+1,d,padding_idx=0)
        nn.init.normal_(self.u.weight,std=d**-.5);nn.init.normal_(self.i.weight,std=d**-.5)
        with torch.no_grad():self.u.weight[0].zero_();self.i.weight[0].zero_()
    def loss(self,u,p,n):return torch.nn.functional.softplus((self.u(u)*(self.i(n)-self.i(p))).sum(-1)).mean()
    @torch.no_grad()
    def score(self,user,history):
        dev=self.i.weight.device
        if user: q=self.u.weight[user]
        elif history:q=self.i(torch.tensor(history,device=dev)).mean(0)
        else:raise ValueError('Use popularity for empty unseen history')
        return (self.i.weight@q).cpu().numpy()

def train_matrix(hist,nu,ni):
    edges=[(u,i) for u,events in hist.items() for _,i in events]; u,i=zip(*edges);return csr_matrix((np.ones(len(edges)),(u,i)),shape=(nu+1,ni+1))
class ItemKNN:
    def __init__(self,X,k=100):
        norms=np.sqrt(np.asarray(X.power(2).sum(0)).ravel()); D=diags(1/np.maximum(norms,1e-12)); S=(D@(X.T@X)@D).tocsc();S.setdiag(0);S.eliminate_zeros();rows=[];cols=[];vals=[]
        for j in range(S.shape[1]):
            a,b=S.indptr[j:j+2]; idx=np.lexsort((S.indices[a:b],-S.data[a:b]))[:k];rows.extend(S.indices[a:b][idx]);cols.extend([j]*len(idx));vals.extend(S.data[a:b][idx])
        self.S=csr_matrix((vals,(rows,cols)),shape=S.shape);self.X=X
    def score(self,user,history):return np.asarray(self.S[list(set(history)),:].sum(0)).ravel()
class EASE:
    def __init__(self,X,reg=1000,max_bytes=2_000_000_000):
        n=X.shape[1]
        if n*n*8*4>max_bytes:raise MemoryError('Dense EASE matrix exceeds declared limit')
        G=(X.T@X).toarray();G.flat[::n+1]+=reg;P=np.linalg.inv(G);self.B=-P/np.diag(P)[None,:];np.fill_diagonal(self.B,0)
    def score(self,user,history):return self.B[list(set(history))].sum(0)
