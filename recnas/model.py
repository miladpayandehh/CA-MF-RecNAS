from dataclasses import dataclass,asdict
import json, math
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class Gene:
    d:int; encoder:str; blocks:tuple; head:int; dropout:float; tau:int; lam:float
    def key(self): return json.dumps(asdict(self),sort_keys=True,separators=(',',':'))
    def tokens(self): return (self.d,self.encoder,self.head,self.dropout,self.tau,self.lam,*self.blocks)

class Block(nn.Module):
    def __init__(self,d,spec):
        super().__init__(); self.kind,act,param=spec; self.act={'relu':nn.ReLU(),'elu':nn.ELU(),'gelu':nn.GELU()}[act]; self.norm=nn.LayerNorm(d,eps=1e-5)
        if self.kind=='attention': self.op=nn.MultiheadAttention(d,param,batch_first=True)
        elif self.kind=='depthwise': self.op=nn.Sequential(nn.Conv1d(d,d,param,padding=param//2,groups=d),nn.Conv1d(d,d,1))
        else: self.op=nn.Linear(d,d)
    def forward(self,x,m):
        if self.kind=='attention': z=self.op(x,x,x,key_padding_mask=~m,need_weights=False)[0]
        elif self.kind=='depthwise': z=self.op(x.transpose(1,2)).transpose(1,2)
        elif self.kind=='graph':
            n=m[:,1:].sum(1).clamp(min=1).to(x.dtype).sqrt()[:,None,None]; center=x[:,1:].sum(1,keepdim=True)/n; leaves=x[:,:1].expand_as(x[:,1:])/n; z=self.op(torch.cat([center,leaves],1))
        else: z=self.op(x)
        return self.norm(x+self.act(z))*m.unsqueeze(-1)

class Recommender(nn.Module):
    def __init__(self,nu,ni,g,T=50,variant='A0'):
        super().__init__(); self.g=g; self.T=T; self.variant=variant; d=g.d
        self.users=nn.Embedding(nu+1,d,padding_idx=0); self.items=nn.Embedding(ni+1,d,padding_idx=0); self.pos=nn.Embedding(T,d); self.prior=nn.Parameter(torch.empty(d))
        self.concat=nn.Linear(2*d,d) if g.encoder=='concat' else None; self.att=nn.Linear(d,1,bias=False) if g.encoder=='attention' else None
        self.blocks=nn.ModuleList(Block(d,b) for b in g.blocks); self.head=nn.Sequential(nn.Linear(d,g.head),nn.GELU(),nn.Dropout(g.dropout),nn.Linear(g.head,d))
        for mod in self.modules():
            if isinstance(mod,nn.Embedding): nn.init.normal_(mod.weight,std=d**-.5)
            elif isinstance(mod,(nn.Linear,nn.Conv1d)): nn.init.xavier_uniform_(mod.weight); nn.init.zeros_(mod.bias) if mod.bias is not None else None
        nn.init.normal_(self.prior,std=d**-.5)
        with torch.no_grad(): self.users.weight[0].zero_(); self.items.weight[0].zero_()
    def forward(self,u,h):
        mask=h.ne(0); n=mask.sum(1,keepdim=True).to(self.prior.dtype); g=n/(n+self.g.tau); a=u.ne(0).unsqueeze(1)
        gid=torch.ones_like(g) if self.variant in ('A1','A14') else g; gc=torch.ones_like(g) if self.variant in ('A2','A14') else g
        b=a*gid*self.users(u)+(1-a*gid)*self.prior; e=self.items(h); m=e.sum(1)/n.clamp(min=1)
        if self.g.encoder=='product': c=b*m
        elif self.g.encoder=='concat': c=self.concat(torch.cat([b,m],1))
        elif self.g.encoder=='attention':
            z=self.att(e).squeeze(-1).masked_fill(~mask,-1e9); w=z.softmax(1)*mask; c=(w.unsqueeze(-1)*e).sum(1)
        else: c=m
        c=b+gc*c; x=torch.cat([c[:,None],(e+self.pos(torch.arange(h.shape[1],device=h.device)))*mask[:,:,None]],1); valid=torch.cat([torch.ones_like(mask[:,:1]),mask],1)
        for block in self.blocks: x=block(x,valid)
        return self.head(x[:,0])
    def loss(self,u,h,p,n):
        delta=self.items(n)-self.items(p); q=self(u,h); base=F.softplus((q*delta).sum(-1)).mean()
        if self.variant=='A5': return base
        up=u.masked_fill(torch.rand(u.shape,device=u.device)<.5,0); hp=h.masked_fill(torch.rand(h.shape,device=h.device)<.5,0); qp=self(up,hp)
        norm=lambda x: x.float()/torch.sqrt(x.float().square().sum(-1,keepdim=True)+1e-6)
        bpr=F.softplus((qp*delta).sum(-1)).mean(); con=(norm(qp)-norm(q).detach()).square().sum(-1).mean()/4
        return base+(0 if self.variant=='A3' else .5)*bpr+(0 if self.variant=='A4' else .1)*con
