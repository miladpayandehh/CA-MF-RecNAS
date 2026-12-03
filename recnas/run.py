import argparse, hashlib, json, os, platform, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import load,split,Pairs,stable
from .model import Recommender,Gene
from .search import random_gene,hv,nondominated,child,survivors,fuzzy,distance,Calibrator,promote
from .evaluate import evaluate,latency_panel

def write(path,obj):
    with open(path,'a',encoding='utf8') as f:f.write(json.dumps(obj,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist() if isinstance(x,np.ndarray) else x.__dict__,allow_nan=False)+'\n')
def fit(g,ctx,full,seed,variant):
    hist,users,items,queries,sig,counts,stats,device,args=ctx; torch.manual_seed(seed); model=Recommender(len(users),len(items),g,variant=variant).to(device); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001); ds=Pairs(hist,len(items),1. if full else .2,seed); loader=DataLoader(ds,batch_size=256,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed)); model.train()
    for _ in range(args.full_epochs if full else args.low_epochs):
        for u,h,p,n in loader:
            loss=model.loss(*[v.to(device) for v in (u,h,p,n)]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
    return model

def measure(model,ctx,name,seed,variant,extra=False):
    hist,users,items,queries,sig,counts,stats,device,args=ctx; warm=[q for q in queries[name] if q['cohort']=='warm']; cold=[q for q in queries[name] if q['cohort']!='warm']; lam=0 if variant in ('A7','A15') else None
    sets=[('warm',warm,None,1.,False),('cold3',cold,3,1.,False),('mask25',warm,None,.25,False)]
    if extra:sets += [(f'cold{k}',cold,k,1.,False) for k in (0,1,5)]+[('mask50',warm,None,.5,False)]+[(f'oracle_cold{k}',[q for q in cold if len(q['history'])>=5],k,1.,True) for k in (0,1,3,5)]+[(f'oracle_mask{int(r*100)}',warm,None,r,True) for r in (.25,.5,1.)]
    result={}
    for key,qs,cap,r,oracle in sets:
        if not qs and extra and key.startswith('oracle'):continue
        result[key],rows=evaluate(model,qs,sig,counts,device,seed,cap,r,oracle,metadata=args.metadata_map,lam=lam)
        if extra:
            for row in rows:write(args.out/'queries.jsonl',dict(row,condition=key,seed=args.seed,variant=variant))
    return result

def run(args):
    args.out=Path(args.out);args.out.mkdir(parents=True,exist_ok=False); device=torch.device(args.device); torch.set_num_threads(args.threads); rng=np.random.default_rng(args.seed); data=split(load(args.data,args.kind)); hist,users,items,queries,sig,counts,stats=data
    args.metadata_map=None
    if args.metadata:
        raw=json.loads(Path(args.metadata).read_text()); args.metadata_map={items[k]:set(v) for k,v in raw.items() if k in items}
    ctx=(*data,device,args); write(args.out/'manifest.jsonl',{'data':str(args.data),'sha256':hashlib.file_digest(open(args.data,'rb'),'sha256').hexdigest(),'config':{k:str(v) for k,v in vars(args).items() if k!='metadata_map'},'stats':stats,'torch':torch.__version__,'platform':platform.platform(),'hardware':torch.cuda.get_device_name(device) if device.type=='cuda' else platform.processor()}); start=time.perf_counter(); seen=set(); records=[]; full=[]; low=[]; pairs=[]; probs=np.ones(3)/3; reward=np.zeros(3); variant=args.variant
    def elapsed():return time.perf_counter()-start
    def eval_gene(g,fidelity,stage):
        if elapsed()>=args.budget:return None
        t=time.perf_counter(); seed=stable(f'{args.seed}:{g.key()}')%2**31; status='ok'; row=None
        try:
            model=fit(g,ctx,fidelity=='full',seed,variant); metrics=measure(model,ctx,'val',args.seed,variant); w,c,s=[metrics[k]['ndcg10'] for k in ('warm','cold3','mask25')]; q=.5*w+.25*c+.25*s; utility=q if variant in ('A6','A15') else .9*q+.1*metrics['warm']['ild']; p=sum(p.numel() for p in model.parameters() if p.requires_grad); lat=metrics['warm']['p95']; row={'gene':g,'f':[1-utility,p/(p+1e6),lat/(lat+10)],'params':p,'latency':lat,'metrics':metrics}; del model
        except (RuntimeError,ValueError,FloatingPointError) as e:status=type(e).__name__+': '+str(e); torch.cuda.empty_cache() if device.type=='cuda' else None
        cost=time.perf_counter()-t; stamp=elapsed(); write(args.out/'evaluations.jsonl',dict(row or {'gene':g},seed=args.seed,stage=stage,fidelity=fidelity,status=status,cost=cost,completed=stamp));
        if row is not None:
            row.update(cost=cost,completed=stamp); records.append((fidelity,row));
            if fidelity=='full':full.append(row)
        return row
    def unique():
        while True:
            g=random_gene(rng)
            if variant=='A13':g=Gene(g.d,'mean',(('attention','gelu',4),('mlp','gelu',0)),g.head,g.dropout,g.tau,g.lam)
            if variant=='A19':g=Gene(g.d,g.encoder,tuple(b if b[0] in ('mlp','attention') else ('mlp',b[1],0) for b in g.blocks),g.head,g.dropout,g.tau,g.lam)
            if g.key() not in seen:seen.add(g.key());return g
    def archive():return [full[i] for i in nondominated([r['f'] for r in full])] if full else []
    if args.fixed_gene:
        raw=json.loads(Path(args.fixed_gene).read_text()); raw=raw.get('gene',raw); raw['blocks']=tuple(tuple(b) for b in raw['blocks']); eval_gene(Gene(**raw),'full','fixed_genotype')
    elif variant in ('A12','random_full','A13'):
        for _ in range(min(80,args.population*args.generations) if variant=='A13' else args.population*args.generations):
            if elapsed()>=args.budget:break
            g=unique()
            eval_gene(g,'full','search')
    else:
        while len(pairs)<args.calibration and elapsed()<args.budget:
            g=unique(); a=eval_gene(g,'low','calibration'); b=eval_gene(g,'full','calibration') if a else None
            if a and b:pairs.append((a,b));low.append(a)
        if len(pairs)<args.calibration:
            write(args.out/'summary.jsonl',{'status':'incomplete_calibration','pairs':len(pairs),'elapsed':elapsed()});return
        cal=Calibrator().fit(pairs,rng); np.savez(args.out/'calibration.npz',mean=cal.mu,scale=cal.sd,weights=cal.w,intercept=cal.intercept,residual=cal.residual); pop=survivors(low,args.population); previous=hv([r['f'] for r in archive()]); progress=0.; stagnation=0
        for gen in range(args.generations):
            if elapsed()>=args.budget:break
            gdiv=np.mean([distance(a['gene'],b['gene']) for j,a in enumerate(pop) for b in pop[j+1:]]) if len(pop)>1 else 0.; pc,pm=fuzzy(progress,gdiv)
            if variant=='A8':pc,pm=.7,.1
            if variant=='A20':pc,pm=(.9,.25) if stagnation>=3 else (.7,.1)
            slots=np.full(3,2)+rng.multinomial(args.population-6,probs); offspring=[]; ref=[r['f'] for r in pop]; base=hv(ref); actual=[]
            for op,n in enumerate(slots):
                group=[]; t0=elapsed()
                for _ in range(n):
                    if elapsed()>=args.budget:break
                    for _ in range(50):
                        a,b=[pop[int(rng.integers(len(pop)))]['gene'] for _ in range(2)]; g=child(a,b,op,pc,pm,rng)
                        if variant=='A19':g=Gene(g.d,g.encoder,tuple(b if b[0] in ('mlp','attention') else ('mlp',b[1],0) for b in g.blocks),g.head,g.dropout,g.tau,g.lam)
                        if g.key() not in seen:break
                    else:continue
                    seen.add(g.key()); r=eval_gene(g,'low','offspring')
                    if r:group.append(r)
                spent=elapsed()-t0; gain=max(0,hv(ref+[r['f'] for r in group])-base); actual.append(gain if variant=='A9' else gain/(spent+1e-9)); offspring.extend(group)
            reward=.7*reward+.3*np.array(actual); good=(reward>reward.mean())&(reward>0)
            if good.any() and variant!='A16':probs=.9*probs+.1*good/good.sum()
            pop=survivors(pop+offspring,args.population)
            for r in promote(offspring,archive(),cal,variant):eval_gene(r['gene'],'full','promotion')
            H=hv([r['f'] for r in archive()]); progress=(H-previous)/max(previous,1e-8); stagnation=stagnation+1 if H-previous<=1e-4 else 0; previous=H; write(args.out/'generations.jsonl',{'generation':gen,'hv':H,'elapsed':elapsed(),'pc':pc,'pm':pm,'probs':probs,'slots':slots})
    eligible=[r for r in full if r['completed']<=args.budget]
    if not eligible:write(args.out/'summary.jsonl',{'status':'no_completed_architecture'});return
    selected=min(eligible,key=lambda r:(np.dot(r['f'],[.7,.15,.15]),r['latency'],r['gene'].key()));write(args.out/'selection.jsonl',selected); t=time.perf_counter(); model=fit(selected['gene'],ctx,True,stable(f'{args.seed}:retrain')%2**31,variant); retrain=time.perf_counter()-t; torch.save({'gene':selected['gene'].__dict__,'state_dict':model.state_dict()},args.out/'model.pt'); t=time.perf_counter(); test=measure(model,ctx,'test',args.seed,variant,True); write(args.out/'summary.jsonl',{'status':'ok','seed':args.seed,'variant':variant,'selected':selected,'test':test,'hv':hv([r['f'] for r in eligible]),'retrain_seconds':retrain,'test_seconds':time.perf_counter()-t,'full_completed':len(eligible)})

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--kind',choices=['ml100k','ml1m','amazon'],required=True);p.add_argument('--out',required=True);p.add_argument('--metadata');p.add_argument('--fixed-gene',help='JSON genotype or one-line selection.jsonl from A0');p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=4);p.add_argument('--seed',type=int,default=17);p.add_argument('--budget',type=float,default=86400);p.add_argument('--population',type=int,default=40);p.add_argument('--generations',type=int,default=80);p.add_argument('--calibration',type=int,default=60);p.add_argument('--low-epochs',type=int,default=5);p.add_argument('--full-epochs',type=int,default=50);p.add_argument('--variant',choices=['A0','A1','A2','A3','A4','A5','A6','A7','A8','A9','A10','A11','A12','A13','A14','A15','A16','A17','A18','A19','A20','random_full'],default='A0');a=p.parse_args();assert a.population>=6 and a.calibration>=5 and a.budget>0;run(a)
if __name__=='__main__':main()
