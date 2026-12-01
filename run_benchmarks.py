"""Execute the planned core benchmark. Existing result files are not overwritten."""
import argparse,pathlib,subprocess,sys
p=argparse.ArgumentParser();p.add_argument('--ml100k',required=True);p.add_argument('--ml1m',required=True);p.add_argument('--amazon',required=True);p.add_argument('--out',default='runs');p.add_argument('--device',default='cuda');p.add_argument('--budget',default='86400');p.add_argument('--seed-start',type=int,default=17);p.add_argument('--seed-count',type=int,default=10);args=p.parse_args()
variants={'adaptive':[],'fixed':['--policy','fixed'],'random':['--policy','random'],'no_robust':['--no-robust'],'no_diversity':['--no-diversity'],'fixed_rates':['--fixed-rates'],'uniform_credit':['--uniform-credit'],'cost_blind':['--cost-blind-credit'],'utility_promotion':['--utility-promotion']}
for kind,path in [('ml100k',args.ml100k),('ml1m',args.ml1m),('amazon',args.amazon)]:
    if not pathlib.Path(path).is_file():raise FileNotFoundError(path)
    for name,flags in variants.items():
        for seed in range(args.seed_start,args.seed_start+args.seed_count):
            out=pathlib.Path(args.out)/kind/name/f'{seed}.json';out.parent.mkdir(parents=True,exist_ok=True)
            if out.exists():continue
            subprocess.run([sys.executable,str(pathlib.Path(__file__).with_name('recnas.py')),'--data',path,'--kind',kind,'--device',args.device,'--seed',str(seed),'--budget',args.budget,'--out',str(out),*flags],check=True)
