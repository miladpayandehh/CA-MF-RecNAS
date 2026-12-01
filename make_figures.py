"""Generate twelve non-empirical scientific schematics (PNG, 600 dpi)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
OUT=Path(__file__).resolve().parents[1]/'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'mathtext.fontset':'stix'})
C={'data':'#e8f0f6','model':'#e4f3ee','search':'#fff1d9','test':'#eee9f7','neutral':'#f3f5f7'}; EDGE='#33485b'; INK='#172d3a'
def canvas(w=12,h=5):
    fig,ax=plt.subplots(figsize=(w,h)); ax.set_xlim(0,100);ax.set_ylim(0,100);ax.axis('off');return fig,ax
def box(ax,x,y,w,h,txt,kind='neutral',fs=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.45,rounding_size=1.3',linewidth=1.15,edgecolor=EDGE,facecolor=C[kind]));ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,color=INK,linespacing=1.3);return (x,y,w,h)
def at(b,side):
    x,y,w,h=b;return {'l':(x,y+h/2),'r':(x+w,y+h/2),'t':(x+w/2,y+h),'b':(x+w/2,y)}[side]
def arrow(ax,a,b,sa='r',sb='l',dash=False,rad=0):
    ax.add_patch(FancyArrowPatch(at(a,sa),at(b,sb),arrowstyle='-|>',mutation_scale=11,linewidth=1.2,color=EDGE,linestyle='--' if dash else '-',connectionstyle=f'arc3,rad={rad}',shrinkA=2,shrinkB=2))
def path(ax,pts,dash=False):
    ax.plot([p[0] for p in pts[:-1]],[p[1] for p in pts[:-1]],color=EDGE,lw=1.1,ls='--' if dash else '-'); ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=11,lw=1.1,color=EDGE,ls='--' if dash else '-'))
def label(ax,x,y,s): ax.text(x,y,s,ha='left',va='center',fontsize=10,weight='bold',color=EDGE)
def save(fig,i): fig.savefig(OUT/f'Fig{i}.png',dpi=600,bbox_inches='tight',pad_inches=.12,facecolor='white');plt.close(fig)
# 1: complete system overview with segregated feedback lanes.
f,a=canvas(13,7.4)
label(a,1,97,'A  Data boundary'); data=box(a,1,83,17,10,'Timestamped\npositive events','data'); split=box(a,22,83,17,10,'Temporal + user\ncohort split','data'); tr=box(a,43,83,16,10,'Training only\nitem signatures','data'); val=box(a,63,83,16,10,'Validation\nqueries','data'); test=box(a,83,83,16,10,'Locked test\nqueries','test');arrow(a,data,split);path(a,[at(split,'b'),(30.5,78),(51,78),at(tr,'b')]);path(a,[at(split,'b'),(30.5,76),(71,76),at(val,'b')]);path(a,[at(split,'t'),(30.5,95),(91,95),at(test,'t')]);
label(a,1,71,'B  Candidate search and evaluation'); pop=box(a,1,52,16,13,'Low-fidelity\npopulation','search'); op=box(a,21,52,17,13,'3 crossover families\n+ typed mutation','search'); model=box(a,42,52,17,13,'Typed recommender\nsupport gate + blocks','model'); low=box(a,63,52,16,13,'Low-fidelity\nvalidation utility','model'); promo=box(a,83,52,16,13,'Residual HV / cost\npromotion','search');
for x,y in zip([pop,op,model,low],[op,model,low,promo]):arrow(a,x,y)
arrow(a,tr,model,'b','t');arrow(a,val,low,'b','t');
credit=box(a,1,30,16,12,'Frozen-reference\noperator reward','search'); fuzzy=box(a,21,30,17,12,'Fuzzy controller\nprogress + diversity','search'); cal=box(a,42,30,17,12,'Paired calibration\nridge + residuals','search'); full=box(a,63,30,16,12,'Full training\nvalidation only','model'); arch=box(a,83,30,16,12,'Full-fidelity\nPareto archive','search');
path(a,[at(low,'b'),(71,47),(9,47),at(credit,'t')],True);arrow(a,credit,pop,'t','b',True);arrow(a,fuzzy,op,'t','b',True);path(a,[at(cal,'t'),(50.5,45),(91,45),at(promo,'b')],True);path(a,[at(promo,'b'),(91,44),(71,44),at(full,'t')]);arrow(a,full,arch);path(a,[at(arch,'b'),(91,25),(29.5,25),at(fuzzy,'b')],True)
label(a,1,18,'C  Locked assessment'); dec=box(a,43,3,16,11,'Fixed validation\ndecision rule','search'); retr=box(a,63,3,16,11,'Retrain selected\narchitecture','model'); ev=box(a,83,3,16,11,'Test ranking +\nresource metrics','test');path(a,[at(arch,'b'),(91,20),(51,20),at(dec,'t')]);arrow(a,dec,retr);arrow(a,retr,ev);path(a,[at(test,'r'),(99.5,88),(99.5,8.5),at(ev,'r')]);save(f,1)
# 2: identity/support gate and tensor flow
f,a=canvas(11,5);u=box(a,2,70,22,16,'Known user ID\n$a_u e_u$','data');pr=box(a,2,43,22,16,'Learned prior\n$b$','model');hist=box(a,2,12,22,19,'Ordered support\n$i_1,\\ldots,i_n$','data');gate=box(a,30,62,24,20,'Shrinkage gate\n$g=n/(n+\\tau)$\n$ b_u=a_u g e_u+(1-a_u g)b$','model',9);enc=box(a,30,15,24,25,'Item embeddings\nmean / product / concat\n/ attention','model');ctx=box(a,61,53,17,19,'Center token\n$c$','model');tok=box(a,61,16,17,19,'Positioned\nitem tokens','model');out=box(a,83,33,15,27,'Masked state\n$(T+1)\\times d$','search');arrow(a,u,gate);arrow(a,pr,gate,'r','l');arrow(a,hist,enc);arrow(a,gate,ctx);arrow(a,enc,ctx,'r','l');arrow(a,enc,tok);arrow(a,ctx,out);arrow(a,tok,out);save(f,2)
# 3: four parallel block types
f,a=canvas(12,5.3);inp=box(a,1,37,18,24,'Token state $X$\nMask $M$','data');b=[]
for y,txt in [(76,'Multi-head attention\nmasked keys'),(54,'Depthwise + pointwise\nodd kernel'),(32,'Local star graph\ncenter / leaf messages'),(10,'Tokenwise affine\n$d$ to $d$')]:b.append(box(a,29,y,25,16,txt,'model'))
merge=box(a,64,36,19,26,'Activation\nResidual + LN\nMask output','search');out=box(a,88,36,11,26,'Next\nstate\n$X^+$','data');
for z in b:arrow(a,inp,z);arrow(a,z,merge)
arrow(a,merge,out);save(f,3)
# 4: loss flow
f,a=canvas(11,5);src=box(a,2,38,17,24,'Prefix / target\nnegative item','data');orig=box(a,25,68,18,18,'Original view','model');mask=box(a,25,14,18,23,'Mask ID + tokens\nprobability 0.5','model');m1=box(a,50,68,18,18,'Shared encoder\n$q$','model');m2=box(a,50,14,18,23,'Shared encoder\n$q\\prime$','model');l1=box(a,76,68,22,18,'BPR original','search');l2=box(a,76,14,22,23,'0.5 BPR masked','search');cons=box(a,50,42,22,15,'0.1 consistency\nstop gradient on $q$','search',9)
for x,y in [(src,orig),(src,mask),(orig,m1),(mask,m2),(m1,l1),(m2,l2)]:arrow(a,x,y)
arrow(a,m1,cons,'b','t',True);arrow(a,m2,cons,'t','b');save(f,4)
# 5: catalog ranking
f,a=canvas(12,4.8);q=box(a,1,55,15,21,'Query\nvector $q$','model'); chunks=box(a,22,55,20,21,'Exact chunk scores\nexclude seen items','model'); shortlist=box(a,48,55,17,21,'Global top 100\nnormalized scores','data'); rr=box(a,71,55,16,21,'Greedy MMR\n$\\lambda$ gene','search');out=box(a,91,55,8,21,'Top $K$','test',9); sig=box(a,48,12,21,20,'Train-only signed\nitem signatures','data');maxr=box(a,73,12,22,20,'Incremental maximum\nredundancy','search');
for x,y in [(q,chunks),(chunks,shortlist),(shortlist,rr),(rr,out),(sig,maxr)]:arrow(a,x,y)
arrow(a,maxr,rr,'t','b');save(f,5)
# 6: objective components
f,a=canvas(12,5);inputs=[]
for y,txt in [(75,'Warm NDCG\n0.50'),(51,'Cold NDCG\n0.25'),(27,'Masked NDCG\n0.25')]:inputs.append(box(a,1,y,18,17,txt,'data'))
Q=box(a,26,51,17,20,'Ranking quality\n$Q$','model');D=box(a,26,10,17,18,'Warm ILD\n$D_w$','data');U=box(a,50,51,21,20,'Utility\n$0.9Q+0.1D_w$','search');P=box(a,50,28,21,15,'$P/(P+10^6)$','model');L=box(a,50,6,21,15,'$\\ell/(\\ell+10)$','model');F=box(a,80,26,19,39,'Minimize\n$(1-U, f_P, f_\\ell)$\nReference $(1,1,1)$','search');
for x in inputs:arrow(a,x,Q)
arrow(a,Q,U);arrow(a,D,U);[arrow(a,x,F) for x in (U,P,L)];save(f,6)
# 7 promotion
f,a=canvas(12,5.3);pair=box(a,1,69,19,20,'Paired calibration\nlow + full','data');fit=box(a,27,74,19,17,'60% fit\nstandardized ridge','model');res=box(a,27,45,19,17,'40% residuals\nheld out','data');low=box(a,1,18,19,20,'New candidate\nlow observation','data');pred=box(a,53,69,19,20,'Predicted full vector\nand log cost','model');draw=box(a,53,36,19,21,'Joint residual\nscenarios','search');hv=box(a,79,37,20,21,'Empirical HV gain\n10th percentile','search');score=box(a,79,7,20,18,'Gain / cost\nrank and promote','search');
for x,y in [(pair,fit),(pair,res),(fit,pred),(res,draw),(draw,hv)]:arrow(a,x,y)
path(a,[at(low,'r'),(23,28),(23,34),(49,34),(49,79),at(pred,'l')]);arrow(a,pred,draw,'b','t');arrow(a,hv,score,'b','t');save(f,7)
# 8 exact membership curves and rule heatmaps
f,axs=plt.subplots(2,2,figsize=(10,6),layout='constrained');
for ax,centers,xlabel in [(axs[0,0],(0,.05,.15),'Relative hypervolume progress'),(axs[0,1],(.1,.4,.7),'Normalized genotype diversity')]:
 l,m,r=centers;x=np.linspace(l-(r-l)*.15,r+(r-l)*.15,300);lo=np.clip((m-x)/(m-l),0,1);hi=np.clip((x-m)/(r-m),0,1)
 for y,n,c in [(lo,'Low','#24618f'),(1-lo-hi,'Medium','#21806e'),(hi,'High','#b47622')]:ax.plot(x,y,label=n,color=c,lw=2)
 ax.set(xlabel=xlabel,ylabel='Membership',ylim=(-.04,1.06));ax.legend(frameon=False,fontsize=8,loc='upper center')
for ax,arr,t in [(axs[1,0],np.array([[.9,.9,.7],[.9,.7,.7],[.7,.7,.55]]),'Crossover rate'),(axs[1,1],np.array([[.25,.1,.1],[.1,.1,.02],[.1,.02,.02]]),'Mutation rate')]:
 ax.imshow(arr,cmap='GnBu',vmin=0,vmax=arr.max()*1.35);ax.set_xticks(range(3),['Low','Medium','High']);ax.set_yticks(range(3),['Low','Medium','High']);ax.set_xlabel('Diversity');ax.set_ylabel('Progress');ax.set_title(t,fontsize=10)
 for i in range(3):
  for j in range(3):ax.text(j,i,f'{arr[i,j]:.2f}',ha='center',va='center',color='#172d3a',weight='bold')
save(f,8)
# 9 operator groups
f,a=canvas(12,5.1);alloc=box(a,1,40,18,23,'Slot allocation\n2 each + multinomial','search');groups=[]
for y,t in [(75,'Field mixing'),(43,'Block splice'),(11,'Scalar transfer')]:groups.append(box(a,25,y,19,16,t+'\n+ mutation','model'))
ref=box(a,49,75,22,16,'Frozen low-fidelity\nreference front','data');gain=box(a,49,42,22,21,'Group HV gain\n/ evaluation cost','search');ema=box(a,49,11,22,16,'Reward EMA','search');update=box(a,78,42,20,21,'Probability update\nreward / inaction','search');
for g in groups:arrow(a,alloc,g);arrow(a,g,gain)
arrow(a,ref,gain,'b','t');arrow(a,gain,ema,'b','t');arrow(a,ema,update);path(a,[at(update,'b'),(88,4),(10,4),at(alloc,'b')],True);save(f,9)
# 10 cost boundaries
f,a=canvas(12,4.4);stages=[]
for x,w,t,k in [(2,20,'Paired calibration\n$C_{cal}$','data'),(27,20,'Offspring low/full\n$C_{search}$','search'),(52,20,'Final retraining\n$C_{train}$','model'),(77,20,'Locked evaluation\n$C_{test}$','test')]:stages.append(box(a,x,50,w,25,t,k))
for x,y in zip(stages,stages[1:]):arrow(a,x,y)
a.plot([2,2,47,47],[43,37,37,43],color=EDGE,lw=1.2);a.text(24.5,29,'Soft candidate-evaluation budget',ha='center',color=INK,weight='bold');a.plot([2,2,97,97],[22,16,16,22],color=EDGE,lw=1.2);a.text(49.5,8,'End-to-end wall time also includes controller and I/O overhead',ha='center',color=INK);save(f,10)
# 11 chronological cohorts, schematic only
f,a=canvas(12,5);label(a,2,93,'User cohorts');label(a,27,93,'Before $t_0$');label(a,52,93,'$[t_0,t_1)$');label(a,78,93,'After $t_1$');
for y,name,cells in [(69,'Warm',['Training edges','Validation query','Test query']),(43,'Cold validation',['Excluded from train','Support / target','Not evaluated']),(17,'Cold test',['Excluded from train','No model fitting','Support / target'])]:
 a.text(2,y+9,name,va='center',fontsize=11,weight='bold',color=INK)
 for x,txt,k in zip([25,50,75],cells,['data','model','test']):box(a,x,y,23,18,txt,k if 'Excluded' not in txt else 'neutral',9)
for x in [49,74]:a.plot([x,x],[12,89],ls='--',lw=1,color=EDGE)
a.text(25,5,'Support events strictly precede targets; item catalog and signatures remain training-only.',fontsize=10,color=INK);save(f,11)
# 12 evidence map
f,a=canvas(12,5);s=box(a,1,38,18,24,'10 matched seeds\nper dataset','data');val=box(a,25,38,20,24,'Validation-selected\narchitecture','model');t=box(a,51,38,19,24,'Locked queries\nwarm / cold / masked','test');outs=[]
for y,txt in [(76,'Per-user ranks\nNDCG / HR / MRR'),(52,'List statistics\nILD / coverage / novelty'),(28,'Resource logs\nparams / latency / cost'),(4,'Archive trajectory\nHV / operator allocation')]:outs.append(box(a,77,y,22,17,txt,'search',9))
arrow(a,s,val);arrow(a,val,t)
for o in outs[:3]:arrow(a,t,o)
path(a,[at(val,'b'),(35,13),(77,13),at(outs[3],'l')]);save(f,12)
