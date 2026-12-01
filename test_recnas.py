"""Unit / smoke tests only; generated data are never empirical evidence."""
import unittest, itertools, math, random, tempfile
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from recnas import *
class Tests(unittest.TestCase):
    def test_hv(self):
        self.assertAlmostEqual(hv([[.2,.3,.4]]),.8*.7*.6)
        a=[.2,.5,.4]; b=[.5,.2,.4]
        self.assertAlmostEqual(hv([a,b]),.8*.5*.6+.5*.8*.6-.5*.5*.6)
        self.assertEqual(hv([]),0.)
        self.assertAlmostEqual(hv([a,[.8,.8,.8]]),hv([a]))
    def test_grammar_and_empty_support(self):
        rng=random.Random(42)
        for _ in range(12):
            a,b=sample(rng),sample(rng); z=child(a,b,_%3,1,1,rng); m=Model(z,4,12,5)
            q=m(torch.tensor([0,1]),torch.tensor([[0,0,0,0,0],[1,2,3,0,0]]));self.assertEqual(q.shape,(2,z.d));self.assertTrue(torch.isfinite(q).all());q.sum().backward()
        for typ in ('mlp','dwc','attn','gcn'):
            a=Arch(16,'attn',((typ,'relu',1),),64,0.,3.,.1); model=Model(a,3,10,5);self.assertTrue(torch.isfinite(model(torch.tensor([0]),torch.zeros((1,5),dtype=torch.long))).all())
    def test_fuzzy(self):
        for h,g in itertools.product(np.linspace(-1,1,21),np.linspace(0,1,21)):
            pc,pm=fuzzy(h,g);self.assertTrue(.55-1e-12<=pc<=.9+1e-12);self.assertTrue(.02-1e-12<=pm<=.25+1e-12)
    def test_rerank(self):
        sig=np.eye(5);self.assertEqual(rerank([1,2,3],[3,2,1],sig,0,3),[1,2,3]);self.assertEqual(len(set(rerank([1,2,3],[3,2,1],sig,.5,3))),3)
    def test_end_to_end(self):
        # Toy interactions created exclusively for code validation.
        records=[]
        for u in range(60):
            for t in range(12):records.append((str(u),str((u+t)%17),5,t*100+u))
        data=split(pd.DataFrame(records,columns=['u','i','r','t']));train,qs,U,I,sig,counts,stats=data
        cold={x[3] for x in qs['val'] if not x[0]};cold2={x[3] for x in qs['test'] if not x[0]};self.assertTrue(cold and cold2);self.assertFalse(cold&cold2)
        args=SimpleNamespace(seed=17,device='cpu',history=5,low_epochs=1,full_epochs=1,fraction=.5,calibration=6,population=6,generations=1,promote=1,budget=120.,policy='adaptive',no_robust=False,no_diversity=False)
        result=search(data,args);self.assertIn('warm',result['test']);self.assertIn('cold0',result['test']);self.assertTrue(result['archive']);self.assertTrue(result['history']);self.assertTrue(result['evaluation_seconds']>=result['calibration_seconds']);json.dumps(result,allow_nan=False)
        for cohort,rows in result['per_user'].items():
            for x in rows:self.assertAlmostEqual(x['precision'],x['hr']/10)
if __name__=='__main__':
    torch.set_num_threads(2);unittest.main(verbosity=2)
