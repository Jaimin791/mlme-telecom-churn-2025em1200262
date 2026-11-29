"""PSI arithmetic invariants. Jaimin Ashokkumar Purohit, 2025EM1200262."""
import numpy as np,pandas as pd
from src.monitor import proportions,psi_scores

def test_identical_distribution_zero_psi():
    frame=pd.DataFrame({'x':[0.,1.,2.,3.],'category':['a','a','b','b']})
    reference={'x':{'kind':'numeric','cutpoints':[1.,2.]},'category':{'kind':'categorical','categories':['a','b']}}
    p=proportions(frame,reference)
    for name in reference:reference[name]['reference_proportions']=p[name].tolist()
    assert all(abs(v)<1e-12 for v in psi_scores(frame,reference).values())
    shifted=pd.DataFrame({'x':[999.,999.,None,999.],'category':['new','new',None,'new']})
    assert all(np.isfinite(v) and v>0 for v in psi_scores(shifted,reference).values())
