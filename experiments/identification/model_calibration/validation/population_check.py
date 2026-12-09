"""Population and coordinate checks; not used to select learned gains."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'matched_memory'/'theory'));sys.path.insert(0,str(ROOT/'analysis'))
from controller import oracle_model,planner
from model_calibration import select_gain,model_cost,model_terms,objective_polynomials
s=1359/160
plant=dict(A=np.array([[0.,np.sqrt(s)],[0.,.75]]),B=np.array([[0.],[1.]]),
           C=np.array([[1.,0.]]),W=np.diag([.5,1.]),V=np.array([[.5]]))
m=oracle_model(plant);A,B,C,K=(m[x] for x in ['A','B','C','K'])
k0=float((planner(A,B,C,H=10)[0]@K).item());r=select_gain(A,B,C,K,k0)
assert r['status']=='selected' and abs(r['k']-(-.10064995778464572))<1e-12
assert abs(10*r['J_model_unit']-15.29724686545655)<1e-12
T=np.array([[1.,.2],[.1,1.3]]);Ti=np.linalg.inv(T)
rr=select_gain(T@A@Ti,T@B,C@Ti,T@K,k0)
assert abs(rr['k']-r['k'])<1e-12
n,d=objective_polynomials(model_terms(A,B,C,K));err=[]
for k in [-.2,-.15,-.1,-.05,0.]:
    j=model_cost(A,B,C,K,k)['J'];err.append(abs(j-float(n(k)/d(k))))
assert max(err)<1e-10
out={'all_checks_passed':True,'population_optimal_k':r['k'],'alpha':r['alpha'],
     'population_cost_sigma2_10':10*r['J_model_unit'],
     'coordinate_gain_error':abs(rr['k']-r['k']),'max_cost_formula_error':max(err),
     'scope':'Auditor-only deterministic checks; no population input to learned calibration.'}
(ROOT/'validation/population_check_results.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
