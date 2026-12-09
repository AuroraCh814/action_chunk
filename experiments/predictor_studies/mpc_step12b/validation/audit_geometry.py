"""Generative covariance and near-radius controller checks, without tuning."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,numpy as np
from scipy.linalg import solve_discrete_lyapunov,block_diag
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=next(p for p in [ROOT.parent/'research_step12a/baseline/mpc_step11',ROOT.parent/'mpc_step11'] if p.exists())
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
core=mod('geom_core',BASE/'experiment/step11_core.py');ind=mod('geom_ind',BASE/'validation/independent_cost.py')
sg=mod('geom_stats',ROOT/'statistics/dependent_gaussian.py')

def generative_cov(config,left,right):
 """Map every observation/input to independent initial state and noise draws."""
 A,B,C,W,V=core.matrices(config);n=len(A)
 tmin=min(t for _,t in left+right);tmax=max(t for _,t in left+right);T=tmax-tmin+1
 P=solve_discrete_lyapunov(A,W+B@B.T)
 cov=block_diag(P,np.eye(T),np.kron(np.eye(T),W),V.item()*np.eye(T))
 def row(item):
  kind,t=item;d=t-tmin;r=np.zeros(len(cov))
  if kind=='u':r[n+d]=1;return r
  r[:n]=C@np.linalg.matrix_power(A,d)
  for j in range(d):
   power=np.linalg.matrix_power(A,d-j-1)
   r[n+j]=(C@power@B).item();r[n+T+j*n:n+T+(j+1)*n]=C@power
  r[n+T+T*n+d]=1
  return r
 return np.array([row(x) for x in left])@cov@np.array([row(x) for x in right]).T

def run():
 configs={c['name']:c for c in core.plants()};constants=json.loads((ROOT/'experiment/population_constants.json').read_text())
 rng=np.random.default_rng(2026102713);covchecks=[];radiuschecks=[]
 for key,c in constants.items():
  cfg=configs[c['plant']];p=c['p'];m=sg.build(cfg,p);items=m['items']
  for lag in [-1,0,1,m['base'],m['base']+7]:
   actual=generative_cov(cfg,items,[(s,t+lag) for s,t in items])
   formula=sg.raw_cov(cfg,items,lag)
   covchecks.append(dict(plant=c['plant'],p=p,lag=lag,error=float(np.max(abs(actual-formula)))))
  if c['gain_radius'] is None:continue
  F=np.array(c['population']['F']);L=np.array(c['L']);q=2*p-1
  for j in range(16):
   v=rng.normal(size=q);v*=.99*c['gain_radius']/np.linalg.norm(v)
   df=np.linalg.solve(L.T,v)
   Fh=F.copy();Fh[0]+=df
   a=ind.direct_penalty(cfg['A'],cfg['B'],cfg['C'],cfg['W'],cfg['V'],Fh,p,1)
   radiuschecks.append(dict(plant=c['plant'],p=p,direction=j,delta=float(np.linalg.norm(df@L)),
      radius=c['gain_radius'],stable=a['stable'],D=a.get('D'),B2=c['B2'],
      success=bool(a['stable'] and a['D']<c['B2'])))
 out=dict(covariance_checks=covchecks,radius_checks=radiuschecks,
  max_generative_covariance_error=max(x['error'] for x in covchecks),
  all_radius_checks_passed=all(x['success'] for x in radiuschecks),
  minimum_radius_check_cost_margin=min(x['B2']-x['D'] for x in radiuschecks if x['stable']),
  protocol='Additional check fixed before evaluating: seed2026102713,16 isotropic metric directions per positive-radius case,0.99 times proved radius; no claim beyond radius.')
 (HERE/'geometry_checks.json').write_text(json.dumps(out,indent=2))
 print({k:v for k,v in out.items() if k not in ['covariance_checks','radius_checks']})

if __name__=='__main__':run()
