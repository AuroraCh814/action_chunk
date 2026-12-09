"""Independent physical and algebraic audit of all Step12B learned fits."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,importlib.util,hashlib,numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=next(p for p in [ROOT.parent/'research_step12a/baseline/mpc_step11',ROOT.parent/'mpc_step11'] if p.exists())
def mod(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
core=mod('learned_audit_core',BASE/'experiment/step11_core.py')
ind=mod('learned_independent',BASE/'validation/independent_cost.py')

def plan(G,p):
 q=2*p-1;Z,U=G[:,:q],G[:,q:]
 return np.linalg.lstsq(np.vstack((U,np.eye(10))),np.vstack((-Z,np.zeros((10,q)))),rcond=None)[0]

def run():
 rows=[json.loads(s) for s in (ROOT/'experiment/fitting_diagnostics.jsonl').read_text().splitlines()]
 constants=json.loads((ROOT/'experiment/population_constants.json').read_text())
 z=np.load(BASE/'experiment/step11_fits_statistics.npz');gp,fp=z['G_repair'],z['F_repair']
 s=np.load(ROOT/'experiment/supplemental_fits.npz');gs={4:s['G4'],5:s['G5']};fs={4:s['F4'],5:s['F5']};sc=s['scatter']
 cfg={c['name']:c for c in core.plants()};oracles={name:ind.kalman_lqr(**{k:v for k,v in c.items() if k in ('A','B','C','W','V')}) for name,c in cfg.items()}
 def fit(r):
  i=r['source_index'];return (gp[i],fp[i]) if r['scope']=='primary_saved_p4' else (gs[r['p']][i],fs[r['p']][i])
 out=[];fail=[];maxf=maxj=maxjr=maxdelta=maxrho=0.;boundslack=[]
 for j,r in enumerate(rows):
  G,F=fit(r);c=cfg[r['plant']];p=r['p'];P=plan(G,p)
  er=float(np.max(abs(P-F)));maxf=max(maxf,er)
  k=constants[r['plant']+'_p'+str(p)];L=np.array(k['L']);f0=np.array(k['population']['F'])
  dg=float(np.linalg.norm((P[0]-f0[0])@L));maxdelta=max(maxdelta,abs(dg-r['delta_gain']))
  a=ind.cost(c['A'],c['B'],c['C'],c['W'],c['V'],F,p,1)
  maxrho=max(maxrho,abs(a['rho']-r['actual']['rho']))
  if a['stable'] != r['actual']['stable']:fail.append(dict(row=j,kind='stability_disagreement'))
  jr=None;D=None
  if a['stable']:
   jr=abs(a['cost']-r['actual']['J']);maxj=max(maxj,jr);maxjr=max(maxjr,jr/max(1,abs(a['cost'])))
   D=a['cost']-oracles[r['plant']][-1]
   for mode in ['directional','uniform_gain','full_predictor']:
    bound=r[mode+'_cost_bound'];stable_key='uniform_stability' if mode=='uniform_gain' else mode+'_stability'
    if bound is not None:
     slack=bound-D;boundslack.append((slack,j,mode))
     if slack < -1e-9*max(1,abs(bound),abs(D)):fail.append(dict(row=j,kind='bound_violation',mode=mode,slack=slack))
    if r[mode+'_certificate'] and not D<k['B2']:fail.append(dict(row=j,kind='certificate_violation',mode=mode,D=D))
  for mode in ['directional','uniform','full_predictor']:
   if r[mode+'_stability'] and not a['stable']:fail.append(dict(row=j,kind='stability_certificate_failure',mode=mode))
  if er>1e-10 or abs(dg-r['delta_gain'])>1e-10:fail.append(dict(row=j,kind='planner_mismatch',error=er))
  out.append(dict(row=j,stable=a['stable'],independent_cost=a['cost'],independent_D=D,planner_error=er,cost_error=jr))
  if (j+1)%2000==0:print('Audited',j+1,flush=True)
 # Reconstruct each supplemental regression directly from the retained scatter.
 scatter_error=0.
 for i in range(len(sc)):
  for p in (4,5):
   hi=[1,2,3,4,6,7,8] if p==4 else list(range(9));ii=hi+list(range(9,19));jj=list(range(19,29))
   g=np.linalg.lstsq(sc[i][np.ix_(ii,ii)],sc[i][np.ix_(ii,jj)],rcond=None)[0].T
   scatter_error=max(scatter_error,float(np.max(abs(g-gs[p][i]))))
 # Recreate representative unchanged raw trajectories and eligible endpoints.
 ci=next(i for i,c in enumerate(core.plants()) if c['name']=='coupled_a0.85_v10');c=core.plants()[ci];raw_checks=[]
 for rep in [0,73,199]:
  y,u=core.trajectory(c,ci,rep)
  for ni,N in enumerate(core.NS):
   t=np.arange(4,N+3)
   a=np.column_stack([y[t+k] for k in range(-4,1)]+[u[t+k] for k in range(-4,0)]+[u[t+k] for k in range(10)]+[y[t+k] for k in range(1,11)])
   err=float(np.max(abs(a.T@a-sc[rep*4+ni])))
   raw_checks.append(dict(rep=rep,N=N,windows=len(t),scatter_error=err))
 # Select highprecision checks by certificate margin, before examining HP results.
 selected=set()
 for scope,name in [('primary_saved_p4','coupled_a0.85_v1'),('primary_saved_p4','coupled_a0.85_v10'),('supplement_matched_p5','coupled_a0.85_v10')]:
  ids=[i for i,r in enumerate(rows) if r['scope']==scope and r['plant']==name and r['directional_cost_bound'] is not None]
  for ispositive in [True,False]:
   eligible=[i for i in ids if (constants[rows[i]['plant']+'_p'+str(rows[i]['p'])]['B2']-rows[i]['directional_cost_bound']>0)==ispositive]
   if eligible:selected.add(min(eligible,key=lambda i:abs(constants[rows[i]['plant']+'_p'+str(rows[i]['p'])]['B2']-rows[i]['directional_cost_bound'])))
 selected.add(min(boundslack)[1]);hp=[]
 for i in sorted(selected):
  r=rows[i];_,F=fit(r);c=cfg[r['plant']]
  jvalue,jtext=ind.high_precision_cost(c['A'],c['B'],c['C'],c['W'],c['V'],F,r['p'],1,80)
  hp.append(dict(row=i,plant=r['plant'],p=r['p'],N=r['N'],rep=r['rep'],scope=r['scope'],cost_80digits=jtext,
      difference_from_independent_float=abs(jvalue-out[i]['independent_cost']),
      difference_from_primary_float=abs(jvalue-r['actual']['J']),
      directional_bound=r['directional_cost_bound'],B2=constants[r['plant']+'_p'+str(r['p'])]['B2']))
  print('Highprecision',i,r['plant'],r['p'],flush=True)
 summary=dict(rows=len(rows),failures=fail,stable_count=sum(r['stable'] for r in out),
   max_planner_augmented_least_squares_error=maxf,max_gain_error_reconstruction=maxdelta,
   max_cost_absolute_error=maxj,max_cost_relative_error=maxjr,max_radius_discrepancy=maxrho,
   minimum_independent_cost_bound_slack=min(boundslack),supplemental_scatter_regression_error=scatter_error,
   raw_trajectory_checks=raw_checks,high_precision_checks=hp,
   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (HERE/'learned_independent_rows.json').write_text(json.dumps(out,separators=(',',':')))
 (HERE/'learned_checks.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary,indent=2))

if __name__=='__main__':run()
