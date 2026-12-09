"""Controlled finite-error projection checks; no training data generated."""
from pathlib import Path
import importlib.util,json,os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np
import response_geometry as rg

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=ROOT/'baseline'
if not (BASE/'mpc_step12b').exists():BASE=ROOT.parent
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
st=load('step12b_stats_check_response',BASE/'mpc_step12b/statistics/dependent_gaussian.py')
pb=load('step12b_planner_check_response',BASE/'mpc_step12b/planner/planner_bounds.py')

def main():
 populations=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
 output=[];rng=np.random.default_rng(2026102814)
 for name,p in [('coupled_a0.85_v1',4),('coupled_a0.85_v10',5)]:
  pop=populations[f'{name}_p{p}'];config=next(c for c in st.core.plants() if c['name']==name)
  model=st.add_task_geometry(st.build(config,p),pb);c=model['planner_constants'];B=model['Rh'];q=model['q']
  geo=rg.old.row_geometry(c,B);weights=rg.response_weights(pop,c['W2'])
  ws={'forcing':weights['forcing'],'rank_one':rng.normal(size=(q,1)),'thin':rng.normal(size=(q,3)),
      'zero':np.zeros((q,2)),'impulse_first':weights['impulses'][0],'impulse_last':weights['impulses'][-1]}
  maps={k:rg.right_projection_geometry(c,B,W,geo) for k,W in ws.items()}
  rows=[];max_map=max_identity=0.;min_slack=1e100;maxresponse=0
  for rad in [1e-6,.001,.01,.03,.1,.3,1.]:
   for rep in range(12):
    T=rng.normal(size=model['G'].shape);T*=rad/np.linalg.norm(T,'fro')
    v=rg.old.projected_quantities(T,c,B)
    for label,W in ws.items():
     r=rg.realized_right(T,c,B,W,geo)
     for key in ['q','x','linear']:
      direct=(v[key]@W).ravel();mapped=maps[label]['maps'][key]@T.ravel()
      max_map=max(max_map,float(np.max(abs(direct-mapped))))
     max_identity=max(max_identity,r['identity_residual'])
     min_slack=min(min_slack,r['bound_slack'],r['remainder_slack'])
     assert r['bound_slack']>=-1e-10 and r['remainder_slack']>=-1e-10
     rows.append(dict(radius=rad,rep=rep,projection=label,**r))
    # Whole response bound, including the original analytic tail.
    full=rg.old.realized(T,c,B,matrix_norm='fro')
    force=rg.realized_right(T,c,B,weights['forcing'],geo)['bound']
    impulses=[rg.realized_right(T,c,B,W,geo)['bound'] for W in weights['impulses']]
    bounds=rg.response_bound(force,impulses,full['bound'],weights,pop)
    M=np.eye(len(v['s']))+v['s']+v['b'].T@v['b']
    error=-v['v']@np.linalg.solve(M,v['x']+v['b'].T@v['q'])
    forcing_actual=float(np.linalg.norm(error@weights['forcing']))
    eta_actual=sum(float(abs((error@W).item())) for W in weights['impulses'])+weights['tail_beta']*np.linalg.norm(error)
    maxresponse=max(maxresponse,forcing_actual-bounds['forcing_bound'],eta_actual-bounds['loop_bound'])
    assert forcing_actual<=bounds['forcing_bound']+1e-10
    assert eta_actual<=bounds['loop_bound']+1e-10
  (HERE/(name+'_projection_checks.json')).write_text(json.dumps(rows,indent=2))
  # Orthogonal covariance normalizations must preserve vector response norms.
  Lchol=np.asarray(pop['L']);Lsym=c['W2'];I=np.asarray(pop['impulse_z']).T
  chol=np.linalg.solve(Lchol,I);sym=np.linalg.solve(Lsym,I)
  whitenerror=float(np.max(abs(np.linalg.norm(chol,axis=0)-np.linalg.norm(sym,axis=0))))
  output.append(dict(plant=name,p=p,projection_checks=len(rows),whole_response_checks=84,
                     maximum_projection_map_error=max_map,maximum_identity_error=max_identity,
                     minimum_bound_slack=min_slack,maximum_response_bound_violation=maxresponse,
                     whitening_norm_difference=whitenerror,covariance_factor_audit=weights['covariance_factor_audit'],
                     impulse_terms=weights['impulse_count'],tail_beta=weights['tail_beta'],all_checks_passed=True))
 (HERE/'planner_checks.json').write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2))

if __name__=='__main__':main()
