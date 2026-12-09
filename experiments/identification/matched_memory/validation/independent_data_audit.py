"""Expanded explicit-trajectory and QR-fit audit on24prespecified replicates."""
import json,time,hashlib
import numpy as np
from independent_learned_audit import ROOT,EXP,BUDGETS,step11_core,independent_trajectory,independent_realize

def main():
 start=time.time();checks=[];plants=step11_core.plants()
 for ci,plant in enumerate(plants):
  for rep in (0,199):
   path=EXP/'replicates'/f'c{ci:02d}_r{rep:03d}.json';record=json.loads(path.read_text());arrays=np.load(path.with_suffix('.npz'))
   y,u,x0,w,v=independent_trajectory(plant,ci,rep)
   perr=float(np.max(abs(y[:256]-arrays['prefix_outputs'])))
   assert perr<1e-10
   assert np.array_equal(u[:256],arrays['prefix_inputs'])
   assert np.array_equal(x0,arrays['initial_state'])
   assert np.array_equal(w[:256],arrays['first_process'])
   assert np.array_equal(v[:256],arrays['first_measurement'])
   assert hashlib.sha256(u.tobytes()).hexdigest()==record['metadata']['input_sha256']
   for bi,budget in enumerate(BUDGETS):
    T=budget+13;t=np.arange(20,T)
    X=np.column_stack([y[t-j] for j in range(1,21)]+[u[t-j] for j in range(1,21)]);Y=y[t]
    allmat=np.c_[X,Y];S=allmat.T@allmat/len(t);saved=arrays['arx_mean_scatter'][bi]
    serr=float(np.max(abs(S-saved))/max(1.,float(np.max(abs(S)))))
    assert serr<1e-11
    theta=np.linalg.lstsq(X,Y,rcond=None)[0];own=independent_realize(theta)
    model={k:arrays['model_'+k][bi] for k in ('A','B','C','K')};merr=0.
    for k in range(10):
     a=own['C']@np.linalg.matrix_power(own['A'],k)@np.hstack((own['B'],own['K']))
     b=model['C']@np.linalg.matrix_power(model['A'],k)@np.hstack((model['B'],model['K']))
     merr=max(merr,float(np.max(abs(a-b))))
    assert merr<1e-7
    berr=0.;cerr=0.
    for p in (1,4):
     tt=np.arange(p-1,budget+3)
     Xb=np.column_stack([y[tt+j] for j in range(-p+1,1)]+[u[tt+j] for j in range(-p+1,0)]+[u[tt+j] for j in range(10)])
     Yb=np.column_stack([y[tt+j] for j in range(1,11)])
     G=np.linalg.lstsq(Xb,Yb,rcond=None)[0].T
     berr=max(berr,float(np.max(abs(G-arrays[f'bridge_G_p{p}'][bi]))))
     assert berr<1e-8
     Z,U=G[:,:2*p-1],G[:,2*p-1:]
     F=-np.linalg.solve(np.eye(10)+U.T@U,U.T@Z)
     for h in (1,2):
      ev=step11_core.stationary(plant,F,p,h,mechanism=False)
      saved_ev=record['rows'][bi]['controllers'][f'bridge_p{p}_h{h}']
      assert ev['stable']==saved_ev['stable']
      if ev['stable']:
       err=abs(ev['J']-saved_ev['J'])/max(1.,abs(ev['J']));cerr=max(cerr,err)
       assert err<1e-8
    checks.append(dict(case_index=ci,rep=rep,B=budget,prefix_y_max_error=perr,arx_scatter_relative_error=serr,QR_realization_markov_max_error=merr,bridge_QR_fit_max_error=berr,bridge_cost_max_relative_error=cerr))
   arrays.close()
 result=dict(status='passed',elapsed_seconds=time.time()-start,trajectories=24,budget_fit_checks=len(checks),bridge_cost_checks=4*len(checks),
  max_prefix_y_error=max(c['prefix_y_max_error'] for c in checks),max_ARX_scatter_relative_error=max(c['arx_scatter_relative_error'] for c in checks),
  max_QR_realization_markov_error=max(c['QR_realization_markov_max_error'] for c in checks),max_bridge_QR_fit_error=max(c['bridge_QR_fit_max_error'] for c in checks),
  max_bridge_cost_relative_error=max(c['bridge_cost_max_relative_error'] for c in checks),checks=checks)
 (ROOT/'validation/independent_data_audit.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))
if __name__=='__main__':main()
