"""Independent reconstruction of selected full predictors and stationary evaluations."""
from pathlib import Path
import json
import numpy as np
from population_check import model,static,chunk,mem
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent.parent/'inputs'
f=np.load(SOURCE/'selected_fits.npz')
records=json.loads((SOURCE/'archived_controller_results.json').read_text())
rows={(r['plant_index'],r['replicate'],r['N']):r for r in records}
max_planner=0.; max_cost=0.; max_rho=0.; selected=[]
for i in np.flatnonzero(np.isin(f['plant_index'],[1,3])&(f['N']==65536)):
 pi=int(f['plant_index'][i]); rep=int(f['replicate_index'][i]); e=0. if pi==1 else 1/3
 A,B,C,_,_=model(e)
 for kind,d in [('current',1),('memory',3)]:
  G=f['G_'+kind][i]; Gz=G[:,:d];Gu=G[:,d:]
  F=-np.linalg.solve(np.eye(10)+Gu.T@Gu,Gu.T@Gz)
  max_planner=max(max_planner,float(np.max(abs(F-f['F_'+kind][i]))))
 fc=f['F_current'][i,:,0];fm=f['F_memory'][i,0]
 values={'original':static(A,B,C,fc[0]),'chunk':chunk(A,B,C,*fc[:2]),'half':static(A,B,C,fc[0]/2),'memory':mem(A,B,C,fm)}
 rr=rows[pi,rep,65536]
 max_cost=max(max_cost,max(abs(v-rr['J_'+name]) for name,v in values.items()))
 assert all(rr['stable_'+name] and not rr['unresolved_'+name] for name in values)
 max_rho=max(max_rho,max(rr['rho_'+name] for name in values))
 selected.append((pi,rep))
assert len(selected)==400 and len(set(selected))==400
assert max_planner<1e-12 and max_cost<1e-9
out={'selected_fits':400,'independent_training_trajectories':400,'plant_indices':[1,3],'training_transitions':65536,'full_planners_checked':800,'stationary_costs_checked':1600,'max_planner_abs_error':max_planner,'max_stationary_cost_abs_error':max_cost,'all_required_controllers_stable':True,'max_recorded_rho':max_rho,'status':'PASS','note':'rho_chunk is a two-step block radius, not one-step rate. This audit does not refit original raw training data.'}
(ROOT/'archived_fits_audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
