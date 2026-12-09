"""Evaluate the complete Step12F condition in the two prescribed cases."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import importlib.util
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('signed_cost_statistics',HERE/'signed_cost_confidence.py')
sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
BASE=sc.BASE

def default(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def write_manifest():
    paths=[HERE/'signed_cost_confidence.py',Path(__file__),
        HERE.parent/'control/signed_cost_bound.py',
        BASE/'mpc_step12d/statistics/response_confidence.py',
        BASE/'mpc_step12d/planner/response_geometry.py',
        BASE/'mpc_step12c/statistics/projected_confidence.py',
        BASE/'mpc_step12c/planner/row_geometry.py',
        BASE/'mpc_step12b/statistics/dependent_gaussian.py',
        BASE/'mpc_step12b/experiment/population_constants.json',
        BASE/'mpc_step12d/statistics/response_confidence_results.json']
    optional=[HERE/'step12f_statistics.tex',HERE/'protocol.json']
    paths += [p for p in optional if p.exists()]
    (HERE/'source_manifest.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2))

def main():
    populations=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
    configs={x['name']:x for x in sc.st.core.plants()}
    old=json.loads((BASE/'mpc_step12d/statistics/response_confidence_results.json').read_text())
    prior={(x['plant'],x['p']):x for x in old}
    results=[]
    for plant,p,oldN in [('coupled_a0.85_v1',4,380000),('coupled_a0.85_v10',5,1620000)]:
        pop=populations[f'{plant}_p{p}']
        model=sc.build(configs[plant],p,pop)
        cg=model['cost_geometry']
        print(plant,p,'selectors',model['union_count'],'sigma_w',cg['sigma_w'],flush=True)
        candidate=sc.sufficient_candidate(model)
        old_candidate=sc.sufficient_candidate(model,old_response=True)
        if candidate['N'] is None:raise RuntimeError('No sufficient count found within recorded cap.')
        checked=10000*math.ceil(candidate['N']/10000)
        primary=sc.confidence(model,checked,details=True)
        assert primary['certified']
        Ns=sorted(set([n-(p==5) for n in [64,256,1024,8192]]+[oldN,checked,candidate['N']]))
        checks=[sc.confidence(model,N,details=False) for N in Ns]
        result=dict(plant=plant,p=p,H=10,delta=.05,
            original_step12d_checked_count=oldN,
            checked_sufficient_window_count=checked,candidate=candidate,
            old_response_on_expanded_event_candidate=old_candidate,
            improvement_factor=oldN/checked,
            previous_union_count=model['step12d_union_count'],new_union_count=model['union_count'],
            confidence_at_checked_count=primary,checks=checks,
            constants={k:cg[k] for k in ('sigma_w','chi','chi_adjoint','chi_response','chi_source','kappa','D0','certified_margin')},
            action_gradient=cg['action_gradient'],W_cost=cg['W_cost'],J_cost=cg['J_cost'],
            interpretation='Known-population, fixed-N, per-case95% complete upper bound. Checked counts are theorem evaluations, not new training runs or necessary/minimal sample counts. All old response maps and new cost maps share one enlarged event.')
        results.append(result)
        print(json.dumps(dict(plant=plant,p=p,candidate=candidate,checked=checked,
            ratio=primary['criterion_ratio'],allowance=primary['total_allowance'],
            decomposition=primary['decomposition'],forcing=primary['forcing_bound'],loop=primary['loop_bound'],
            old_same_event=old_candidate),default=default),flush=True)
    (HERE/'signed_cost_confidence_results.json').write_text(json.dumps(results,indent=2,default=default))
    write_manifest()

if __name__=='__main__':main()
