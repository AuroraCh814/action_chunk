"""Evaluate the fixed two-case Step 12D probability condition."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,math,hashlib,time
import response_confidence as rc

HERE=Path(__file__).resolve().parent

def write_source_manifest():
    """Hash the frozen numerical inputs, implementation, and proof inputs."""
    paths=[HERE/name for name in ('protocol.json','response_confidence.py',
           'run_response_confidence.py')]
    paths.extend([rc.ROOT/'planner/response_geometry.py',
        rc.BASE/'mpc_step12c/statistics/projected_confidence.py',
        rc.BASE/'mpc_step12c/statistics/projected_confidence_results.json',
        rc.BASE/'mpc_step12c/planner/row_geometry.py',
        rc.BASE/'mpc_step12b/statistics/dependent_gaussian.py',
        rc.BASE/'mpc_step12b/planner/planner_bounds.py',
        rc.BASE/'mpc_step12b/experiment/population_constants.json',
        rc.st.CORE])
    (HERE/'source_manifest.json').write_text(json.dumps({os.path.relpath(p,rc.ROOT):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2))

def main():
    old=json.loads((rc.BASE/'mpc_step12c/statistics/projected_confidence_results.json').read_text())
    constants=json.loads((rc.BASE/'mpc_step12b/experiment/population_constants.json').read_text())
    output=[]
    for prev in old:
        start=time.time();name=prev['plant'];p=prev['p']
        cfg=next(c for c in rc.st.core.plants() if c['name']==name)
        pop=constants[f'{name}_p{p}'];model=rc.build(cfg,p,pop)
        print(name,'maps built',len(model['groups']),'selectors',model['union_count'],'seconds',time.time()-start,flush=True)
        candidate=rc.sufficient_candidate(model)
        assert candidate['N'] is not None
        count=int(math.ceil(candidate['N']/10000)*10000)
        checked=rc.confidence(model,count)
        assert checked['certified'] and checked['loop_bound']<1
        assert checked['decision_penalty_upper']<pop['B2']
        uniform=rc.sufficient_candidate(model,uniform=True)
        saved_n=8192 if p==4 else 8191
        checks=sorted(set([saved_n,16384,65536,262144,1048576,prev['checked_sufficient_window_count'],count]))
        row=dict(plant=name,p=p,H=10,delta=.05,checked_sufficient_window_count=count,
            candidate=candidate,confidence_at_checked_count=checked,
            original_step12c_checked_sufficient_count=prev['checked_sufficient_window_count'],
            uniform_on_expanded_event_candidate=uniform,
            improvement_factor=prev['checked_sufficient_window_count']/count,
            population_constants={k:pop[k] for k in ['U','B2','nu','beta','kappa','gap_sqrt','gain_radius']},
            covariance_factor_audit=model['response_weights']['covariance_factor_audit'],
            impulse_count=model['response_weights']['impulse_count'],
            impulse_tail_beta=model['response_weights']['tail_beta'],
            original_union_count=model['original_union_count'],new_union_count=model['union_count'],
            checks=[rc.confidence(model,n) for n in checks],
            map_dimensions={name:list(g['J'].shape) for name,g in model['groups'].items()},
            interpretation='Computed sufficient fixed-N probability guarantee for this fixed case, not new training or a necessary data count. Components share one event. No joint guarantee across cases.')
        output.append(row)
        print(name,'sufficient',count,'ratio',checked['criterion_ratio'],'forcing',checked['forcing_bound'],'loop',checked['loop_bound'],'cost',checked['decision_penalty_upper'],'factor',row['improvement_factor'],'uniformcandidate',uniform['N'],flush=True)
        print('decomposition',checked['response_decomposition'],flush=True)
        (HERE/'response_confidence_results.json').write_text(json.dumps(output,indent=2))
    write_source_manifest()

if __name__=='__main__':main()
