"""Prespecified population-dependent history and raw-budget analysis."""
from pathlib import Path
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import importlib.util
import json
import hashlib
import time
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('step12g_history_confidence',HERE/'history_confidence.py')
hc=importlib.util.module_from_spec(spec);spec.loader.exec_module(hc)
ROOT=HERE.parent
PLANTS=['coupled_a0.85_v1','coupled_a0.85_v10']
HISTORIES=list(range(1,9));BUDGETS=[8192,380000,1620000];DELTA=.05/8

def default(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def write(name,value):
    (HERE/name).write_text(json.dumps(value,indent=2,default=default,allow_nan=False))

def manifest():
    paths=[HERE/'history_confidence.py',Path(__file__),HERE/'protocol.json',
           ROOT/'population/population_constants.json']
    for sub in ['mpc_step12f/statistics/signed_cost_confidence.py',
                'mpc_step12f/control/signed_cost_bound.py',
                'mpc_step12d/statistics/response_confidence.py',
                'mpc_step12d/planner/response_geometry.py',
                'mpc_step12c/statistics/projected_confidence.py',
                'mpc_step12c/planner/row_geometry.py',
                'mpc_step12b/statistics/dependent_gaussian.py',
                'mpc_step12f/statistics/signed_cost_confidence_results.json']:
        paths.append(hc.BASE/sub)
    write('source_manifest.json',{os.path.relpath(p,ROOT):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})

def variance_bridge_checks(anatomy,results):
    checks=[]
    for x in anatomy:
        values=[x['cost_score_long_run_variance'],x['scalar_lrv_gradient_trace_upper'],x['scalar_lrv_memory_response_upper']]
        checks.append(dict(plant=x['plant'],p=x['p'],kind='long_run',values=values,slacks=np.diff(values).tolist()))
        assert x['normalized_action_gradient_norm']<=x['normalized_action_gradient_upper']+1e-10*max(1,x['normalized_action_gradient_upper'])
    for x in results:
        values=[x['exact_scalar_score_variance'],x['scalar_variance_gradient_upper'],x['scalar_variance_memory_response_upper']]
        checks.append(dict(plant=x['plant'],p=x['p'],raw_budget_label=x['raw_budget_label'],kind='finite_N',values=values,slacks=np.diff(values).tolist()))
    failures=[x for x in checks if min(x['slacks']) < -1e-10*max(1,max(x['values']))]
    assert not failures,failures
    write('variance_bridge_checks.json',dict(long_run_cases=len(anatomy),finite_sample_cases=len(results),failures=failures,checks=checks))

def main():
    populations=json.loads((ROOT/'population/population_constants.json').read_text())
    configs={c['name']:c for c in hc.st.core.plants()}
    earlier=json.loads((hc.BASE/'mpc_step12f/statistics/signed_cost_confidence_results.json').read_text())
    prior={(c['plant'],c['p']):c for c in earlier}
    checkpoints=[];anatomy=[];results=[];buildseconds=[]
    for plant in PLANTS:
        for p in HISTORIES:
            start=time.monotonic();pop=populations[f'{plant}_p{p}']
            model=hc.build(configs[plant],p,pop)
            anatomy.append(dict(plant=plant,**hc.anatomy(model,DELTA)))
            elapsed=time.monotonic()-start;buildseconds.append(dict(plant=plant,p=p,seconds=elapsed))
            if (plant,p) in prior:
                old=prior[plant,p]['confidence_at_checked_count'];new=hc.confidence(model,old['N'],.05)
                fields=['gram_radius','scalar_score_bound','scalar_gram_correction','planner_remainder','forcing_bound','loop_bound','cost_remainder','total_allowance','decision_penalty_upper','criterion_ratio']
                errors={k:abs(new[k]-old[k]) for k in fields}
                assert max(errors.values())<1e-9,errors
                assert new['union_count']==old['union_count']
                checkpoints.append(dict(plant=plant,p=p,N=old['N'],delta=.05,errors=errors,passed=True))
            for B in BUDGETS:
                N=B+4-p
                row=dict(plant=plant,p=p,H=10,h=1,raw_budget_label=B,n_windows=N,
                         **hc.confidence(model,N,DELTA,details=False))
                results.append(row)
            write('history_anatomy.json',anatomy);write('history_confidence_results.json',results)
            write('checkpoint_checks.json',checkpoints);write('build_timings.json',buildseconds)
            print(json.dumps(dict(plant=plant,p=p,seconds=elapsed,selectors=model['union_count'],
                                 margin=anatomy[-1].get('population_margin'),
                                 scalar_lrv=anatomy[-1].get('cost_score_long_run_variance'),
                                 coeff=anatomy[-1].get('cost_score_sqrtN_coefficient'),
                                 rows=[{k:r[k] for k in ['raw_budget_label','gram_radius','loop_bound','total_allowance','decision_penalty_upper','certificate','unavailable_reason']} for r in results[-3:]])),flush=True)
    adjacent=[];summaries=[]
    by={(r['plant'],r['raw_budget_label'],r['p']):r for r in results}
    for plant in PLANTS:
        for B in BUDGETS:
            rows=[by[plant,B,p] for p in HISTORIES]
            finite=[r for r in rows if r['decision_penalty_upper'] is not None]
            cert=[r['p'] for r in rows if r['certificate']]
            best=min(finite,key=lambda r:r['decision_penalty_upper']) if finite else None
            summaries.append(dict(plant=plant,raw_budget_label=B,certified_histories=cert,
                                  history_with_smallest_computed_upper_bound=best['p'] if best else None,
                                  smallest_computed_upper_bound=best['decision_penalty_upper'] if best else None,
                                  interpretation='Known-population comparison of bounds; no claim of optimal realized history. Joint confidence across p only for this fixed plant and budget.'))
            for p in HISTORIES[:-1]:
                a,b=by[plant,B,p],by[plant,B,p+1]
                available=a['total_allowance'] is not None and b['total_allowance'] is not None and a['U'] is not None and b['U'] is not None
                row=dict(plant=plant,raw_budget_label=B,p=p,p_next=p+1,finite=available)
                if available:
                    reduction=a['U']-b['U'];uncertainty=b['total_allowance']-a['total_allowance']
                    improvement=a['decision_penalty_upper']-b['decision_penalty_upper']
                    row.update(population_envelope_reduction=reduction,learning_allowance_increase=uncertainty,
                               complete_upper_bound_improvement=improvement,
                               identity_error=abs(improvement-(reduction-uncertainty)),
                               upper_bound_improves=improvement>0,
                               component_changes={k:b[k]-a[k] for k in ['scalar_score_bound','scalar_gram_correction','planner_remainder','cost_cross_remainder','cost_energy_remainder']})
                adjacent.append(row)
    write('adjacent_history_changes.json',adjacent);write('history_summary.json',summaries)
    variance_bridge_checks(anatomy,results)
    manifest()
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
