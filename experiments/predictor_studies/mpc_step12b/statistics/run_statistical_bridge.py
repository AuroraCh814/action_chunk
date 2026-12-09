"""Evaluate the finite-sample theorem; these counts are not new training runs."""
from pathlib import Path
import importlib.util,json,math,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import dependent_gaussian as st
spec=importlib.util.spec_from_file_location('step12b_planner_stats',HERE.parent/'planner/planner_bounds.py')
pb=importlib.util.module_from_spec(spec);spec.loader.exec_module(pb)

def uniform_normalized_radius(model,target):
    c=model['planner_constants'];B=model['Rh']
    def bound(e):
        old=pb.normalized_uniform_bound(e,c,B)['bound']
        rem=pb.refined_normalized_remainder_radius(e,c,B,model['refined_remainder_constants'])
        return min(old,st.op(model['task_J'])*e+rem) if rem is not None else old
    lo,hi=0.,1.
    while bound(hi)<target:hi*=2
    for _ in range(70):
        mid=(lo+hi)/2
        if bound(mid)<target:lo=mid
        else:hi=mid
    return .999999*lo

def main():
    constants=json.loads((HERE.parent/'experiment/population_constants.json').read_text())
    output=[]
    for name,p,tested_n in [('coupled_a0.85_v1',4,8192),('coupled_a0.85_v10',5,8191)]:
        config=next(c for c in st.core.plants() if c['name']==name)
        model=st.add_task_geometry(st.build(config,p),pb)
        pop=constants[f'{name}_p{p}'];radius=pop['gain_radius']
        candidate=st.sample_size_for_gain(model,radius)
        assert candidate['N'] is not None
        rounded=int(math.ceil(candidate['N']/1_000_000)*1_000_000)
        cert=st.task_confidence(model,rounded)
        gain=cert['first_action_gain_radius']
        assert gain<radius and pop['beta']*gain<1
        cost=(np.sqrt(pop['U'])+pop['kappa']*pop['nu']*gain/(1-pop['beta']*gain))**2
        eps=uniform_normalized_radius(model,radius)
        uniform=st.sample_size_for_radius(model,eps)
        row=dict(plant=name,p=p,H=10,actual_fitted_window_count_at_largest_saved_budget=tested_n,
                 target_gain_radius=radius,delta=.05,
                 dependence_bound=model['K'],checked_sufficient_window_count=rounded,
                 interpretation='Sufficient fixed window count computed from the theorem; not a necessary count and not a training experiment.',
                 confidence_at_checked_count=cert,decision_penalty_upper_at_checked_count=cost,B2=pop['B2'],
                 checked_margin=float(pop['B2']-cost),bisection_candidate=candidate,
                 confidence_at_largest_saved_budget=st.task_confidence(model,tested_n),
                 uniform_normalized_predictor_safe_radius=eps,
                 uniform_predictor_sample_candidate=uniform,
                 population_checks=st.validate(model))
        output.append(row)
        print(name,p,rounded,'gain',gain,'margin',row['checked_margin'],flush=True)
    (HERE/'task_confidence_results.json').write_text(json.dumps(output,indent=2))

if __name__=='__main__':main()
