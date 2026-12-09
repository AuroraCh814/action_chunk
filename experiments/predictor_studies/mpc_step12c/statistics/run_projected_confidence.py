"""Evaluate the predeclared two-case statistical refinement, not new training."""
from pathlib import Path
import json,math,hashlib,os
import numpy as np
import projected_confidence as pc

HERE=Path(__file__).resolve().parent

def main():
    old=json.loads((pc.BASE/'statistics/task_confidence_results.json').read_text())
    constants=json.loads((pc.BASE/'experiment/population_constants.json').read_text())
    results=[]
    for case in old:
        name=case['plant'];p=case['p']
        config=next(c for c in pc.st.core.plants() if c['name']==name)
        model=pc.build(config,p)
        pop=constants[f'{name}_p{p}'];target=pop['gain_radius']
        candidate=pc.sufficient_candidate(model,target)
        # Human-readable prespecified rounded candidate, checked directly.
        count=int(math.ceil(candidate['N']/10000)*10000)
        checked=pc.confidence(model,count)
        gain=checked['first_action_gain_radius']
        assert gain<target and pop['beta']*gain<1
        cost=float((np.sqrt(pop['U'])+pop['kappa']*pop['nu']*gain/(1-pop['beta']*gain))**2)
        samples=sorted(set([case['actual_fitted_window_count_at_largest_saved_budget'],16384,65536,262144,1048576,case['checked_sufficient_window_count'],count]))
        row=dict(plant=name,p=p,H=10,delta=.05,target_gain_radius=target,
                 checked_sufficient_window_count=count,candidate=candidate,
                 confidence_at_checked_count=checked,
                 decision_penalty_upper_at_checked_count=cost,B2=pop['B2'],checked_margin=pop['B2']-cost,
                 baseline_checked_sufficient_count=case['checked_sufficient_window_count'],
                 improvement_factor=case['checked_sufficient_window_count']/count,
                 score_only_candidate=pc.sufficient_candidate(model,target,score_only=True),
                 checks=[pc.confidence(model,n) for n in samples],
                 map_dimensions={k:list(g['J'].shape) for k,g in model['groups'].items()},
                 interpretation='Known-population sufficient fixed-N probability bound. Counts are calculations, not experiments or necessary sample sizes. Score-only crossing concerns this proof, not fundamental data needs.')
        results.append(row)
        print(name,p,'sufficient',count,'gain',gain,'penalty margin',row['checked_margin'],'factor',row['improvement_factor'],flush=True)
        print('score-only candidate',row['score_only_candidate'],flush=True)
    (HERE/'projected_confidence_results.json').write_text(json.dumps(results,indent=2))
    paths=[HERE/'protocol.json',HERE/'projected_confidence.py',HERE/'run_projected_confidence.py',pc.ROOT/'planner/row_geometry.py',pc.BASE/'statistics/dependent_gaussian.py']
    (HERE/'source_manifest.json').write_text(json.dumps({os.path.relpath(p,pc.ROOT):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2))

if __name__=='__main__':main()
