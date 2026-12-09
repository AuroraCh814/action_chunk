"""Reproduce controlled finite-error checks; these are not training runs."""
from pathlib import Path
import importlib.util,json
import numpy as np
import row_geometry as rg

HERE=Path(__file__).resolve().parent
BASE=next(p for p in [HERE.parent/'baseline/mpc_step12b',HERE.parents[1]/'mpc_step12b'] if p.exists())

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    st=load('row_check_statistics',BASE/'statistics/dependent_gaussian.py')
    pb=load('row_check_old_planner',BASE/'planner/planner_bounds.py')
    report=[]
    for name,p in [('coupled_a0.85_v1',4),('coupled_a0.85_v10',5)]:
        config=next(c for c in st.core.plants() if c['name']==name)
        model=st.add_task_geometry(st.build(config,p),pb)
        c=model['planner_constants'];B=model['Rh'];geo=rg.row_geometry(c,B)
        rng=np.random.default_rng(121225);rows=[]
        for e in [.001,.003,.01,.03,.1,.3,1.]:
            for rep in range(20):
                T=rng.normal(size=(model['m'],model['d']));T*=e/np.linalg.norm(T)
                result=rg.realized(T,c,B)
                assert result['bound_slack']>=-1e-10
                assert result['remainder_slack']>=-1e-10
                old=pb.refined_normalized_remainder_radius(e,c,B,model['refined_remainder_constants'])
                rows.append(dict(epsilon=e,rep=rep,**result,old_uniform_remainder=old))
        (HERE/(name+'_exploratory.json')).write_text(json.dumps(rows,indent=2))
        report.append(dict(plant=name,p=p,checks=len(rows),
                           map_norms=geo['map_norms'],A_norm=geo['A_norm'],
                           map_shapes={k:list(J.shape) for k,J in geo['maps'].items()},
                           maximum_jacobian_difference=float(np.max(abs(geo['maps']['linear']-model['task_J']))),
                           maximum_row_identity_residual=max(r['identity_residual'] for r in rows),
                           maximum_direct_planner_residual=max(r['direct_planner_residual'] for r in rows),
                           minimum_remainder_slack=min(r['remainder_slack'] for r in rows),
                           all_checks_passed=True))
    (HERE/'planner_checks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
