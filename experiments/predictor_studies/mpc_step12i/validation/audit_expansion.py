"""Independent physical-coordinate audit of the quadratic center and interval."""
from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,sys
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from independent_expansion import geometry,evaluate
from independent_physical import cost
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=ROOT/'baseline' if (ROOT/'baseline').exists() else ROOT.parent
sys.path.insert(0,str(ROOT/'theory'));import paired_expansion as prod
CONFIGS=[dict(name=f'coupled_a0.85_v{v}',A=[[.45,.6],[.05,.85]],B=[[.25],[1.]],C=[[1.,0.]],W=[[.5,0.],[0.,1.]],V=[[float(v)]]) for v in [1,10]]

def main():
    pops=json.loads((BASE/'mpc_step12g/population/population_constants.json').read_text())
    rng=np.random.default_rng(20261029071);rows=[];fail=[]
    maximum={k:0. for k in ['linear','gram','planner','covariance','energy','quadratic','center','F1','F2']}
    for cfg in CONFIGS:
        for p in [6,8]:
            pop=pops[f'{cfg["name"]}_p{p}'];g=geometry(cfg,p,pop);pg=prod.geometry(pop)
            d=len(g['Phi']);L=np.linalg.cholesky(g['Phi'])
            for direction in range(12):
                A=rng.standard_normal((d,d));A=(A+A.T)/2;A*=.35/np.linalg.norm(A,2)
                C=rng.standard_normal((10,d));C*=.3/np.linalg.norm(C,2)
                DG=L@A@L.T;DS=C@L.T
                previous=None
                for scale in [4.,2.,1.,.5,.25,.125,.0625]:
                    a=scale*DG;c=scale*DS
                    independent=evaluate(g,a,c);got=prod.expand(pg,a,c);cert=prod.certificate(pg,a,c)
                    rr=dict(plant=cfg['name'],p=p,direction=direction,scale=scale,gram_gate=cert['gram_gate'],stability_gate=cert['stability_gate'],bound=cert['bound'],errors={})
                    for key in ['linear','gram','planner','covariance','energy','quadratic','F1','F2']:
                        err=float(np.max(abs(np.asarray(independent[key])-np.asarray(got[key]))));maximum[key]=max(maximum[key],err);rr['errors'][key]=err
                        if err>1e-10:fail.append(dict(**rr,kind='component',field=key))
                    ce=abs((independent['Jcenter']-g['J0'])-(got['center']-pg['D0']));maximum['center']=max(maximum['center'],ce)
                    if ce>1e-10:fail.append(dict(**rr,kind='center'))
                    gram=g['Phi']+a
                    if np.linalg.eigvalsh(gram)[0]<=0:
                        rr.update(actual_stable=None,actual_error=None,unavailable='nonpositive_gram')
                    else:
                        G=g['G']+cho_solve(cho_factor(gram,lower=True),c.T).T
                        U,Z=G[:,2*p-1:],G[:,:2*p-1]
                        F=-cho_solve(cho_factor(np.eye(10)+U.T@U,lower=True),U.T@Z)
                        ac=cost(cfg,F,p,1);rr['actual_stable']=ac['stable'];rr['rho']=ac['rho']
                        if cert['stability_gate'] and not ac['stable']:fail.append(dict(**rr,kind='false_stability'))
                        if ac['stable']:
                            err=ac['J']-independent['Jcenter'];rr.update(actual_error=err,error_over_scale_cubed=err/scale**3)
                            if cert['bound'] is not None:
                                rr['bound_slack']=cert['bound']-abs(err)
                                if abs(err)>cert['bound']+1e-10:fail.append(dict(**rr,kind='bound'))
                        else:rr['actual_error']=None
                    rows.append(rr)
    result=dict(geometries=4,controlled_directions=48,controlled_cases=len(rows),
        stable=sum(r.get('actual_stable') is True for r in rows),unstable=sum(r.get('actual_stable') is False for r in rows),
        nonpositive_gram=sum(not r['gram_gate'] for r in rows),certificate_available=sum(r['bound'] is not None for r in rows),
        maximum_component_discrepancies=maximum,minimum_bound_slack=min((r['bound_slack'] for r in rows if 'bound_slack' in r),default=None),failures=fail)
    (HERE/'expansion_stress_records.json').write_text(json.dumps(rows,indent=2)+'\n')
    (HERE/'expansion_stress_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    if fail:raise AssertionError(fail[:3])

if __name__=='__main__':main()
