"""Validate attribution against the preserved physical-cost evaluator."""
from pathlib import Path
import importlib.util
import hashlib
import json
import numpy as np
from signed_diagnostics import decompose, geometry, raw_learning_split, planner_differential

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT
spec = importlib.util.spec_from_file_location('step12h_diagnostic_core', BASE/'mpc_step11/experiment/step11_core.py')
core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
configs = {c['name']:c for c in core.plants()}
pops = json.loads((ROOT/'mpc_step12g/population/population_constants.json').read_text())
anatomy = {f"{r['plant']}_p{r['p']}":r for r in json.loads((ROOT/'mpc_step12g/population/history_anatomy.json').read_text())}
rng = np.random.default_rng(202610281217)
rows=[]; failures=[]; raw_checks=[]
def root(x,inverse=False):
    w,v=np.linalg.eigh((x+x.T)/2)
    return (v*(1/np.sqrt(w) if inverse else np.sqrt(w)))@v.T
for key,pop in pops.items():
    config=configs[pop['plant']]; p=pop['p']
    F0=np.asarray(pop['population']['F']); q=F0.shape[1]
    Xi=core.augmented(config,p,include_oracle=True)['Xi']
    geo=geometry(pop)
    directions=[rng.normal(size=(1,q)) for _ in range(3)]
    directions=[v/np.linalg.norm(v) for v in directions]
    for radius in [0.,1e-5,.001,.1,1.]:
        for index,v in enumerate(directions):
            df=radius*v
            F=F0.copy();F[0:1]+=df
            actual=core.stationary(config,F,p,1)
            result=decompose(pop,df,Xi,prepared=geo)
            row=dict(key=key,radius=radius,direction=index,stable=result['stable'])
            if result['stable']!=actual['stable']:
                failures.append(dict(**row,kind='stability_disagreement'))
            if result['stable']:
                row.update(identity_error=result['decomposition_error'],
                    physical_penalty_error=abs(result['Dhat']-actual['D']),
                    physical_cost_identity_error=abs(actual['J']-actual['Jstar']-result['Dhat']),
                    quadratic=result['quadratic'])
                if max(row[k] for k in ('identity_error','physical_penalty_error','physical_cost_identity_error'))>1e-8:
                    failures.append(dict(**row,kind='cost_disagreement'))
                if row['quadratic'] < -1e-12:
                    failures.append(dict(**row,kind='negative_quadratic'))
            rows.append(row)
    for index,v in enumerate(directions):
        eps=1e-6
        plus=decompose(pop,eps*v,Xi,prepared=geo)['Dhat']
        minus=decompose(pop,-eps*v,Xi,prepared=geo)['Dhat']
        fd=(plus-minus)/(2*eps)
        predicted=float((geo['gradient']@v.T).item())
        error=abs(fd-predicted)
        if error>1e-7:failures.append(dict(key=key,kind='gradient_finite_difference',error=error))
    G0=np.asarray(pop['population']['G']); H=G0.shape[0]; d=G0.shape[1]
    Sigma_phi=np.zeros((d,d)); Sigma_phi[:q,:q]=np.asarray(pop['Gamma']); Sigma_phi[q:,q:]=np.eye(H)
    Sh=root(Sigma_phi); Si=root(Sigma_phi,True)
    Ri=root(np.asarray(anatomy[key]['residual_covariance']),True)
    j=np.asarray(anatomy[key]['scalar_predictor_cost_map']).ravel()
    for radius in [.00001,.001,.1]:
        dg=radius*rng.normal(size=G0.shape)
        E=.01*rng.normal(size=(d,d)); sample=Sh@(np.eye(d)+E)@(np.eye(d)+E).T@Sh
        cross=(G0+dg)@sample
        split=raw_learning_split(G0,G0+dg,sample,cross,Sigma_phi,1,geo['gradient'])
        T=Ri@dg@Sh
        C=Ri@(cross-G0@sample)@Si
        normalized=dict(score=float(j@C.ravel()),gram_signed=float(j@(T-C).ravel()),
                        linear_predictor=float(j@T.ravel()))
        differences={k:abs(split[k]-normalized[k]) for k in normalized}
        raw_checks.append(dict(key=key,radius=radius,differences=differences))
        if max(differences.values())>1e-9:
            failures.append(dict(key=key,kind='raw_normalized_disagreement',differences=differences))
summary=dict(population_geometries=len(pops),fit_perturbations=len(rows),
    stable=sum(r['stable'] for r in rows),unstable=sum(not r['stable'] for r in rows),
    gradient_directions=3*len(pops),
    maximum_identity_error=max(r.get('identity_error',0) for r in rows),
    maximum_physical_penalty_error=max(r.get('physical_penalty_error',0) for r in rows),
    maximum_physical_cost_identity_error=max(r.get('physical_cost_identity_error',0) for r in rows),
    raw_normalized_comparisons=len(raw_checks),raw_normalized_checks=raw_checks,
    maximum_raw_normalized_difference=max(max(r['differences'].values()) for r in raw_checks),
    failures=failures,rows=rows,
    scope='Deterministic controlled perturbations, not learned fits or confidence coverage.')
out=Path(__file__).resolve().parent/'diagnostic_validation.json'
out.write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k not in ('rows','raw_normalized_checks')},indent=2))
if failures:raise RuntimeError(failures)
