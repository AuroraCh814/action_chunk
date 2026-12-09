"""Deterministic implementation and population audits; no study trials."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
BASE = Path(__file__).resolve().parents[3] / 'predictor_studies' / 'mpc_step11' / 'experiment'
sys.path.insert(0,str(BASE))
import step11_core as core
from innovations_id import fit,realize,population,population_moments,oracle_innovations


def finite_kalman_coefficients(plant,q):
    A,B,C,W,V=core.matrices(plant)
    P=solve_discrete_lyapunov(A,W+B@B.T)
    M=np.zeros((len(A),2*q))
    # Visit t-q,...,t-1; input for each transition is observed.
    for lag in range(q,0,-1):
        L=np.linalg.solve(C@P@C.T+V,C@P).T
        E=np.eye(len(A))-L@C
        M=E@M;M[:,lag-1:lag]+=L
        P=E@P@E.T+L@V@L.T
        M=A@M;M[:,q+lag-1:q+lag]+=B
        P=A@P@A.T+W
    return (C@M).ravel(),float((C@P@C.T+V).item())


def run():
    results={};all_rows=[]
    max_realization=max_projection=maxvar=0.
    for plant in core.plants():
        o=oracle_innovations(plant); A,B,C,K=(o[k] for k in ('A','B','C','K'))
        Ab=A-K@C
        mark=np.vstack([(C@np.linalg.matrix_power(Ab,k)@np.hstack((B,K))).reshape(2) for k in range(20)])
        theta=np.r_[mark[:,1],mark[:,0]]; m=realize(theta)
        err=m['diagnostics']['markov_realization_relative_residual'];max_realization=max(max_realization,err)
        pop=population(plant);check,var=finite_kalman_coefficients(plant,20)
        errp=float(np.max(abs(check-pop['coefficients'])));max_projection=max(max_projection,errp)
        errv=abs(var-pop['diagnostics']['arx_residual_variance']);maxvar=max(maxvar,errv)
        row=dict(plant=plant['name'],exact_realization_error=err,
                 population_projection_vs_finite_kalman_max_error=errp,
                 population_residual_vs_finite_kalman_error=errv,
                 population_model={k:pop[k].tolist() for k in ('A','B','C','K')},
                 diagnostics=pop['diagnostics'])
        all_rows.append(row)
    rng=np.random.default_rng(90713);u=rng.normal(size=227);y=rng.normal(size=227)
    m=fit(u,y);t=np.arange(20,len(y))
    Z=np.column_stack([y[t-j] for j in range(1,21)]+[u[t-j] for j in range(1,21)])
    theta=np.linalg.lstsq(Z,y[t],rcond=None)[0]
    fit_error=float(np.max(abs(theta-m['coefficients'])))
    fail_rank=False
    try:fit(np.zeros(80),np.zeros(80))
    except np.linalg.LinAlgError:fail_rank=True
    results=dict(max_exact_infinite_markov_realization_error=max_realization,
                 max_population_coefficient_vs_finite_kalman_error=max_projection,
                 max_population_prediction_variance_vs_finite_kalman_error=maxvar,
                 observed_fit_vs_direct_lstsq_max_error=fit_error,
                 rank_deficient_input_correctly_rejected=fail_rank,
                 population_audits=all_rows)
    assert max_realization<1e-10
    assert max_projection<1e-10
    assert maxvar<1e-10
    assert fit_error<1e-10 and fail_rank
    results['passed']=True
    dest=Path(__file__).with_name('selfcheck_results.json')
    dest.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({k:v for k,v in results.items() if k!='population_audits'},indent=2))

if __name__=='__main__':run()
