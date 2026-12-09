"""Freeze population-only full second-order history-gap predictions.

No empirical fit, training seed outcome, or Step12H observed curve enters this
calculation. The quadratic surrogate has an exact finite-sample mean; its
uncontrolled OLS stationary-cost analogue is NOT asserted to have a finite mean.
"""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=ROOT/'baseline' if (ROOT/'baseline/mpc_step12g').exists() else ROOT.parent
sys.path.insert(0,str(ROOT/'theory'));import paired_expansion as pe
import moment_covariance as mc
NAMES=('coupled_a0.85_v1','coupled_a0.85_v10');PS=(6,8);BUDGETS=(4096,16384,32768,65536,131072)
PARTS=('gram','planner','covariance','energy')

def dump(name,x):
    (HERE/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def score_selector(g):
    q=g['q'];row=g['K0_inv'][:1];v=g['g'].T
    z=-(g['U0']@row.T)@v.T
    u=-((g['Z0']+g['U0']@g['F0'])@v)@row-(g['U0']@row.T)@(g['F0']@v).T
    # Frobenius gradient for E1=dscore Phi^{-1}.
    j=np.hstack((z,u))@g['Phi_inv'].T
    d=g['Phi'].shape[0];m=g['G0'].shape[0]
    M=np.zeros((d+m,d+m));M[:d,:d]=mc.sym(-g['G0'].T@j);M[d:,:d]=j/2;M[:d,d:]=j.T/2
    return M

def expectation(mom,g,V):
    L,check=mc.factor(V);d=g['Phi'].shape[0]
    terms={k:0. for k in PARTS};lin_reconstruction=0.
    # Columns of L factor covariance, not realized Gaussian samples.
    for j in range(L.shape[1]):
        if not np.any(L[:,j]):continue
        D=mc.as_matrix(mom,L[:,j])
        z=pe.expand_raw_cross(g,D[:d,:d],D[d:,:d],False)
        for k in PARTS:terms[k]+=z[k]
    terms['quadratic']=sum(terms[k] for k in PARTS)
    return terms,check

def main():
    start=time.time();pop=json.loads((BASE/'mpc_step12g/population/population_constants.json').read_text())
    configs={c['name']:c for c in mc.core.plants()};rows=[];pairs=[];checks=[];models={};covs={};linear={};longrun=[]
    for name in NAMES:
        common=mc.geometry(configs[name],8);scs={}
        for p in PS:
            g=pe.geometry(pop[f'{name}_p{p}']);mom=mc.geometry(configs[name],p);models[name,p]=(g,mom)
            M=score_selector(g);inds=[common['items'].index(item) for item in mom['items']];emb=np.zeros((common['n'],common['n']));emb[np.ix_(inds,inds)]=M;scs[p]=emb
            # Check score selector against the exact planner derivative on fixed directions.
            rng=np.random.default_rng(991+p)
            worst=0.
            for _ in range(4):
                D=mc.sym(rng.standard_normal((mom['n'],mom['n'])));d=g['Phi'].shape[0]
                calc=pe.expand_raw_cross(g,D[:d,:d],D[d:,:d],False)['linear']
                worst=max(worst,abs(calc-float(np.trace(M@D))))
            tailerr=0.
            for k in (mom['base'],mom['base']+1,mom['base']+8):
                direct=mc.law.raw_cov(configs[name],mom['items'],k)
                fac=mom['L']@np.linalg.matrix_power(mom['A'].T,k-mom['base'])@mom['O']
                tailerr=max(tailerr,float(np.max(abs(direct-fac))))
            Vl=mc.covariance(mom,1,long_run=True);ql,fc=expectation(mom,g,Vl)
            longrun.append(dict(plant=name,p=p,D0=g['D0'],quadratic_mean_coefficients=ql,factor=fc))
            for B in BUDGETS:
                N=B+4-p;V=mc.covariance(mom,N);terms,fc=expectation(mom,g,V)
                coeff=M[mom['ii'],mom['jj']].copy();coeff[mom['ii']!=mom['jj']]*=2
                lv=float(coeff@V@coeff)
                rows.append(dict(plant=name,p=p,B=B,N=N,D0=g['D0'],exact_surrogate_mean=g['D0']+terms['quadratic'],linear_mean=0.,quadratic_mean_components=terms,linear_variance=lv,covariance_factor=fc))
                covs[f'{name}_p{p}_B{B}']=V
                print('MEAN',name,p,B,terms,flush=True)
            checks.append(dict(plant=name,p=p,score_map_error=worst,tail_lag_identity_error=tailerr,score_centering_error=abs(float(np.trace(M@mom['Gamma'])))))
        for B in BUDGETS:
            r6=next(r for r in rows if r['plant']==name and r['p']==6 and r['B']==B);r8=next(r for r in rows if r['plant']==name and r['p']==8 and r['B']==B)
            cov=mc.linear_average_cross(common,scs[6],scs[8],B,6,8)
            paired_var=r6['linear_variance']+r8['linear_variance']-2*cov
            nominal=r8['D0']-r6['D0'];quadratic=r8['quadratic_mean_components']['quadratic']-r6['quadratic_mean_components']['quadratic']
            pairs.append(dict(plant=name,B=B,low_history=6,high_history=8,N_low=B-2,N_high=B-4,nominal_gap=nominal,quadratic_mean_gap=quadratic,predicted_surrogate_mean_gap=nominal+quadratic,predicted_surrogate_preference='p8' if nominal+quadratic<0 else 'p6',component_mean_gaps={k:r8['quadratic_mean_components'][k]-r6['quadratic_mean_components'][k] for k in PARTS},paired_linear_covariance=cov,paired_linear_variance=paired_var,paired_linear_sd=float(np.sqrt(max(0,paired_var))),independent_linear_variance=r6['linear_variance']+r8['linear_variance'],correlation=cov/np.sqrt(r6['linear_variance']*r8['linear_variance']),variance_ratio_to_independent=paired_var/(r6['linear_variance']+r8['linear_variance'])))
        c6=next(r for r in longrun if r['plant']==name and r['p']==6);c8=next(r for r in longrun if r['plant']==name and r['p']==8)
        dif=c8['quadratic_mean_coefficients']['quadratic']-c6['quadratic_mean_coefficients']['quadratic'];benefit=c6['D0']-c8['D0']
        for r in pairs:
            if r['plant']==name:r['leading_large_budget_crossover_approximation']=dif/benefit if benefit>0 and dif>0 else None
    failures=[]
    for c in checks:
        if max(c[k] for k in ('score_map_error','tail_lag_identity_error','score_centering_error'))>1e-10:failures.append(c)
    for r in pairs:
        if r['paired_linear_variance'] < -1e-12:failures.append(dict(kind='negative_paired_variance',record=r))
    dump('population_means.json',rows);dump('population_pair_predictions.json',pairs);dump('longrun_coefficients.json',longrun);dump('population_checks.json',dict(checks=checks,failures=failures,elapsed_seconds=time.time()-start))
    # Covariances support independent audit; no training outcomes are saved here.
    np.savez_compressed(HERE/'population_moment_covariances.npz',**covs)
    sources=[Path(__file__),HERE/'moment_covariance.py',ROOT/'theory/paired_expansion.py',BASE/'mpc_step12g/population/population_constants.json',BASE/'mpc_step12b/statistics/dependent_gaussian.py']
    dump('population_freeze.json',dict(status='frozen before held-out training',budgets=list(BUDGETS),plants=list(NAMES),histories=list(PS),source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},prediction_sha256=hashlib.sha256((HERE/'population_pair_predictions.json').read_bytes()).hexdigest(),scope='Exact population mean of second-order moment surrogate and exact paired linear variance; not a mean or probability guarantee for actual unrestricted OLS stationary cost.'))
    print(json.dumps(dict(failures=failures,pair_predictions=pairs)),flush=True)
    if failures:raise AssertionError(failures)
if __name__=='__main__':main()
