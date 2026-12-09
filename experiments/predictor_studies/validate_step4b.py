"""Independent population normal equations and history comparison checks.

Run python validate_step4b.py > step4b_validation.json.
Requires the preserved history_cost.py, validate_step4a.py, Step 2/3
reference scripts, population_history.py, NumPy and SciPy.
Exact certificates are provided separately by certify_step4b.py.
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag
here=Path(__file__).resolve().parent
for folder in ['mpc_step4a','mpc_step3','mpc_step2']:
    if (here.parent/folder).exists(): sys.path.insert(0,str(here.parent/folder))
from population_history import population_predictor,history_embedding,common_cost_matrix,error_boundary_covariance
from history_cost import augment,stationary_cost,comparison
from validate_step4a import reference_stationary
from validate_step2 import population_gain


def err(a,b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b))/max(1.,np.linalg.norm(b)))


def raw_window(A,B,C,Ptr,R,W,V,p,H):
    """Raw physical coordinates with an independent initial stationary state.

    Build all past/future inputs, process noises, and measurement noises;
    do not use the estimator recursion or augmented history state.
    """
    n,m,d=A.shape[0],B.shape[1],C.shape[0]; N=p-1+H
    cov=block_diag(Ptr,*([R]*N),*([W]*N),*([V]*(N+1)))
    size=cov.shape[0]; X=np.zeros((n,size)); X[:,:n]=np.eye(n)
    ys=[]; us=[]; xs=[]
    for t in range(N+1):
        xs.append(X.copy()); Y=C@X
        Y[:,n+N*(m+n)+t*d:n+N*(m+n)+(t+1)*d]+=np.eye(d)
        ys.append(Y)
        if t<N:
            U=np.zeros((m,size)); U[:,n+t*m:n+(t+1)*m]=np.eye(m); us.append(U)
            X=A@X+B@U
            X[:,n+N*m+t*n:n+N*m+(t+1)*n]+=np.eye(n)
    Z=np.vstack(ys[:p]+us[:p-1]); Uf=np.vstack(us[p-1:]); Yf=np.vstack(ys[p:]); Xt=xs[p-1]
    return dict(Q=cov,Z=Z,U=Uf,Y=Yf,X=Xt)


def one_plan_cost(raw,F,T):
    Q,Z=raw['Q'],raw['Z']; U=F@Z
    Y=raw['Y']-T@raw['U']+T@U
    return float(np.trace(Y@Q@Y.T)+np.trace(U@Q@U.T))


def main():
    rng=np.random.default_rng(2026101305)
    errors={k:0. for k in ['raw_stationary_covariance','population_normal_equations','estimator',
        'state_error','p1_reduction','nested_estimator','nested_error_identity','one_plan_value',
        'one_plan_improvement','stationary_cost','common_cost_representation','history_difference',
        'execution_gap_change','noise_coefficients']}
    counts=dict(systems=0,population_fits=0,nested_history_pairs=0,stationary_comparisons=0,
                history_comparisons=0,execution_gap_changes=0,unstable_candidates=0)
    minimum_psd_eigenvalue=float('inf')
    for trial in range(24):
        n,m,d=[(1,1,1),(2,1,1),(3,2,2),(2,2,1)][trial%4]
        H=[2,3,5,10][trial%4]
        A=rng.normal(size=(n,n)); A*=([.3,.6,.8,.92][trial%4])/max(abs(np.linalg.eigvals(A)))
        B=.7*rng.normal(size=(n,m)); C=rng.normal(size=(d,n))
        rr=rng.normal(size=(m,m)); vv=rng.normal(size=(d,d)); ww=rng.normal(size=(n,max(1,n-1)))
        R=rr@rr.T+.2*np.eye(m); V=vv@vv.T+.3*np.eye(d); W=ww@ww.T
        # Evaluation covariances may differ, but every p has common training/evaluation regimes.
        We=W+.1*np.eye(n); Ve=V*(1+trial%3)
        previous={}; results={}
        for p in [1,2,3,4]:
            g=population_predictor(A,B,C,R,W,V,p,H); raw=raw_window(A,B,C,g['Ptr'],R,W,V,p,H)
            Q,Z,X=raw['Q'],raw['Z'],raw['X']; Gam=Z@Q@Z.T
            L=np.linalg.solve(Gam,Z@Q@X.T).T
            Graw=np.vstack((Z,raw['U'])); G=np.linalg.solve(Graw@Q@Graw.T,Graw@Q@raw['Y'].T).T
            E=(X-L@Z)@Q@(X-L@Z).T
            errors['raw_stationary_covariance']=max(errors['raw_stationary_covariance'],err(X@Q@X.T,g['Ptr']))
            errors['population_normal_equations']=max(errors['population_normal_equations'],err(G,np.hstack((g['Gz'],g['Gu']))))
            errors['estimator']=max(errors['estimator'],err(L,g['L']))
            errors['state_error']=max(errors['state_error'],err(E,g['E']))
            plan=one_plan_cost(raw,g['F'],g['Gu'])
            noaction=raw['Y']-g['Gu']@raw['U']; Rplan=np.eye(H*m)+g['Gu'].T@g['Gu']
            plan_formula=np.trace(noaction@Q@noaction.T)-np.trace(Rplan@g['K']@(g['Ptr']-g['E'])@g['K'].T)
            errors['one_plan_value']=max(errors['one_plan_value'],err(plan,plan_formula))
            if p==1:
                # The earlier helper assumes identity training-input covariance.
                old=population_gain(A,B,C,W,V,H)
                unit=population_predictor(A,B,C,np.eye(m),W,V,1,H)
                errors['p1_reduction']=max(errors['p1_reduction'],err(unit['F'],old))
            else:
                gp=previous['g']; S=history_embedding(p-1,m,d); Zold=S@Z
                extra=np.vstack((Z[:d],Z[p*d:p*d+m]))
                innovation=extra-extra@Q@Zold.T@np.linalg.solve(Zold@Q@Zold.T,Zold)
                Si=innovation@Q@innovation.T; Cross=X@Q@innovation.T
                update=Cross@np.linalg.solve(Si,innovation)
                errors['nested_estimator']=max(errors['nested_estimator'],err(g['L']@Z,gp['L']@Zold+update))
                reduction=Cross@np.linalg.solve(Si,Cross.T)
                errors['nested_error_identity']=max(errors['nested_error_identity'],err(gp['E']-g['E'],reduction))
                minimum_psd_eigenvalue=min(minimum_psd_eigenvalue,float(min(np.linalg.eigvalsh(gp['E']-g['E']))))
                improvement=np.trace(Rplan@g['K']@reduction@g['K'].T)
                errors['one_plan_improvement']=max(errors['one_plan_improvement'],abs(previous['plan']-plan-improvement)/max(1.,abs(plan),abs(previous['plan'])))
                counts['nested_history_pairs']+=1
            counts['population_fits']+=1
            previous=dict(g=g,plan=plan)
            model=augment(A,B,C,p); results[p]={}
            for h in sorted(set([1,2,H])):
                st=stationary_cost(model,We,Ve,g['F'],h)
                ref=reference_stationary(A,B,C,We,Ve,p,g['F'],h)
                assert st['stable']==ref['stable']
                if not st['stable']:
                    counts['unstable_candidates']+=1; continue
                errors['stationary_cost']=max(errors['stationary_cost'],err(st['J'],ref['J']))
                Th=error_boundary_covariance(model,g['L'],st['Sigma']); Qh=common_cost_matrix(A,B,C,g['K'],h)
                Om=np.zeros((n,n)); const=0.
                for j in range(h):
                    const+=np.trace(C@Om@C.T); Om=A@Om@A.T+We
                val=(np.trace(Qh@Th)+const)/h+np.trace(Ve)
                errors['common_cost_representation']=max(errors['common_cost_representation'],err(val,ref['J']))
                results[p][h]=dict(J=ref['J'],Theta=Th,Q=Qh)
                counts['stationary_comparisons']+=1
                if 1 in results[p]:
                    co=comparison(model,We,Ve,g['F'],h)
                    errors['noise_coefficients']=max(errors['noise_coefficients'],abs(co['coefficient_delta']-ref['J']+results[p][1]['J'])/max(1.,ref['J'],results[p][1]['J']))
            if p>1:
                for h in set(results[p])&set(results[p-1]):
                    a,b=results[p][h],results[p-1][h]
                    delta=np.trace(a['Q']@(a['Theta']-b['Theta']))/h
                    errors['history_difference']=max(errors['history_difference'],abs(delta-a['J']+b['J'])/max(1.,a['J'],b['J']))
                    counts['history_comparisons']+=1
                    if 1 in results[p] and 1 in results[p-1]:
                        a0,b0=results[p][1],results[p-1][1]
                        gap=delta-np.trace(a0['Q']@(a0['Theta']-b0['Theta']))
                        direct=(a['J']-a0['J'])-(b['J']-b0['J'])
                        errors['execution_gap_change']=max(errors['execution_gap_change'],abs(gap-direct)/max(1.,a['J'],b['J'],a0['J'],b0['J']))
                        counts['execution_gap_changes']+=1
        counts['systems']+=1
    assert max(errors.values())<1e-8,errors
    assert minimum_psd_eigenvalue>-1e-9
    print(json.dumps(dict(scope='Step 4B population formulas and independent physical evaluation; exact examples separately certified.',
        seed=2026101305,counts=counts,maximum_scaled_discrepancies=errors,
        minimum_nested_error_reduction_eigenvalue=minimum_psd_eigenvalue),indent=2))


if __name__=='__main__': main()
