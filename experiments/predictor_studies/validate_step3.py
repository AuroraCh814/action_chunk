"""Validate general-h extension of Steps 1 and 2.

Run from the source bundle: python validate_step3.py > step3_validation.json
Requires NumPy, SciPy, and the preserved validate_step2.py in the same folder
(or in ../mpc_step2 when run from the project workspace).
The baseline and full H-step gain are held fixed within each horizon sweep.
Exact examples use fractions, independent direct phase costs, and Jury tests.
"""
import sys
from pathlib import Path
import json
from fractions import Fraction as Rat
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as lyap, solve_discrete_are

here=Path(__file__).resolve().parent
if not (here/'validate_step2.py').exists():
    sys.path.insert(0,str(here.parent/'mpc_step2'))
from validate_step2 import (independent_cost, population_gain, rho,
                           sign_matrices as step2_sign_matrices,
                           rational_matrix, exact_solve, exact_lyap)


def maps(A,B,C,F,h):
    m=B.shape[1]; n=A.shape[0]; d=C.shape[0]
    M=np.eye(n); L=np.zeros((n,d)); out=[(M.copy(),L.copy())]
    for j in range(h):
        Fj=F[j*m:(j+1)*m]
        M,L=A@M+B@Fj@C,A@L+B@Fj
        out.append((M.copy(),L.copy()))
    return out


def sign_matrices_h(A,B,C,F,h):
    n,m,d=A.shape[0],B.shape[1],C.shape[0]
    if F.ndim!=2 or F.shape[1]!=d or F.shape[0]%m:
        raise ValueError('Invalid p=1 planning-gain dimensions.')
    H=F.shape[0]//m
    if not isinstance(h,(int,np.integer)) or not 1<=h<=H:
        raise ValueError('Require integer 1 <= h <= H.')
    F0=F[:m]; K=F0@C; Ac=A+B@K
    phases=maps(A,B,C,F,h); Mh,Lh=phases[h]
    if max(rho(Ac),rho(Mh))>=1:
        raise ValueError('Baseline and compared chunk must both be Schur stable.')
    S=lyap(Ac.T,C.T@C+K.T@K)
    D=np.eye(m)+B.T@S@B; E=B.T@S@A+D@K
    Rw=K.T@D@K-K.T@E-E.T@K
    Rx=np.zeros((n,n)); Rv=np.zeros((d,d)); phase_matrices=[]
    for j in range(1,h):
        Mj,Lj=phases[j]; Fj=F[j*m:(j+1)*m]
        U=Fj@C-K@Mj; N=Fj-K@Lj
        Rx+=U.T@D@U+U.T@E@Mj+Mj.T@E.T@U
        Rv+=N.T@D@N+N.T@E@Lj+Lj.T@E.T@N-F0.T@D@F0
        phase_matrices.append((U,N))
    Z=lyap(Mh.T,Rx)
    Dw=np.zeros((n,n))
    for ell in range(h):
        Ap=np.linalg.matrix_power(A,ell)
        Dw+=Ap.T@Z@Ap
        if ell<h-1:
            Dw+=(h-1-ell)*Ap.T@Rw@Ap
    Dv=Rv+Lh.T@Z@Lh
    return dict(Dw=Dw,Dv=Dv,S=S,D=D,E=E,K=K,Ac=Ac,
                Mh=Mh,Lh=Lh,phases=phases,phase_matrices=phase_matrices)


def compare_h(A,B,C,W,V,F,h):
    z=sign_matrices_h(A,B,C,F,h); m=B.shape[1]
    Omegas=[np.zeros_like(W)]
    for j in range(h):
        Omegas.append(A@Omegas[-1]@A.T+W)
    Sigma=lyap(z['Mh'],z['Lh']@V@z['Lh'].T+Omegas[h])
    fresh=float(np.trace(z['D']@F[:m]@V@F[:m].T))
    values=[]
    for j,(U,N) in enumerate(z['phase_matrices'],1):
        Mj,Lj=z['phases'][j]; Om=Omegas[j]
        Pd=U@Sigma@U.T+N@V@N.T+z['K']@Om@z['K'].T
        Xd=Mj@Sigma@U.T+Lj@V@N.T-Om@z['K'].T
        dev=float(np.trace(z['D']@Pd)); align=float(-2*np.trace(z['E']@Xd))
        values.append(dict(phase=j,deviation=dev,alignment=align,
                           fresh_noise=fresh,residual_difference=dev-align-fresh))
    delta=sum(v['residual_difference'] for v in values)/h
    dual=float((np.trace(z['Dw']@W)+np.trace(z['Dv']@V))/h)
    return dict(delta=delta,dual_delta=dual,phase_terms=values,
                rho_baseline=rho(z['Ac']),rho_chunk=rho(z['Mh']))


def exact_population(A,B,C,H):
    n=A.shape[0]
    I=rational_matrix(np.eye(n,dtype=int).tolist()); one=rational_matrix([[1]])
    P=exact_lyap(A,B@B.T+I); Ky=P@C.T/(C@P@C.T+one)[0,0]
    powers=[np.linalg.matrix_power(A,j) for j in range(H+1)]
    Gy=np.vstack([C@powers[j+1]@Ky for j in range(H)])
    Gu=rational_matrix([[0]*H for _ in range(H)])
    for j in range(H):
        for ell in range(j+1): Gu[j,ell]=(C@powers[j-ell]@B)[0,0]
    return -exact_solve(rational_matrix(np.eye(H,dtype=int).tolist())+Gu.T@Gu,Gu.T@Gy)


def exact_h(A,B,C,F,h,W,V):
    n=A.shape[0]; I=rational_matrix(np.eye(n,dtype=int).tolist())
    F0=F[:1]; K=F0@C; Ac=A+B@K
    S=exact_lyap(Ac.T,C.T@C+K.T@K); D=rational_matrix([[1]])+B.T@S@B
    E=B.T@S@A+D@K
    M=I.copy(); L=rational_matrix([[0] for _ in range(n)]); Om=0*I
    phases=[]; Rx=0*I; Rv=rational_matrix([[0]])
    Rw=K.T@D@K-K.T@E-E.T@K
    for j in range(h):
        Fj=F[j:j+1]; phases.append((M.copy(),L.copy(),Om.copy(),Fj))
        if j>0:
            U=Fj@C-K@M; N=Fj-K@L
            Rx+=U.T@D@U+U.T@E@M+M.T@E.T@U
            Rv+=N.T@D@N+N.T@E@L+L.T@E.T@N-F0.T@D@F0
        M,L,Om=A@M+B@Fj@C,A@L+B@Fj,A@Om@A.T+W
    def jury(M):
        det=M[0,0]*M[1,1]-M[0,1]*M[1,0]; t=np.trace(M)
        return all(v>0 for v in [1-t+det,1+t+det,1-det])
    assert jury(Ac) and jury(M)
    P=exact_lyap(M,L@V@L.T+Om)
    direct=sum(np.trace(C@(Mj@P@Mj.T+Lj@V@Lj.T+Oj)@C.T+V)
               +np.trace(Fj@(C@P@C.T+V)@Fj.T) for Mj,Lj,Oj,Fj in phases)/h
    Z=exact_lyap(M.T,Rx); Dw=0*I
    for ell in range(h):
        Ap=np.linalg.matrix_power(A,ell)
        Dw+=Ap.T@Z@Ap
        if ell<h-1: Dw+=(h-1-ell)*Ap.T@Rw@Ap
    Dv=Rv+L.T@Z@L
    baseline=np.trace(S@W)+np.trace(V)+np.trace(D@F0@V@F0.T)
    delta=(np.trace(Dw@W)+np.trace(Dv@V))/h
    assert direct-baseline==delta
    return dict(J=direct,delta=delta,a=np.trace(Dw),b=Dv[0,0])


def envelope(alphas,betas):
    """Exact lower envelope on r>=0; inputs are Fraction lists, h=index+1."""
    crossings={Rat(0)}
    for i in range(len(alphas)):
        for j in range(i):
            if betas[i]!=betas[j]:
                r=(alphas[j]-alphas[i])/(betas[i]-betas[j])
                if r>0: crossings.add(r)
    cuts=sorted(crossings)
    out=[]
    for i,left in enumerate(cuts):
        right=cuts[i+1] if i+1<len(cuts) else None
        mid=(left+right)/2 if right is not None else left+1
        costs=[a+b*mid for a,b in zip(alphas,betas)]
        winners=[j+1 for j,c in enumerate(costs) if c==min(costs)]
        if out and out[-1]['winners']==winners:
            out[-1]['right']=right
        else: out.append({'left':left,'right':right,'winners':winners})
    return out


def main():
    rng=np.random.default_rng(2026101303)
    max_error=0.; h2_error=0.; cases=0; unstable=[]; hvalues=set(); systems=0
    for trial in range(90):
        n=int(rng.integers(1,5)); m=int(rng.integers(1,3)); d=int(rng.integers(1,4))
        H=int(rng.choice([1,2,3,5,10,15]))
        A=rng.normal(size=(n,n)); A*=rng.uniform(.2,.82)/max(rho(A),1e-9)
        B=rng.normal(size=(n,m)); C=rng.normal(size=(d,n))
        F=(population_gain(A,B,C,np.eye(n),np.eye(d),H) if trial%2==0
           else rng.normal(size=(H*m,d))*.12)
        if rho(A+B@F[:m]@C)>=1: continue
        systems+=1
        Bw=rng.normal(size=(n,max(1,n-1))); Dv=rng.normal(size=(d,max(1,d-1)))
        for h in range(1,H+1):
            try: z=sign_matrices_h(A,B,C,F,h)
            except ValueError:
                unstable.append([trial,H,h]); continue
            hvalues.add(h)
            if h==1:
                assert np.linalg.norm(z['Dw'])==0 and np.linalg.norm(z['Dv'])==0
            if h==2:
                old=step2_sign_matrices(A,B,C,F)
                for k in ['Dw','Dv']:
                    h2_error=max(h2_error,np.linalg.norm(z[k]-old[k])/max(1.,np.linalg.norm(old[k])))
            for W,V in [(Bw@Bw.T,Dv@Dv.T),(np.eye(n),np.zeros((d,d))),
                        (np.zeros((n,n)),np.eye(d))]:
                val=compare_h(A,B,C,W,V,F,h)
                j1=independent_cost(A,B,C,W,V,F,1); jh=independent_cost(A,B,C,W,V,F,h)
                scale=max(1.,abs(j1),abs(jh)); expected=jh-j1
                err=max(abs(val['delta']-expected),abs(val['dual_delta']-expected))/scale
                max_error=max(max_error,err); cases+=1
    assert max_error<1e-9 and h2_error<1e-10
    # Baseline optimal/no measurement noise: nonnegative, with process bound.
    A=np.array([[.7,.2],[0.,.5]]); B=np.eye(2); C=np.eye(2); W=np.eye(2); V=np.zeros((2,2))
    S=solve_discrete_are(A,B,np.eye(2),np.eye(2)); K=-np.linalg.solve(np.eye(2)+S,S@A)
    F=np.vstack([K@np.linalg.matrix_power(A+B@K,j) for j in range(10)])
    reference=[]
    for h in range(1,11):
        val=compare_h(A,B,C,W,V,F,h); z=sign_matrices_h(A,B,C,F,h)
        om=np.zeros_like(W); bound=0.
        for j in range(1,h):
            om=A@om@A.T+W; bound+=np.trace(z['D']@K@om@K.T)/h
        assert val['delta']>=bound-1e-11
        reference.append({'h':h,'delta':val['delta'],'process_lower_bound':float(bound)})
    # A valid fixed predictor can have a non-contiguous stable horizon set.
    a=np.array([[.5]]); b=c=np.ones((1,1)); f=np.array([[0.],[1.],[-.625]])
    stab=[rho(maps(a,b,c,f,h)[h][0]) for h in range(1,4)]
    assert stab==[.5,1.25,0.]
    try: sign_matrices_h(a,b,c,f,2)
    except ValueError: rejected=True
    else: raise AssertionError('Unstable comparison must be rejected.')
    exact=[]
    A=rational_matrix([['1/2',1],[0,'3/4']]); C=rational_matrix([[1,0]])
    W=rational_matrix([[1,0],[0,1]]); V=rational_matrix([[1]])
    for beta in ['1','1/4']:
        B=rational_matrix([[beta],[1]]); F=exact_population(A,B,C,10)
        rows=[exact_h(A,B,C,F,h,W,V) for h in range(1,11)]
        process_rows=[exact_h(A,B,C,F,h,W,0*V) for h in range(1,11)]
        measurement_rows=[exact_h(A,B,C,F,h,0*W,V) for h in range(1,11)]
        for h,row in enumerate(rows,1):
            assert row['a']==h*(process_rows[h-1]['J']-process_rows[0]['J'])
            assert row['b']==h*(measurement_rows[h-1]['J']-measurement_rows[0]['J'])
        alphas=[r['a']/h for h,r in enumerate(rows,1)]
        betas=[r['b']/h for h,r in enumerate(rows,1)]
        env=envelope(alphas,betas)
        out=[]
        for row in env:
            out.append({'left':float(row['left']),'right':None if row['right'] is None else float(row['right']),
                        'winners':row['winners'],'left_exact':str(row['left']),
                        'right_exact':None if row['right'] is None else str(row['right'])})
        if beta=='1/4': assert rows[1]['J']<rows[2]['J']<rows[0]['J']
        # Independent float evaluator checks the exact values for every horizon.
        Af,Bf,Cf,Ff=[np.asarray(M,dtype=float) for M in (A,B,C,F)]
        for h,row in enumerate(rows,1):
            j=independent_cost(Af,Bf,Cf,np.eye(2),np.eye(1),Ff,h)
            assert abs(j-float(row['J']))<1e-9
        exact.append({'plant_beta':beta,'H':10,'all_ten_horizons_exact_stable':True,
                      'all_ten_cost_identities_exact':True,
                      'process_and_measurement_coefficients_independently_exact':True,
                      'rows':[{'h':h,**{k:float(v) for k,v in row.items()}} for h,row in enumerate(rows,1)],
                      'optimal_horizon_intervals_for_noise_ratio':out})
    print(json.dumps({'seed':2026101303,'random_trials':90,'stable_baseline_systems':systems,
        'validated_noise_horizon_cases':cases,'execution_lengths_tested':sorted(hvalues),
        'unstable_horizons_skipped_with_explicit_stability_failure':unstable,
        'maximum_scaled_cost_discrepancy':max_error,'maximum_h2_coefficient_discrepancy':h2_error,
        'h1_zero_identity_checked':True,'optimal_baseline_noise_bound':reference,
        'noncontiguous_stability_example':{'rho_h1_h2_h3':stab,'unstable_case_rejected':rejected},
        'exact_H10_examples':exact},indent=2))


if __name__=='__main__': main()
