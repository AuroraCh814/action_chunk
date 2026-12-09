"""Independent physical-buffer validation of Step 4A, not history ordering.

Run from source bundle: python validate_step4a.py > step4a_validation.json
Requires history_cost.py, preserved validate_step3.py/validate_step2.py,
NumPy and SciPy. The reference uses pre-measurement buffers and current
v_t; the theorem implementation uses post-measurement state and v_(t+1).
"""
import json
import sys
from fractions import Fraction as Rat
from pathlib import Path
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as lyap,block_diag
from history_cost import augment,initial_covariance_zero_padding,lift,finite_cost,stationary_cost,comparison,rho

here=Path(__file__).resolve().parent
if not (here/'validate_step3.py').exists():
    sys.path.insert(0,str(here.parent/'mpc_step3'))
    sys.path.insert(0,str(here.parent/'mpc_step2'))
from validate_step3 import sign_matrices_h as p1_sign
from validate_step2 import rational_matrix,exact_lyap


def error(a,b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b))/max(1.,np.linalg.norm(b)))


def literal_step(A,B,C,p,F,h,j,state,noise):
    """Actual pre-measurement state [x; past_y; past_u; held_z]."""
    n,m,d=A.shape[0],B.shape[1],C.shape[0]; r=p-1
    ny=r*d; nu=r*m
    x=state[:n]; ys=state[n:n+ny]; us=state[n+ny:n+ny+nu]
    held=state[n+ny+nu:]; w=noise[:n]; v=noise[n:]
    y=C@x+v
    z=np.concatenate((ys,y,us))
    if j==0: held=z
    u=F[j*m:(j+1)*m]@held
    nxtx=A@x+B@u+w
    nxty=np.concatenate((ys[d:],y)) if r else np.zeros(0)
    nxtu=np.concatenate((us[m:],u)) if r else np.zeros(0)
    return np.concatenate((nxtx,nxty,nxtu,held)),np.concatenate((y,u)),np.concatenate((x,ys,y,us))


def reference_maps(A,B,C,p,F,h,j):
    n,m,d=A.shape[0],B.shape[1],C.shape[0]
    q=p*d+(p-1)*m; size=n+(p-1)*(d+m)+q
    zero=np.zeros(size); noisezero=np.zeros(n+d)
    sb=[literal_step(A,B,C,p,F,h,j,x,noisezero) for x in np.eye(size)]
    nb=[literal_step(A,B,C,p,F,h,j,zero,e) for e in np.eye(n+d)]
    return tuple(np.column_stack([z[k] for z in group]) for k in range(3) for group in (sb,nb))


def reference_stationary(A,B,C,W,V,p,F,h,method=None):
    data=[reference_maps(A,B,C,p,F,h,j) for j in range(h)]
    size=data[0][0].shape[0]; Noise=block_diag(W,V)
    Phi=np.eye(size); Q=np.zeros((size,size)); R=np.zeros_like(Q); const=0.
    for T,L,O,D,P,N in data:
        R+=Phi.T@O.T@O@Phi
        const+=float(np.trace(O@Q@O.T+D@Noise@D.T))
        Phi,Q=T@Phi,T@Q@T.T+L@Noise@L.T
    rr=rho(Phi)
    if rr>=1: return dict(stable=False,rho=rr,J=None)
    Sigma=lyap(Phi,Q,method=method)
    J=float((np.trace(R@Sigma)+const)/h)
    covs=[]; Pnow=Sigma.copy()
    for T,L,O,D,P,N in data:
        covs.append(P@Pnow@P.T+N@Noise@N.T)
        Pnow=T@Pnow@T.T+L@Noise@L.T
    return dict(stable=True,rho=rr,J=J,states=np.asarray(covs))


def initial_pre_basis(A,B,C,Bw,Dv,p,Sx,warm):
    """Generate consistent correlated histories through literal warmup."""
    n,m,d=A.shape[0],B.shape[1],C.shape[0]; r=p-1
    width=Sx.shape[1]+warm*(m+Bw.shape[1]+Dv.shape[1])
    X=np.zeros((n,width)); X[:,:Sx.shape[1]]=Sx
    Y=np.zeros((r*d,width)); U=np.zeros((r*m,width))
    off=Sx.shape[1]
    for _ in range(warm):
        v=np.zeros((d,width)); v[:,off:off+Dv.shape[1]]=Dv; off+=Dv.shape[1]
        u=np.zeros((m,width)); u[:,off:off+m]=np.eye(m); off+=m
        w=np.zeros((n,width)); w[:,off:off+Bw.shape[1]]=Bw; off+=Bw.shape[1]
        y=C@X+v
        if r:
            Y=np.vstack((Y[d:],y)); U=np.vstack((U[m:],u))
        X=A@X+B@u+w
    return np.vstack((X,Y,U))


def reference_finite(A,B,C,Bw,Dv,p,F,h,initial,T):
    n,m,d=A.shape[0],B.shape[1],C.shape[0]; r=p-1
    d0=initial.shape[1]; dw=Bw.shape[1]; dv=Dv.shape[1]
    width=d0+T*(dw+dv)
    b=np.zeros((initial.shape[0],width)); b[:,:d0]=initial
    X=b[:n]; Y=b[n:n+r*d]; U=b[n+r*d:]
    states=[]; outs=[]; acts=[]; total=0.; P0=None
    for t in range(T):
        y=C@X
        y[:,d0+T*dw+t*dv:d0+T*dw+(t+1)*dv]+=Dv
        z=np.vstack((Y,y,U)); R=np.vstack((X,z))
        if t==0: P0=R@R.T
        if t%h==0: plan=F@z
        u=plan[(t%h)*m:(t%h+1)*m]
        states.append(R@R.T); outs.append(y@y.T); acts.append(u@u.T)
        total+=float(np.sum(y*y)+np.sum(u*u))
        if r: Y=np.vstack((Y[d:],y)); U=np.vstack((U[m:],u))
        X=A@X+B@u
        X[:,d0+t*dw:d0+(t+1)*dw]+=Bw
    return dict(J=total/T,states=np.asarray(states),outputs=np.asarray(outs),actions=np.asarray(acts),P0=P0)


def exact_case():
    """Rational p=2,H=3 example: exact cost, residual and noise identities."""
    A=np.array([[.5]]); B=np.ones((1,1)); C=np.ones((1,1)); p=2
    F=rational_matrix([['-1/8','-1/4','1/16'],['1/16','-1/8','-1/16'],[0,'-1/16','1/32']])
    model=augment(A,B,C,p)
    aa,bb,gw,gv,z,o=[np.array([[Rat(float(v)) for v in row] for row in model[k]],dtype=object)
                      for k in ['A','B','Gw','Gv','Z','O']]
    W=rational_matrix([['3/2']]); V=rational_matrix([['2/3']])
    Xi=gw@W@gw.T+gv@V@gv.T; K=F[:1]@z; Ac=aa+bb@K
    size=aa.shape[0]; I=rational_matrix(np.eye(size,dtype=int).tolist())
    # Exact Lyapunov certificate S_stab>0 and S_stab-M' S_stab M=I.
    def pd(M):
        assert np.array_equal(M,M.T)
        L=M.copy()
        for j in range(L.shape[0]):
            if L[j,j]<=0: return False
            if j+1<L.shape[0]: L[j+1:,j+1:]-=np.outer(L[j+1:,j],L[j,j+1:])/L[j,j]
        return True
    stab=exact_lyap(Ac.T,I); assert pd(stab) and np.array_equal(stab-Ac.T@stab@Ac,I)
    S=exact_lyap(Ac.T,o.T@o+K.T@K); D=rational_matrix([[1]])+bb.T@S@bb
    E=bb.T@S@aa+D@K; J1=np.trace(S@Xi); Rn=K.T@D@K-K.T@E-E.T@K
    rows=[]
    for h in [1,2,3]:
        M=I.copy(); Om=0*I; phases=[]; Rx=0*I
        for j in range(h):
            Kj=F[j:j+1]@z; phases.append((M.copy(),Om.copy(),Kj))
            if j:
                U=Kj-K@M; Rx+=U.T@D@U+U.T@E@M+M.T@E.T@U
            M,Om=aa@M+bb@Kj,aa@Om@aa.T+Xi
        stable_cert=exact_lyap(M.T,I)
        assert pd(stable_cert) and np.array_equal(stable_cert-M.T@stable_cert@M,I)
        Sigma=exact_lyap(M,Om)
        Jh=sum(np.trace(o@(Mj@Sigma@Mj.T+Oj)@o.T)+np.trace(Kj@Sigma@Kj.T) for Mj,Oj,Kj in phases)/h
        delta=Rat(0)
        for Mj,Oj,Kj in phases[1:]:
            U=Kj-K@Mj; Pd=U@Sigma@U.T+K@Oj@K.T; Rd=Mj@Sigma@U.T-Oj@K.T
            delta+=np.trace(D@Pd)+2*np.trace(E@Rd)
        delta/=h
        Zh=exact_lyap(M.T,Rx); Cn=0*I
        for ell in range(h):
            Ap=np.linalg.matrix_power(aa,ell); Cn+=Ap.T@Zh@Ap
            if ell<h-1: Cn+=(h-1-ell)*Ap.T@Rn@Ap
        assert delta==Jh-J1 and np.trace(Cn@Xi)/h==delta
        rows.append({'h':h,'J_exact':str(Jh),'J':float(Jh),'delta_exact':str(delta),
                     'strict_Schur_Lyapunov_certificate':True,'identities_exact':True})
    return {'p':p,'H':3,'A':.5,'B':1.,'C':1.,'F':[[str(v) for v in row] for row in F],
            'purpose':'Identity and stability certificate only; no population history comparison',
            'rows':rows}


def main():
    rng=np.random.default_rng(2026101304)
    counts=dict(systems=0,finite_cases=0,non_schur_finite_cases=0,partial_chunks=0,
                shorter_than_chunk=0,warm_history_cases=0,stationary_cases=0,
                comparison_cases=0,p1_reductions=0,unstable_candidates=0)
    counts['reference_direct_solver_cross_checks']=0
    solver_checks=[]
    errors={k:0. for k in ['finite_cost','state_covariances','output_covariances','action_covariances',
                           'stationary_cost','stationary_covariances','comparison','noise_coefficients',
                           'p1_coefficients','p1_value_matrix','p1_covariance_structure','zero_control']}
    dims=[(1,1,1),(2,1,1),(3,2,2),(2,2,1)]
    for trial in range(40):
        n,m,d=dims[trial%len(dims)]; p=[1,2,4,6][(trial//4+trial)%4]; H=[1,2,4,7][(trial//3)%4]
        A=rng.normal(size=(n,n)); A*=([.55,.75,1.04,.65][trial%4])/max(rho(A),1e-9)
        B=rng.normal(size=(n,m)); C=rng.normal(size=(d,n)); model=augment(A,B,C,p)
        F=.08*rng.normal(size=(H*m,model['q']))/np.sqrt(model['q'])
        Bw=rng.normal(size=(n,max(1,n-1))); Dv=rng.normal(size=(d,max(1,d-1))); Sx=rng.normal(size=(n,n))
        if trial%7==0: Dv*=0
        if trial%7==1: Bw*=0
        W,V=Bw@Bw.T,Dv@Dv.T
        initial=initial_pre_basis(A,B,C,Bw,Dv,p,Sx,0 if trial%2==0 else 2*p+1)
        counts['systems']+=1
        for h in sorted(set([1,min(2,H),min(3,H),H])):
            got=stationary_cost(model,W,V,F,h); ref=reference_stationary(A,B,C,W,V,p,F,h)
            assert got['stable']==ref['stable']
            if not got['stable']: counts['unstable_candidates']+=1
            else:
                if error(got['J'],ref['J'])>1e-12:
                    direct=reference_stationary(A,B,C,W,V,p,F,h,method='direct')
                    counts['reference_direct_solver_cross_checks']+=1
                    direct_error=max(error(got['J'],direct['J']),error(got['states'],direct['states']))
                    assert direct_error<1e-9
                    solver_checks.append(dict(trial=trial,p=p,h=h,rho=got['rho'],J=got['J'],
                        default_scaled_cost_discrepancy=error(got['J'],ref['J']),
                        direct_scaled_cost_discrepancy=error(got['J'],direct['J']),
                        direct_scaled_covariance_discrepancy=error(got['states'],direct['states']),
                        note='Default reference retained; direct solve is a separate cross-check.'))
                counts['stationary_cases']+=1
                errors['stationary_cost']=max(errors['stationary_cost'],error(got['J'],ref['J']))
                errors['stationary_covariances']=max(errors['stationary_covariances'],error(got['states'],ref['states']))
            for T in sorted(set([1,max(1,h-1),2*h,2*h+1])):
                refT=reference_finite(A,B,C,Bw,Dv,p,F,h,initial,T)
                val=finite_cost(model,W,V,F,h,refT['P0'],T)
                counts['finite_cases']+=1; counts['non_schur_finite_cases']+=int(not got['stable'])
                counts['partial_chunks']+=int(T%h!=0); counts['shorter_than_chunk']+=int(T<h)
                counts['warm_history_cases']+=int(trial%2==1)
                for a,b in [('finite_cost','J'),('state_covariances','states'),('output_covariances','outputs'),('action_covariances','actions')]:
                    errors[a]=max(errors[a],error(val[b],refT[b]))
            baseline=stationary_cost(model,W,V,F,1)
            if got['stable'] and baseline['stable']:
                for WW,VV in [(W,V),(np.eye(n),np.zeros((d,d))),(np.zeros((n,n)),np.eye(d))]:
                    comp=comparison(model,WW,VV,F,h)
                    jh=reference_stationary(A,B,C,WW,VV,p,F,h)['J']
                    j1=reference_stationary(A,B,C,WW,VV,p,F,1)['J']
                    scale=max(1.,abs(jh),abs(j1))
                    errors['comparison']=max(errors['comparison'],abs(comp['delta']-(jh-j1))/scale)
                    errors['noise_coefficients']=max(errors['noise_coefficients'],abs(comp['coefficient_delta']-(jh-j1))/scale)
                    counts['comparison_cases']+=1
                if p==1:
                    old=p1_sign(A,B,C,F,h); new=comparison(model,W,V,F,h)
                    counts['p1_reductions']+=1
                    for k in ['Dw','Dv']: errors['p1_coefficients']=max(errors['p1_coefficients'],error(new[k],old[k]))
                    F0=F[:m]; Sold=old['S']
                    Sexpected=np.block([[A.T@Sold@A,A.T@Sold@B@F0],
                          [F0.T@B.T@Sold@A,np.eye(d)+F0.T@(np.eye(m)+B.T@Sold@B)@F0]])
                    errors['p1_value_matrix']=max(errors['p1_value_matrix'],error(new['S'],Sexpected))
                    Px=got['Sigma'][:n,:n]
                    Pexpected=np.block([[Px,Px@C.T],[C@Px,C@Px@C.T+V]])
                    errors['p1_covariance_structure']=max(errors['p1_covariance_structure'],error(got['Sigma'],Pexpected))
        if rho(A)<1:
            Fzero=np.zeros_like(F); expected=float(np.trace(C@lyap(A,W)@C.T+V))
            for h in sorted(set([1,H])):
                jj=stationary_cost(model,W,V,Fzero,h)['J']
                errors['zero_control']=max(errors['zero_control'],error(jj,expected))
    assert max(errors.values())<1e-9,errors
    exact=exact_case()
    print(json.dumps({'scope':'Step 4A only: arbitrary finite p and h, fixed gain; no history-ordering theorem',
                      'seed':2026101304,'counts':counts,'maximum_scaled_discrepancies':errors,
                      'numerical_solver_cross_checks':solver_checks,
                      'history_lengths_tested':[1,2,4,6],'prediction_horizons_tested':[1,2,4,7],
                      'exact_rational_example':exact},indent=2))


if __name__=='__main__': main()
