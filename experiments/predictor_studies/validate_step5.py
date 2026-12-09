"""Independent timing, Riccati, and performance-identity checks for Step 5.

Run python validate_step5.py. This checks formulas; it does not certify
floating-point example inequalities with interval or rational arithmetic.
"""
import json
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
from step5_mechanism import HERE, oracle, plan_gain, evaluate, rho
from population_history import population_predictor
from validate_step4a import reference_stationary


def rel(a,b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b))/max(1.,np.linalg.norm(b)))


def backward_plan(A,B,C,H,terminal):
    """Conventional state-stage DP, independent of stacked prediction maps."""
    Q=C.T@C; m=B.shape[1]; P=terminal.copy(); gains=[]
    for j in range(H-1,-1,-1):
        K=-np.linalg.solve(np.eye(m)+B.T@P@B,B.T@P@A)
        gains.append(K)
        P=Q+A.T@P@A+A.T@P@B@K
    Phi=np.eye(A.shape[0]); rows=[]
    for K in gains[::-1]:
        rows.append(K@Phi); Phi=(A+B@K)@Phi
    return np.vstack(rows)


def literal_kf_step(A,B,C,L,plan,h,j,state,noise):
    """Before y_t: physical state, predicted filter mean, and stored plan."""
    n,m,d=A.shape[0],B.shape[1],C.shape[0]
    x=state[:n]; prior=state[n:2*n]; held=state[2*n:]
    w=noise[:n]; v=noise[n:]; y=C@x+v
    post=prior+L@(y-C@prior)
    if j==0: held=plan@post
    u=held[j*m:(j+1)*m]
    return np.r_[A@x+B@u+w,A@post+B@u,held],np.r_[y,u]


def reference_kf(A,B,C,W,V,plan,L,h):
    n,d=A.shape[0],C.shape[0]; size=2*n+plan.shape[0]
    N=block_diag(W,V); Phi=np.eye(size); Omega=np.zeros((size,size))
    R=np.zeros_like(Omega); const=0.
    for j in range(h):
        sb=[literal_kf_step(A,B,C,L,plan,h,j,e,np.zeros(n+d)) for e in np.eye(size)]
        nb=[literal_kf_step(A,B,C,L,plan,h,j,np.zeros(size),e) for e in np.eye(n+d)]
        M=np.column_stack([x[0] for x in sb]); G=np.column_stack([x[0] for x in nb])
        O=np.column_stack([x[1] for x in sb]); D=np.column_stack([x[1] for x in nb])
        R+=Phi.T@O.T@O@Phi
        const+=np.trace(O@Omega@O.T+D@N@D.T)
        Phi,Omega=M@Phi,M@Omega@M.T+G@N@G.T
    rr=rho(Phi)
    if rr>=1:return dict(stable=False,rho=rr,J=None)
    P=solve_discrete_lyapunov(Phi,Omega)
    return dict(stable=True,rho=rr,J=float((np.trace(R@P)+const)/h))


def main():
    rng=np.random.default_rng(2026101405)
    errors={k:0. for k in ['finite_history_cost','kf_cost','finite_plan','riccati_plan',
                          'performance_identity','decomposition','kf_error','orthogonality',
                          'posterior_mse_split','riccati_residual','filter_residual','ideal_formula']}
    counts=dict(systems=0,cost_checks=0,unstable_cases=0)
    configs=[]
    for t in range(12):
        n,m,d=[(1,1,1),(2,1,1),(3,2,2)][t%3]
        A=rng.normal(size=(n,n)); A*=([.3,.6,.9][t%3])/rho(A)
        B=rng.normal(size=(n,m)); C=rng.normal(size=(d,n))
        ww=rng.normal(size=(n,n)); vv=rng.normal(size=(d,d))
        W=ww@ww.T+.1*np.eye(n); V=vv@vv.T+.2*np.eye(d)
        configs.append((A,B,C,W,V,5,'random'))
    configs+=[(np.array([[.5,1.],[0.,.75]]),np.array([[.25],[1.]]),np.array([[1.,0.]]),np.eye(2),np.eye(1),10,'certified'),
              (np.array([[.75,1.],[0.,.75]]),np.array([[0.],[1.]]),np.array([[1.,0.]]),np.eye(2),np.eye(1),10,'pilot_population'),
              (np.array([[.5]]),np.array([[1.]]),np.array([[0.]]),np.eye(1),np.eye(1),5,'zero_output'),
              (np.array([[.5]]),np.array([[1.]]),np.array([[1.]]),np.zeros((1,1)),np.eye(1),5,'zero_process')]
    for A,B,C,W,V,H,name in configs:
        n,m=A.shape[0],B.shape[1]; o=oracle(A,B,C,W,V)
        errors['riccati_residual']=max(errors['riccati_residual'],rel(o['P'],C.T@C+A.T@o['P']@A+A.T@o['P']@B@o['K']))
        errors['filter_residual']=max(errors['filter_residual'],rel(o['Z'],A@o['E']@A.T+W))
        for planner in ['finite','riccati']:
            plan=plan_gain(A,B,C,H,o,planner)
            dp=backward_plan(A,B,C,H,C.T@C if planner=='finite' else o['P'])
            errors[planner+'_plan']=max(errors[planner+'_plan'],rel(plan,dp))
            for p in [1,4,None]:
                # Deliberately mismatch training and deployment in random checks.
                Wtr=W if name!='random' else W*1.4
                Vtr=V if name!='random' else V*.6
                g=None if p is None else population_predictor(A,B,C,np.eye(m),Wtr,Vtr,p,H)
                for h in [1,2,H]:
                    r=evaluate(A,B,C,W,V,plan,o,h,p,None if g is None else g['L'])
                    ref=reference_kf(A,B,C,W,V,plan,o['L'],h) if p is None else reference_stationary(A,B,C,W,V,p,plan@g['L'],h)
                    assert r['stable']==ref['stable']
                    if not r['stable']:
                        counts['unstable_cases']+=1;continue
                    key='kf_cost' if p is None else 'finite_history_cost'
                    errors[key]=max(errors[key],rel(r['J'],ref['J']))
                    errors['performance_identity']=max(errors['performance_identity'],r['performance_identity_error']/max(1.,r['J']))
                    errors['decomposition']=max(errors['decomposition'],r['decomposition_error']/max(1.,r['J']))
                    errors['kf_error']=max(errors['kf_error'],r['kf_error_relative_residual'])
                    errors['orthogonality']=max(errors['orthogonality'],r['orthogonality_residual'])
                    errors['posterior_mse_split']=max(errors['posterior_mse_split'],rel(r['deployed_estimation_mse'],np.trace(o['E'])+r['estimator_mismatch_mse']))
                    if p is None and planner=='riccati':
                        errors['ideal_formula']=max(errors['ideal_formula'],rel(r['J'],o['J']+r['missed']))
                    if name=='zero_output': assert abs(r['J']-np.trace(V))<1e-12
                    assert min(r['decision'],r['missed'],r['gap'])>-1e-8
                    counts['cost_checks']+=1
        counts['systems']+=1
    assert max(errors.values())<1e-8,errors
    result=dict(seed=2026101405,counts=counts,max_scaled_errors=errors,
                method='Independent pre-measurement physical buffers; literal Kalman update; backward DP; Gaussian optimality identities.',
                exact_arithmetic_certificate=False)
    (HERE/'step5_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
