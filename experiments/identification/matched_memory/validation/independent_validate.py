"""Independent Step13 planner and chunk-boundary Gaussian audit.

The audit uses no production phase map, evaluate, or planner inside its cost
calculation. Physical-time linear expressions are unrolled over one chunk on
[x_start, xi_start, w_0,v_0,...,w_(h-1),v_(h-1)].
"""
from pathlib import Path
import json,sys
import numpy as np
from scipy.linalg import block_diag,solve_discrete_lyapunov
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'theory'))
sys.path.insert(0,str(ROOT/'identification'))
BASE = Path(__file__).resolve().parents[3] / 'predictor_studies' / 'mpc_step11' / 'experiment'
sys.path.insert(0,str(BASE))
import controller,innovations_id,step11_core


def independent_plan(model,H=10,terminal=None):
    A,B,C=(np.asarray(model[k],float) for k in ('A','B','C'))
    n=len(A)
    state=np.c_[np.eye(n),np.zeros((n,H))]
    predicted=[]
    for j in range(H):
        if j:state=A@state
        state[:,n+j:n+j+1]+=B
        predicted.append(C@state)
    Y=np.vstack(predicted)
    weight=Y.T@Y
    weight[n:,n:]+=np.eye(H)
    if terminal is not None:weight+=state.T@terminal@state
    F=-np.linalg.solve(weight[n:,n:],weight[n:,:n])
    return F


def independent_cost(plant,model,memory,h,H=10,terminal=None):
    A,B,C,W,V=(np.asarray(plant[k],float) for k in ('A','B','C','W','V'))
    Ah,Bh,Ch,K=(np.asarray(model[k],float) for k in ('A','B','C','K'))
    n,m=len(A),len(Ah);d0=n+m;d=d0+h*(n+1)
    F=independent_plan(model,H,terminal)
    x=np.zeros((n,d));x[:,:n]=np.eye(n)
    xi=np.zeros((m,d))
    if memory=='carry':xi[:,n:d0]=np.eye(m)
    elif memory!='reset':raise ValueError(memory)
    weights=[]
    for j in range(h):
        noise_start=d0+j*(n+1)
        v=np.zeros((1,d));v[0,noise_start+n]=1.
        w=np.zeros((n,d));w[:,noise_start:noise_start+n]=np.eye(n)
        y=C@x+v
        eta=(Ah-K@Ch)@xi+K@y
        if j==0:plan=F[:h]@eta
        u=plan[j:j+1]
        weights.append(y.T@y+u.T@u)
        x=A@x+B@u+w
        xi=eta+Bh@u
    endpoint=np.vstack((x,xi));M=endpoint[:,:d0];N=endpoint[:,d0:]
    Q=block_diag(*([block_diag(W,V)]*h))
    rho=float(max(abs(np.linalg.eigvals(M))))
    if rho>=1:return dict(stable=False,rho=rho,J=None)
    Sigma=solve_discrete_lyapunov(M,N@Q@N.T)
    Sigma=(Sigma+Sigma.T)/2
    allcov=block_diag(Sigma,Q)
    phases=[float(np.trace(L@allcov)) for L in weights]
    return dict(stable=True,rho=rho,J=float(np.mean(phases)),phase_costs=phases,
                residual=float(np.linalg.norm(Sigma-M@Sigma@M.T-N@Q@N.T)),
                F=F)


def similarity(model,T):
    A,B,C,K=(np.asarray(model[k]) for k in ('A','B','C','K'))
    Ti=np.linalg.inv(T)
    return dict(A=T@A@Ti,B=T@B,C=C@Ti,K=T@K)


def validate_one(plant,model,label,H=10,terminal=None):
    out=[]
    F=independent_plan(model,H,terminal)
    Fp=controller.planner(model['A'],model['B'],model['C'],H,terminal)
    ferr=float(np.max(abs(F-Fp)))
    assert ferr<1e-9
    for memory in ('reset','carry'):
        for h in (1,2,3,10):
            a=independent_cost(plant,model,memory,h,H,terminal)
            p=controller.evaluate(plant,model,memory,h,H,terminal)
            assert a['stable']==p['stable']
            rhoerr=abs(a['rho']-p['rho'])
            assert rhoerr<1e-6 # repeated poles have square-root roundoff sensitivity
            err=None if not a['stable'] else abs(a['J']-p['J'])/max(1.,abs(a['J']))
            if err is not None:assert err<1e-9
            out.append(dict(plant=plant['name'],model=label,memory=memory,h=h,
                            planner_max_error=ferr,rho_error=rhoerr,relative_cost_error=err,stable=a['stable']))
    return out


def oracle_audit():
    rows=[];simrows=[];poprows=[]
    for plant in step11_core.plants():
        oracle=controller.oracle_model(plant)
        rows+=validate_one(plant,oracle,'oracle')
        rows+=validate_one(plant,oracle,'oracle_terminal',terminal=oracle['terminal'])
        pop=innovations_id.population(plant)
        rows+=validate_one(plant,pop,'population_q20')
        # Coordinate invariance checks for the entire learned realization/planner.
        T=np.array([[1.2,.3],[-.1,.7]])
        transformed=similarity(pop,T)
        for memory in ('reset','carry'):
            for h in (1,2):
                a=independent_cost(plant,pop,memory,h)
                b=independent_cost(plant,transformed,memory,h)
                err=abs(a['J']-b['J'])/max(1.,abs(a['J']))
                assert err<1e-10
                simrows.append(dict(plant=plant['name'],memory=memory,h=h,relative_cost_error=err))
        # Population moment construction independently from a stationary joint
        # [x,u,y] covariance and pairwise time propagation.
        A,B,C,W,V=(np.asarray(plant[k],float) for k in ('A','B','C','W','V'))
        P=solve_discrete_lyapunov(A,W+B@B.T)
        q=20
        def cov(v1,t1,v2,t2):
            if t1<t2:return cov(v2,t2,v1,t1)
            k=t1-t2
            if v1=='u':return float(k==0 and v2=='u')
            if v2=='u':return 0. if k==0 else float((C@np.linalg.matrix_power(A,k-1)@B).item())
            return float((C@np.linalg.matrix_power(A,k)@P@C.T).item()+(V.item() if k==0 else 0))
        items=[('y',-j) for j in range(1,q+1)]+[('u',-j) for j in range(1,q+1)]
        G=np.array([[cov(*v,*w) for w in items] for v in items])
        g=np.array([cov('y',0,*v) for v in items])
        gp,cp,var=innovations_id.population_moments(plant)
        err=max(float(np.max(abs(G-gp))),float(np.max(abs(g-cp))))
        assert err<1e-12
        poprows.append(dict(plant=plant['name'],population_moment_max_error=err))
    result=dict(status='passed',controller_comparisons=len(rows),coordinate_comparisons=len(simrows),
        max_relative_cost_error=max(r['relative_cost_error'] or 0 for r in rows),
        max_rho_error=max(r['rho_error'] for r in rows),
        max_planner_error=max(r['planner_max_error'] for r in rows),
        rows=rows,similarity_checks=simrows,population_moment_checks=poprows)
    return result


def jsonable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
    if isinstance(x,dict):return {k:jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    return x

if __name__=='__main__':
    result=oracle_audit()
    target=ROOT/'validation/independent_population_audit.json'
    target.write_text(json.dumps(jsonable(result),indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','similarity_checks','population_moment_checks')},indent=2))
