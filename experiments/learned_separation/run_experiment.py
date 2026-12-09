"""Frozen full direct-predictor experiment. Fitting accepts only observed data."""
from pathlib import Path
import json, hashlib, time, platform, sys
import numpy as np
import scipy
from scipy.linalg import solve_discrete_lyapunov, solve
from scipy.signal import lfilter

BASE=Path(__file__).resolve().parent
PROTO=json.loads((BASE/'protocol.json').read_text())
H=PROTO['prediction_horizon']; BUDGETS=PROTO['training']['raw_transition_budgets']
REPS=PROTO['training']['replications']; NMAX=max(BUDGETS)
A=np.array([[.5,10.],[0.,.5]]); B=np.array([[0.],[1.]]); C=np.array([[1.,0.]])
W=np.eye(2); V=1.; RU=1.
ARMS=['current_h1','current_h2','current_half_h1','memory_h1']


def population():
    cov=solve_discrete_lyapunov(A,W+RU*(B@B.T))
    O=np.vstack([C@np.linalg.matrix_power(A,j+1) for j in range(H)])
    T=np.zeros((H,H))
    for j in range(H):
        for i in range(j+1): T[j,i]=(C@np.linalg.matrix_power(A,j-i)@B).item()
    R=np.array([[(C@cov@C.T).item()+V,(C@A@cov@C.T).item(),0.],
                [(C@A@cov@C.T).item(),(C@cov@C.T).item()+V,0.],[0.,0.,RU]])
    K=np.column_stack([cov@C.T,A@cov@C.T,B*RU])
    L1=cov@C.T/R[0,0]; L2=solve(R,K.T,assume_a='pos').T
    return cov,np.column_stack([O@L1,T]),np.column_stack([O@L2,T])


def planner(G,p):
    Gz=G[:,:p]; Gu=G[:,p:]
    return -solve(np.eye(H)+Gu.T@Gu,Gu.T@Gz,assume_a='pos')


def covariance(M,N):
    rho=float(np.max(np.abs(np.linalg.eigvals(M))))
    if abs(rho-1.)<=1e-12: return None,rho,'unresolved'
    if rho>=1: return None,rho,'unstable'
    S=solve_discrete_lyapunov(M,N); S=(S+S.T)/2
    residual=np.linalg.norm(S-M@S@M.T-N)/max(1.,np.linalg.norm(S),np.linalg.norm(N))
    if not np.isfinite(S).all() or residual>1e-8 or np.linalg.eigvalsh(S).min() < -1e-8*max(1.,np.linalg.norm(S)):
        return None,rho,'unresolved'
    return S,rho,'stable'


def evaluate_current(F,h=1,scale=1.):
    f0=float(F[0,0])*scale
    if h==1:
        M=A+B*f0@C
        S,rho,status=covariance(M,W+V*f0*f0*(B@B.T))
        J=(1+f0*f0)*((C@S@C.T).item()+V) if S is not None else np.inf
    else:
        f1=float(F[1,0]); L=A+B*f0@C
        E=A@B*f0+B*f1; M=A@L+B*f1@C
        N=A@W@A.T+W+V*(E@E.T)
        S,rho,status=covariance(M,N)
        if S is None:J=np.inf
        else:
            y0=(C@S@C.T).item()+V
            Sphase=L@S@L.T+W+V*f0*f0*(B@B.T)
            y1=(C@Sphase@C.T).item()+V
            J=((1+f0*f0+f1*f1)*y0+y1)/2
    return float(J),rho,status


def evaluate_memory(F):
    f0,f1,f2=F[0]
    K=np.array([[f0,0.,f1,f2]])
    M=np.zeros((4,4));M[:2,:2]=A;M[:2,:]+=B@K;M[2,0]=1;M[3,:]=K
    G=np.zeros((4,3));G[:2,:2]=np.eye(2);G[:2,2]=(B*f0).ravel();G[2,2]=1;G[3,2]=f0
    S,rho,status=covariance(M,G@G.T)
    Q=np.diag([1.,0.,0.,0.])+K.T@K
    J=np.trace(Q@S)+V*(1+f0*f0) if S is not None else np.inf
    return float(J),rho,status


def generate(rep,cov):
    rng=np.random.default_rng(np.random.SeedSequence([PROTO['training']['master_seed'],rep]))
    initial=rng.multivariate_normal(np.zeros(2),cov)
    u=rng.standard_normal(NMAX)
    w1=rng.standard_normal(NMAX);w2=rng.standard_normal(NMAX);v=rng.standard_normal(NMAX+1)
    z=np.empty(NMAX+1);x=np.empty(NMAX+1);z[0]=initial[1];x[0]=initial[0]
    z[1:]=lfilter([1.],[1.,-.5],u+w2,zi=[.5*z[0]])[0]
    x[1:]=lfilter([1.],[1.,-.5],10*z[:-1]+w1,zi=[.5*x[0]])[0]
    return u,x+v


def design(u,y):
    # A row centered at t consumes only y through t+H and u through t+H-1.
    n=len(u)-H;t=np.arange(1,n+1)
    futures=np.lib.stride_tricks.sliding_window_view(u,H)[1:n+1]
    targets=np.lib.stride_tricks.sliding_window_view(y[2:],H)
    assert targets.shape==(n,H)
    Z=np.column_stack([y[t],y[t-1],u[t-1],futures])
    return Z,targets


def fit_from_moments(ZZ,ZY,indices):
    Gram=ZZ[np.ix_(indices,indices)];Cross=ZY[indices,:]
    scales=np.sqrt(np.diag(Gram));Gscaled=Gram/scales[:,None]/scales[None,:]
    eig=np.linalg.eigvalsh(Gscaled);cond=float(eig[-1]/eig[0])
    if eig[0]<=0 or cond>1e12:raise np.linalg.LinAlgError('unresolved regression rank')
    beta=solve(Gscaled,Cross/scales[:,None],assume_a='pos')/scales[:,None]
    return beta.T,cond


def main():
    (BASE / "outputs/data").mkdir(parents=True, exist_ok=True)
    (BASE / "outputs/results").mkdir(parents=True, exist_ok=True)
    # Validate the frozen protocol checksum before generating any dataset.
    digest=hashlib.sha256((BASE/'protocol.json').read_bytes()).hexdigest()
    assert digest==(BASE/'protocol.sha256').read_text().split()[0]
    started=time.time(); cov,G10,G20=population();F10=planner(G10,1);F20=planner(G20,3)
    pops={'current_h1':evaluate_current(F10),'current_h2':evaluate_current(F10,2),
          'current_half_h1':evaluate_current(F10,scale=.5),'memory_h1':evaluate_memory(F20)}
    expected=[394.27741150600053,234.52256788298848,244.50021004864738,203.7241524046789]
    assert np.allclose([pops[k][0] for k in ARMS],expected,rtol=1e-12,atol=1e-10)
    (BASE/'outputs/results/population.json').write_text(json.dumps({'cost_rho_status':pops,'F_current':F10.tolist(),'F_memory':F20.tolist()},indent=2))
    print('Population validation passed; starting frozen 200-replication run.',flush=True)
    all_u=np.lib.format.open_memmap(BASE/'outputs/data/training_inputs.npy',mode='w+',dtype='float64',shape=(REPS,NMAX))
    all_y=np.lib.format.open_memmap(BASE/'outputs/data/training_outputs.npy',mode='w+',dtype='float64',shape=(REPS,NMAX+1))
    costs=np.full((REPS,len(BUDGETS),4),np.inf);rhos=np.full_like(costs,np.nan)
    statuses=np.full(costs.shape,'fit_failed',dtype='<U12')
    g1=np.full((REPS,len(BUDGETS),H,H+1),np.nan);g2=np.full((REPS,len(BUDGETS),H,H+3),np.nan)
    f1=np.full((REPS,len(BUDGETS),H,1),np.nan);f2=np.full((REPS,len(BUDGETS),H,3),np.nan)
    conditions=np.full((REPS,len(BUDGETS),2),np.nan);errors=[]
    idx1=np.r_[0,np.arange(3,3+H)];idx2=np.arange(3+H)
    for rep in range(REPS):
        u,y=generate(rep,cov);all_u[rep]=u;all_y[rep]=y
        Z,Y=design(u,y);ZZ=np.zeros((H+3,H+3));ZY=np.zeros((H+3,H));previous=0
        for bi,N in enumerate(BUDGETS):
            n=N-H;Znew=Z[previous:n];Ynew=Y[previous:n]
            ZZ+=Znew.T@Znew;ZY+=Znew.T@Ynew;previous=n
            try:
                g1[rep,bi],conditions[rep,bi,0]=fit_from_moments(ZZ,ZY,idx1)
                f1[rep,bi]=planner(g1[rep,bi],1)
                for ai,h,scale in [(0,1,1.),(1,2,1.),(2,1,.5)]:
                    costs[rep,bi,ai],rhos[rep,bi,ai],statuses[rep,bi,ai]=evaluate_current(f1[rep,bi],h,scale)
            except Exception as exc: errors.append({'rep':rep,'N':N,'fit':'current','error':repr(exc)})
            try:
                g2[rep,bi],conditions[rep,bi,1]=fit_from_moments(ZZ,ZY,idx2)
                f2[rep,bi]=planner(g2[rep,bi],3)
                costs[rep,bi,3],rhos[rep,bi,3],statuses[rep,bi,3]=evaluate_memory(f2[rep,bi])
            except Exception as exc:errors.append({'rep':rep,'N':N,'fit':'memory','error':repr(exc)})
        if (rep+1)%25==0:print(f'Completed {rep+1}/{REPS} paired datasets; elapsed {time.time()-started:.1f}s',flush=True)
    all_u.flush();all_y.flush()
    np.savez_compressed(BASE/'outputs/results/fits_and_costs.npz',budgets=BUDGETS,arms=ARMS,costs=costs,rhos=rhos,statuses=statuses,G_current=g1,G_memory=g2,F_current=f1,F_memory=f2,conditions=conditions,G_population_current=G10,G_population_memory=G20)
    (BASE/'outputs/results/run_metadata.json').write_text(json.dumps({'protocol_sha256':digest,'replications':REPS,'budgets':BUDGETS,'elapsed_seconds':time.time()-started,'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'errors':errors},indent=2))
    print('Complete; all outcomes and raw observed training data saved.',flush=True)

if __name__=='__main__':main()
