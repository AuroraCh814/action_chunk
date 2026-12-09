"""Independent second-order expansion using physical states and Cholesky solves.

No production planner derivative, decision-output augmentation or expansion
function is used. All quantities are in the newest-first physical realization.
"""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, cho_factor, cho_solve, block_diag
from independent_physical import maps

def sym(X): return (X+X.T)/2
def sc(X): return float(np.asarray(X).item())

def geometry(config,p,pop):
    G=np.asarray(pop['population']['G']);F=np.asarray(pop['population']['F'])
    T,b,Xi,Z,y=maps(config,p)
    M=T+b@F[:1]@Z
    Sigma=sym(solve_discrete_lyapunov(M,Xi))
    cost=y.T@y+(F[:1]@Z).T@(F[:1]@Z)
    P=sym(solve_discrete_lyapunov(M.T,cost))
    w=F[:1]@Z+b.T@P@M
    q=2*p-1;U=G[:,q:];Zpred=G[:,:q]
    return dict(G=G,F=F,U=U,Zpred=Zpred,q=q,T=T,b=b,Xi=Xi,Z=Z,y=y,M=M,Sigma=Sigma,
                P=P,w=w,g=2*w@Sigma@Z.T,r=1+sc(b.T@P@b),
                J0=sc(np.trace(P@Xi)),Phi=block_diag(np.asarray(pop['Gamma']),np.eye(10)),
                K0=np.eye(10)+U.T@U)

def evaluate(g,dgram,dscore):
    cf=cho_factor(g['Phi'],lower=True)
    E1=cho_solve(cf,dscore.T).T
    E2=-cho_solve(cf,(E1@dgram).T).T
    q=g['q'];U=g['U'];Z0=g['Zpred'];F0=g['F']
    a,b=E1[:,:q],E1[:,q:];c,d=E2[:,:q],E2[:,q:]
    K1=U.T@b+b.T@U
    K2g=U.T@d+d.T@U
    K2p=b.T@b
    B1=U.T@a+b.T@Z0
    B2g=U.T@c+d.T@Z0
    B2p=b.T@a
    kf=cho_factor(g['K0'],lower=True)
    F1=-cho_solve(kf,B1+K1@F0)
    F2g=-cho_solve(kf,B2g+K2g@F0)
    F2p=-cho_solve(kf,B2p+K2p@F0+K1@F1)
    f1=F1[:1];L1=f1@g['Z'];M1=g['b']@L1
    S1=sym(solve_discrete_lyapunov(g['M'],M1@g['Sigma']@g['M'].T+g['M']@g['Sigma']@M1.T))
    out=dict(linear=sc(g['g']@f1.T),gram=sc(g['g']@F2g[:1].T),
             planner=sc(g['g']@F2p[:1].T),covariance=2*sc(g['w']@S1@L1.T),
             energy=g['r']*sc(L1@g['Sigma']@L1.T),F1=F1,F2=F2g+F2p,
             first_covariance=S1)
    out['quadratic']=sum(out[k] for k in ['gram','planner','covariance','energy'])
    out['Jcenter']=g['J0']+out['linear']+out['quadratic']
    return out
