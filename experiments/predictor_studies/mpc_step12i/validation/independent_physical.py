"""Independent exact physical cost, with newest-first histories and dual Lyapunov.

No production controller, population model, oracle augmentation or cost code is
imported.  Input F is interpreted in the declared oldest-first training order.
"""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov


def maps(config, p):
    A, B, C, W, V = (np.asarray(config[k], dtype=float) for k in ('A','B','C','W','V'))
    n=len(A); d=n+2*p-1
    T=np.zeros((d,d)); b=np.zeros((d,1)); G=np.zeros((d,n+1))
    T[:n,:n]=A; b[:n]=B; G[:n,:n]=np.eye(n)
    # newest observation, then successively older observations
    T[n,:n]=(C@A)[0]; b[n]=(C@B)[0]; G[n,:n]=C[0]; G[n,n]=1
    for i in range(1,p): T[n+i,n+i-1]=1
    # newest past input, then successively older inputs
    if p>1:
        b[n+p]=1
        for i in range(1,p-1): T[n+p+i,n+p+i-1]=1
    Q0=np.zeros((n+1,n+1)); Q0[:n,:n]=W; Q0[n,n]=V.item()
    Q=G@Q0@G.T
    Z=np.zeros((2*p-1,d))
    for i in range(p): Z[i,n+p-1-i]=1
    for i in range(p-1): Z[p+i,n+2*p-2-i]=1
    y=np.zeros((1,d)); y[0,n]=1
    return T,b,Q,Z,y


def cost(config,F,p,h):
    T,b,Q,Z,y=maps(config,p);d=len(T)
    M=np.eye(d);N=np.zeros((d,d));R=np.zeros((d,d));noise_cost=0.
    for j in range(h):
        u=np.asarray(F[j:j+1],dtype=float)@Z
        R+=(y@M).T@(y@M)+u.T@u
        noise_cost+=(y@N@y.T).item()
        M=T@M+b@u
        N=T@N@T.T+Q
    rho=float(max(abs(np.linalg.eigvals(M))))
    if rho>=1:
        return dict(stable=False,rho=rho,J=None)
    # Adjoint equation rather than production's stationary covariance equation.
    P=solve_discrete_lyapunov(M.T,R)
    P=(P+P.T)/2
    J=float((np.trace(P@N)+noise_cost)/h)
    res=float(np.linalg.norm(P-M.T@P@M-R)/max(1.,np.linalg.norm(P),np.linalg.norm(R)))
    return dict(stable=True,rho=rho,J=J,adjoint_residual=res)
