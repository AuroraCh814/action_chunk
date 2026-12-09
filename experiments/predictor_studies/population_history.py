"""Step 4B: comparable population direct predictors from a common iid regime.

Stable A, iid zero-mean training inputs with covariance R, process W,
measurement V, with R,V positive definite. Evaluation uses history_cost.py.
All histories are ordered [oldest observation,...,current; past inputs].
"""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov


def prediction_maps(A,B,C,H):
    d,m=C.shape[0],B.shape[1]
    O=np.vstack([C@np.linalg.matrix_power(A,j+1) for j in range(H)])
    T=np.zeros((H*d,H*m))
    for j in range(H):
        for ell in range(j+1):
            T[j*d:(j+1)*d,ell*m:(ell+1)*m]=C@np.linalg.matrix_power(A,j-ell)@B
    K=-np.linalg.solve(np.eye(H*m)+T.T@T,T.T@O)
    return O,T,K


def finite_filter(A,B,C,Ptr,W,V,p):
    """Linear projection of x_t on p observations and p-1 known inputs."""
    if not isinstance(p,(int,np.integer)) or p<1:
        raise ValueError('p must be a positive integer')
    n,m,d=A.shape[0],B.shape[1],C.shape[0]
    q=p*d+(p-1)*m
    L=np.zeros((n,q)); E=Ptr.copy(); gains=[]
    for i in range(p):
        K=np.linalg.solve(C@E@C.T+V,C@E).T
        J=np.eye(n)-K@C
        L=J@L; L[:,i*d:(i+1)*d]+=K
        E=J@E@J.T+K@V@K.T
        gains.append(K)
        if i<p-1:
            L=A@L; L[:,p*d+i*m:p*d+(i+1)*m]+=B
            E=A@E@A.T+W
    return L,(E+E.T)/2,gains


def population_predictor(A,B,C,R,W,V,p,H):
    if np.max(np.abs(np.linalg.eigvals(A)))>=1:
        raise ValueError('Stationary iid training regime requires Schur A.')
    np.linalg.cholesky(R); np.linalg.cholesky(V)
    Ptr=solve_discrete_lyapunov(A,B@R@B.T+W)
    L,E,gains=finite_filter(A,B,C,Ptr,W,V,p)
    O,T,K=prediction_maps(A,B,C,H)
    return dict(Ptr=Ptr,L=L,E=E,Gz=O@L,Gu=T,F=K@L,K=K,O=O,filter_gains=gains)


def history_embedding(p,m,d):
    """z_p = S z_(p+1), retaining the p most recent observations."""
    q=p*d+(p-1)*m; qp=(p+1)*d+p*m
    S=np.zeros((q,qp))
    S[:p*d,d:(p+1)*d]=np.eye(p*d)
    S[p*d:,(p+1)*d+m:]=np.eye((p-1)*m)
    return S


def common_cost_matrix(A,B,C,K,h):
    """Physical phase cost on [x_boundary; estimation error_boundary]."""
    n,m=A.shape[0],B.shape[1]
    Q=np.zeros((2*n,2*n)); L=np.zeros((n,n)); Ap=np.eye(n)
    for j in range(h):
        Kj=K[j*m:(j+1)*m]
        X=np.hstack((Ap+L,-L)); U=np.hstack((Kj,-Kj))
        Q+=X.T@C.T@C@X+U.T@U
        L=A@L+B@Kj; Ap=A@Ap
    return (Q+Q.T)/2


def error_boundary_covariance(model,L,Sigma):
    n=model['n']; X=np.zeros((n,model['size'])); X[:,:n]=np.eye(n)
    T=np.vstack((X,X-L@model['Z']))
    return T@Sigma@T.T
