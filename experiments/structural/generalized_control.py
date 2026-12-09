"""Step17B.3 general-B population predictors and stationary cost evaluation."""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

C=np.array([[1.,0.]])
W=np.eye(2)
V=1.
H=10

def scalar(x): return float(np.asarray(x).reshape(-1)[0])

def stationary(M,Q):
    rho=float(max(abs(np.linalg.eigvals(M))))
    if rho>=1.: return None,rho,None
    S=solve_discrete_lyapunov(M,Q); S=(S+S.T)/2
    residual=float(np.linalg.norm(S-M@S@M.T-Q)/max(1.,np.linalg.norm(S)))
    if np.linalg.eigvalsh(S).min() < -1e-8*max(1.,np.linalg.norm(S)):
        raise ValueError('nonpositive stationary covariance')
    return S,rho,residual

def predictors(A,B):
    Sigma=solve_discrete_lyapunov(A,W+B@B.T)
    sy=scalar(C@Sigma@C.T)+V
    lag=scalar(C@A@Sigma@C.T)
    yu=scalar(C@B)
    ZZ=np.array([[sy,lag,yu],[lag,sy,0.],[yu,0.,1.]])
    XZ=np.column_stack((Sigma@C.T,A@Sigma@C.T,B))
    L1=Sigma@C.T/sy
    L3=np.linalg.solve(ZZ,XZ.T).T
    O=np.vstack([C@np.linalg.matrix_power(A,i+1) for i in range(H)])
    Gu=np.zeros((H,H))
    for i in range(H):
        for j in range(i+1):Gu[i,j]=scalar(C@np.linalg.matrix_power(A,i-j)@B)
    G1=O@L1;G3=O@L3
    F1=-np.linalg.solve(np.eye(H)+Gu.T@Gu,Gu.T@G1)
    F3=-np.linalg.solve(np.eye(H)+Gu.T@Gu,Gu.T@G3)
    return F1,F3,dict(exploration_covariance=Sigma,history_covariance=ZZ,
        state_history_cross_covariance=XZ,Gu=Gu,Gz_current=G1,Gz_memory=G3,
        F_current=F1,F_memory=F3)

def static_cost(A,B,k):
    M=A+(B*k)@C;Q=W+(B*k)@(B*k).T*V
    S,rho,res=stationary(M,Q)
    J=float('inf') if S is None else (1+k*k)*(scalar(C@S@C.T)+V)
    return J,rho,res,dict(M=M,Q=Q,Sigma=S,k=k)

def chunk_cost(A,B,f0,f1):
    L1=A+(B*f0)@C;L2=A@L1+(B*f1)@C
    sensor=A@B*f0+B*f1
    Q2=W+A@W@A.T+sensor@sensor.T*V
    S,rho,res=stationary(L2,Q2)
    if S is None:return float('inf'),rho,res,dict(L1=L1,L2=L2,Q2=Q2,Sigma=None)
    S1=L1@S@L1.T+(B*f0)@(B*f0).T*V+W
    sy=scalar(C@S@C.T)+V
    j0=(1+f0*f0)*sy;j1=scalar(C@S1@C.T)+V+f1*f1*sy
    return (j0+j1)/2,rho,res,dict(L1=L1,L2=L2,Q2=Q2,Sigma=S,Sigma_phase1=S1,
                                phase_costs=[j0,j1],f0=f0,f1=f1)

def memory_cost(A,B,f):
    f=np.asarray(f).reshape(3)
    K=np.array([[f[0],0.,f[1],f[2]]]);Y=np.array([[1.,0.,0.,0.]])
    M=np.zeros((4,4));M[:2,:2]=A;M[:2,:]+=B@K;M[2,:]=Y;M[3,:]=K
    G=np.zeros((4,3));G[:2,:2]=np.eye(2);G[:2,2:3]=B*f[0]
    G[2,2]=1.;G[3,2]=f[0]
    Q=G@np.diag([1.,1.,V])@G.T
    S,rho,res=stationary(M,Q)
    J=float('inf') if S is None else scalar(Y@S@Y.T+K@S@K.T)+V*(1+f[0]**2)
    return J,rho,res,dict(M=M,Q=Q,Sigma=S,G=G,K=K,f=f)

def jsonable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    return x
