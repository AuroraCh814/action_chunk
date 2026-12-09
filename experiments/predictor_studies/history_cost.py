"""Exact finite-history chunked linear control, Step 4A.

The augmented state contains x_t, p observations including y_t, and p-1
past actions. Current measurement noise is already in this state. New
step noise is [w_t; v_(t+1)], with shared w_t in x_(t+1) and y_(t+1).
Requires NumPy and SciPy. All results condition on a fixed planning gain.
"""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as lyap


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def shift_append(length, width):
    S=np.zeros((length*width,length*width))
    E=np.zeros((length*width,width))
    if length:
        S[:-width,width:]=np.eye((length-1)*width)
        E[-width:]=np.eye(width)
    return S,E


def augment(A,B,C,p):
    if not isinstance(p,(int,np.integer)) or p<1:
        raise ValueError('History p must be a positive integer.')
    n,m,d=A.shape[0],B.shape[1],C.shape[0]
    q=p*d+(p-1)*m; size=n+q
    Sy,Ey=shift_append(p,d); Su,Eu=shift_append(p-1,m)
    Aa=np.zeros((size,size)); Ba=np.zeros((size,m))
    Gw=np.zeros((size,n)); Gv=np.zeros((size,d))
    Z=np.zeros((q,size)); O=np.zeros((d,size))
    ys=slice(n,n+p*d); us=slice(n+p*d,size)
    Aa[:n,:n]=A; Aa[ys,:n]=Ey@C@A; Aa[ys,ys]=Sy; Aa[us,us]=Su
    Ba[:n]=B; Ba[ys]=Ey@C@B; Ba[us]=Eu
    Gw[:n]=np.eye(n); Gw[ys]=Ey@C; Gv[ys]=Ey
    Z[:,n:]=np.eye(q); O[:,ys]=Ey.T
    return dict(A=Aa,B=Ba,Gw=Gw,Gv=Gv,Z=Z,O=O,n=n,m=m,d=d,p=p,q=q,size=size)


def initial_covariance_zero_padding(model,Px,V):
    return model['Gw']@Px@model['Gw'].T+model['Gv']@V@model['Gv'].T


def noise_covariance(model,W,V):
    return model['Gw']@W@model['Gw'].T+model['Gv']@V@model['Gv'].T


def lift(model,W,V,F,h):
    m,q=model['m'],model['q']
    if F.ndim!=2 or F.shape[1]!=q or F.shape[0]%m:
        raise ValueError('Gain dimensions must be H*m by p*d+(p-1)*m.')
    H=F.shape[0]//m
    if not isinstance(h,(int,np.integer)) or not 1<=h<=H:
        raise ValueError('Require integer 1 <= h <= H.')
    A,B,Z=model['A'],model['B'],model['Z']
    Xi=noise_covariance(model,W,V)
    M=np.eye(model['size']); Om=np.zeros_like(M); out=[]
    for j in range(h):
        Kj=F[j*m:(j+1)*m]@Z
        out.append((M.copy(),Om.copy(),Kj))
        M,Om=A@M+B@Kj,A@Om@A.T+Xi
    return dict(phases=out,M=M,Omega=Om,Xi=Xi,rho=rho(M))


def finite_cost(model,W,V,F,h,P0,T):
    if not isinstance(T,(int,np.integer)) or T<1:
        raise ValueError('T must be positive integer.')
    L=lift(model,W,V,F,h); P=P0.copy(); total=0.
    states=[]; outputs=[]; actions=[]
    for t in range(T):
        j=t%h; M,Om,Kj=L['phases'][j]
        X=M@P@M.T+Om
        Y=model['O']@X@model['O'].T; U=Kj@P@Kj.T
        states.append(X); outputs.append(Y); actions.append(U)
        total+=float(np.trace(Y)+np.trace(U))
        if j==h-1: P=L['M']@P@L['M'].T+L['Omega']
    return dict(J=total/T,states=np.asarray(states),outputs=np.asarray(outputs),
                actions=np.asarray(actions),rho=L['rho'])


def stationary_cost(model,W,V,F,h):
    L=lift(model,W,V,F,h)
    if L['rho']>=1: return dict(stable=False,rho=L['rho'],J=None)
    P=lyap(L['M'],L['Omega'])
    costs=[]; states=[]
    for M,Om,Kj in L['phases']:
        X=M@P@M.T+Om; states.append(X)
        costs.append(float(np.trace(model['O']@X@model['O'].T)+np.trace(Kj@P@Kj.T)))
    return dict(stable=True,rho=L['rho'],J=float(np.mean(costs)),Sigma=P,
                phase_costs=costs,states=np.asarray(states))


def comparison(model,W,V,F,h):
    L=lift(model,W,V,F,h)
    A,B,O,Z=model['A'],model['B'],model['O'],model['Z']
    m=model['m']; K=F[:m]@Z; Ac=A+B@K
    if rho(Ac)>=1 or L['rho']>=1:
        raise ValueError('Both baseline and compared execution controller must be Schur stable.')
    S=lyap(Ac.T,O.T@O+K.T@K)
    D=np.eye(m)+B.T@S@B; E=B.T@S@A+D@K
    Sigma=lyap(L['M'],L['Omega'])
    Rx=np.zeros_like(S); Rn=K.T@D@K-K.T@E-E.T@K
    phases=[]
    for j,(M,Om,Kj) in enumerate(L['phases'][1:],1):
        U=Kj-K@M
        Pd=U@Sigma@U.T+K@Om@K.T
        Rd=M@Sigma@U.T-Om@K.T
        dev=float(np.trace(D@Pd)); align=float(-2*np.trace(E@Rd))
        phases.append(dict(j=j,deviation=dev,alignment=align,difference=dev-align))
        Rx+=U.T@D@U+U.T@E@M+M.T@E.T@U
    Zh=lyap(L['M'].T,Rx)
    Cnoise=np.zeros_like(S)
    for ell in range(h):
        Ap=np.linalg.matrix_power(A,ell)
        Cnoise+=Ap.T@Zh@Ap
        if ell<h-1: Cnoise+=(h-1-ell)*Ap.T@Rn@Ap
    Dw=model['Gw'].T@Cnoise@model['Gw']
    Dv=model['Gv'].T@Cnoise@model['Gv']
    return dict(delta=sum(t['difference'] for t in phases)/h,
                coefficient_delta=float((np.trace(Dw@W)+np.trace(Dv@V))/h),
                J1=float(np.trace(S@L['Xi'])),Dw=Dw,Dv=Dv,S=S,D=D,E=E,
                phases=phases,rho_baseline=rho(Ac),rho_chunk=L['rho'])
