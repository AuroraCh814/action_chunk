"""Independent physical-coordinate evaluator for Step 11.

The controller's internal history is oldest-first, whereas this evaluator's
boundary state is [physical x, newest-first y history, newest-first u history].
Noise is injected into x and the new measured output together. No experiment
cost, boundary map, or mechanism routine is imported.
"""
from __future__ import annotations
import numpy as np
import mpmath as mp
from scipy.linalg import solve_discrete_lyapunov, solve_discrete_are


def physical_maps(A,B,C,W,V,p):
    A=np.asarray(A,dtype=float);B=np.asarray(B,dtype=float).reshape(-1,1)
    C=np.asarray(C,dtype=float).reshape(1,-1);W=np.asarray(W,dtype=float)
    V=float(np.asarray(V).squeeze());n=len(A);d=n+2*p-1
    T=np.zeros((d,d));b=np.zeros((d,1));D=np.zeros((d,n+1))
    T[:n,:n]=A;b[:n]=B;D[:n,:n]=np.eye(n)
    T[n,:n]=C@A;b[n]=C@B;D[n,:n]=C;D[n,n]=1
    for i in range(1,p):T[n+i,n+i-1]=1
    if p>1:
        b[n+p]=1
        for i in range(1,p-1):T[n+p+i,n+p+i-1]=1
    cov=np.zeros((n+1,n+1));cov[:n,:n]=W;cov[n,n]=V
    Q=D@cov@D.T
    Sel=np.zeros((2*p-1,d))
    for i in range(p):Sel[i,n+p-1-i]=1
    for i in range(p-1):Sel[p+i,n+2*p-2-i]=1
    Y=np.zeros((1,d));Y[0,n]=1
    return T,b,Q,Sel,Y,D,cov


def cost(A,B,C,W,V,F,p,h,return_maps=False):
    T,b,Q,Sel,Y,D,cov=physical_maps(A,B,C,W,V,p)
    d=len(T);F=np.asarray(F,dtype=float);M=np.eye(d);N=np.zeros((d,d))
    R=np.zeros((d,d));kappa=0.
    for j in range(h):
        U=F[j:j+1]@Sel
        R+=(Y@M).T@(Y@M)+U.T@U
        kappa+=float((Y@N@Y.T).item())
        M=T@M+b@U;N=T@N@T.T+Q
    rho=float(max(abs(np.linalg.eigvals(M))))
    if rho>=1:return dict(stable=False,rho=rho,cost=None)
    S=solve_discrete_lyapunov(M,N,method='direct');S=(S+S.T)/2
    value=float(np.trace(R@S)/h+kappa/h)
    res=float(np.linalg.norm(S-M@S@M.T-N)/max(1.,np.linalg.norm(S),np.linalg.norm(N)))
    out=dict(stable=True,rho=rho,cost=value,residual=res)
    if return_maps:out.update(T=T,b=b,Q=Q,Sel=Sel,Y=Y,M=M,N=N,S=S,D=D,noise_cov=cov)
    return out


def mp_matrix(a):
    a=np.asarray(a)
    if a.ndim==1:a=a[:,None]
    return mp.matrix([[mp.mpf(repr(float(v))) for v in row] for row in a])


def high_precision_cost(A,B,C,W,V,F,p,h,digits=80):
    """Direct vectorized Lyapunov solve in arbitrary precision."""
    with mp.workdps(digits):
        A=mp_matrix(A);B=mp_matrix(np.asarray(B).reshape(-1,1))
        C=mp_matrix(np.asarray(C).reshape(1,-1));W=mp_matrix(W)
        V=mp.mpf(repr(float(np.asarray(V).squeeze())));F=mp_matrix(F)
        n=A.rows;d=n+2*p-1
        T=mp.zeros(d);b=mp.zeros(d,1);D=mp.zeros(d,n+1)
        for i in range(n):
            for j in range(n):T[i,j]=A[i,j]
            b[i]=B[i];D[i,i]=1
        CA=C*A;CB=C*B
        for j in range(n):T[n,j]=CA[0,j];D[n,j]=C[0,j]
        b[n]=CB[0];D[n,n]=1
        for i in range(1,p):T[n+i,n+i-1]=1
        if p>1:
            b[n+p]=1
            for i in range(1,p-1):T[n+p+i,n+p+i-1]=1
        cov=mp.zeros(n+1)
        for i in range(n):
            for j in range(n):cov[i,j]=W[i,j]
        cov[n,n]=V;Q=D*cov*D.T
        Sel=mp.zeros(2*p-1,d)
        for i in range(p):Sel[i,n+p-1-i]=1
        for i in range(p-1):Sel[p+i,n+2*p-2-i]=1
        Y=mp.zeros(1,d);Y[0,n]=1
        M=mp.eye(d);N=mp.zeros(d);R=mp.zeros(d);kappa=mp.mpf(0)
        for j in range(h):
            U=F[j:j+1,:]*Sel
            R+=(Y*M).T*(Y*M)+U.T*U;kappa+=(Y*N*Y.T)[0]
            M=T*M+b*U;N=T*N*T.T+Q
        L=mp.zeros(d*d);rhs=mp.zeros(d*d,1)
        for i in range(d):
            for j in range(d):
                row=i*d+j;rhs[row]=N[i,j]
                for k in range(d):
                    for ell in range(d):
                        L[row,k*d+ell]=(1 if i==k and j==ell else 0)-M[i,k]*M[j,ell]
        sol=mp.lu_solve(L,rhs)
        value=sum(R[i,j]*sol[j*d+i] for i in range(d) for j in range(d))/h+kappa/h
        return float(value),mp.nstr(value,60)


def kalman_lqr(A,B,C,W,V):
    A=np.asarray(A);B=np.asarray(B).reshape(-1,1);C=np.asarray(C).reshape(1,-1)
    W=np.asarray(W);V=np.array([[float(np.asarray(V).squeeze())]])
    P=solve_discrete_are(A,B,C.T@C,np.eye(1));S=np.eye(1)+B.T@P@B
    K=-np.linalg.solve(S,B.T@P@A)
    prior=solve_discrete_are(A.T,C.T,W,V)
    L=np.linalg.solve(C@prior@C.T+V,C@prior).T
    E=prior-L@C@prior;innov=prior-E
    js=float(np.trace(P@W)+np.trace(K.T@S@K@E)+np.trace(V))
    return K,S,L,E,innov,js


def direct_penalty(A,B,C,W,V,F,p,h):
    """Compute u-K m discrepancy using augmented steady-state oracle filter.

    Outputs D=sum E||u_j-K E[m_j|boundary]||_S²/h, actual decision
    penalty D+B_h, and the independent cost identity Jstar+D+B_h.
    """
    A=np.asarray(A);B=np.asarray(B).reshape(-1,1);C=np.asarray(C).reshape(1,-1)
    T,b,Q,Sel,Y,D,noise_cov=physical_maps(A,B,C,W,V,p)
    K,S,L,E,innov,js=kalman_lqr(A,B,C,W,V)
    n=len(A);d=len(T);dd=d+n;Taug=np.zeros((dd,dd));Taug[:d,:d]=T
    Taug[d:,:n]=L@C@A;Taug[d:,d:]=(np.eye(n)-L@C)@A
    baug=np.vstack([b,B]);Daug=np.vstack([D,np.hstack([L@C,L])])
    Qaug=Daug@noise_cov@Daug.T
    SA=np.hstack([Sel,np.zeros((len(Sel),n))]);M=np.eye(dd);N=np.zeros((dd,dd))
    Esel=np.hstack([np.zeros((n,d)),np.eye(n)]);Rmean=np.zeros((dd,dd));Ractual=np.zeros((dd,dd));actualnoise=0.;Mbar=Esel.copy()
    for j in range(h):
        U=F[j:j+1]@SA;delta=U-K@Mbar
        Rmean+=delta.T@S@delta
        actual_delta=U-K@Esel@M
        Ractual+=actual_delta.T@S@actual_delta
        Mbar=A@Mbar+B@U
        actualnoise+=float(np.trace(S@K@Esel@N@Esel.T@K.T))
        M=Taug@M+baug@U;N=Taug@N@Taug.T+Qaug
    rho=float(max(abs(np.linalg.eigvals(M))))
    if rho>=1:return dict(stable=False,rho=rho)
    Sigma=solve_discrete_lyapunov(M,N,method='direct');Sigma=(Sigma+Sigma.T)/2
    decision=float(np.trace(Rmean@Sigma)/h)
    floor=0.
    for j in range(h):
        for ell in range(j):
            a=np.linalg.matrix_power(A,ell)
            floor+=float(np.trace(S@K@a@innov@a.T@K.T))/h
    return dict(stable=True,D=decision,B=floor,actual_noise=actualnoise/h,Jstar=js,
                J_identity=js+decision+floor,
                total_penalty=float(np.trace(Ractual@Sigma)/h)+actualnoise/h)


def simulate_stationary(A,B,C,W,V,F,p,h,seed,replicates=64,steps=4096):
    d=cost(A,B,C,W,V,F,p,h,return_maps=True)
    if not d['stable']:return dict(stable=False)
    rng=np.random.default_rng(seed);S=d['S'];es,U=np.linalg.eigh(S)
    if min(es)<-1e-8:raise ValueError('stationary covariance non-PSD')
    q=(U*np.sqrt(np.maximum(es,0)))@rng.standard_normal((len(S),replicates))
    noiseRoot=np.linalg.cholesky(d['noise_cov']);sums=np.zeros(replicates)
    for block in range(steps//h):
        z=d['Sel']@q;commands=F[:h]@z
        for j in range(h):
            y=(d['Y']@q)[0];u=commands[j];sums+=y*y+u*u
            q=d['T']@q+d['b']@u[None,:]+d['D']@noiseRoot@rng.standard_normal((noiseRoot.shape[0],replicates))
    means=sums/steps;se=float(np.std(means,ddof=1)/np.sqrt(replicates))
    estimate=float(np.mean(means));return dict(stable=True,truth=d['cost'],estimate=estimate,
          standard_error=se,z_score=(estimate-d['cost'])/se,replicates=replicates,steps=steps)
