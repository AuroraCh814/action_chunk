"""Step 2: fixed-H, p=1, h=2 versus h=1 sign condition.

Run: python validate_step2.py > step2_validation.json
Requires NumPy and SciPy. Exact certificates use Python's Fraction, with no
symbolic package. Each comparison freezes all gains and the training model.
Random checks validate the identities, not empirical generality or novelty.
"""
import json
from fractions import Fraction as Rat
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as lyap, block_diag


def rho(M):
    return float(max(abs(np.linalg.eigvals(np.asarray(M, dtype=float)))))


def sign_matrices(A, B, C, F):
    m = B.shape[1]
    F0, F1 = F[:m], F[m:2*m]
    if F1.shape != F0.shape:
        raise ValueError('At least two action blocks are required.')
    K = F0 @ C
    Ac = A + B @ K
    L = A @ B @ F0 + B @ F1
    M = A @ Ac + B @ F1 @ C
    if max(rho(Ac), rho(M)) >= 1:
        raise ValueError('Both execution controllers must be Schur stable.')
    S = lyap(Ac.T, C.T @ C + K.T @ K)
    D = np.eye(m) + B.T @ S @ B
    E = B.T @ S @ A + D @ K
    U = F1 @ C - K @ Ac
    N = F1 - K @ B @ F0
    Rx = U.T @ D @ U + U.T @ E @ Ac + Ac.T @ E.T @ U
    Rw = K.T @ D @ K - K.T @ E - E.T @ K
    Rv = (N.T @ D @ N + N.T @ E @ B @ F0
          + F0.T @ B.T @ E.T @ N - F0.T @ D @ F0)
    Z = lyap(M.T, Rx)
    Dw = Rw + Z + A.T @ Z @ A
    Dv = Rv + L.T @ Z @ L
    return dict(Dw=Dw, Dv=Dv, S=S, D=D, E=E, K=K, Ac=Ac,
                U=U, N=N, Rx=Rx, Rw=Rw, Rv=Rv, Z=Z, M=M, L=L)


def decomposition(A, B, C, W, V, F):
    z = sign_matrices(A, B, C, F)
    S2 = lyap(z['M'], z['L'] @ V @ z['L'].T + W + A @ W @ A.T)
    Pd = z['U'] @ S2 @ z['U'].T + z['N'] @ V @ z['N'].T + z['K'] @ W @ z['K'].T
    F0 = F[:B.shape[1]]
    Xd = z['Ac'] @ S2 @ z['U'].T + B @ F0 @ V @ z['N'].T - W @ z['K'].T
    deviation = float(np.trace(z['D'] @ Pd))
    alignment = float(-2*np.trace(z['E'] @ Xd))
    fresh_noise = float(np.trace(z['D'] @ F0 @ V @ F0.T))
    return dict(deviation=deviation, alignment=alignment, fresh_noise=fresh_noise,
                delta=(deviation-alignment-fresh_noise)/2,
                coefficient_delta=float((np.trace(z['Dw'] @ W)+np.trace(z['Dv'] @ V))/2))


def independent_cost(A, B, C, W, V, F, h):
    """Physical-step system [x; held observation], no sign-formula matrices."""
    n, m, d = A.shape[0], B.shape[1], C.shape[0]
    size = n+d
    Noise = block_diag(W, V)
    Phi = np.eye(size)
    Q = np.zeros((size, size))
    R = np.zeros((size, size))
    constant = 0.
    for j in range(h):
        Fj = F[j*m:(j+1)*m]
        T = np.zeros((size, size)); L = np.zeros((size, size))
        O = np.zeros((d+m, size)); D = np.zeros((d+m, size))
        O[:d, :n] = C; D[:d, n:] = np.eye(d); L[:n, :n] = np.eye(n)
        if j == 0:
            T[:n, :n] = A+B@Fj@C; T[n:, :n] = C
            L[:n, n:] = B@Fj; L[n:, n:] = np.eye(d)
            O[d:, :n] = Fj@C; D[d:, n:] = Fj
        else:
            T[:n, :n] = A; T[:n, n:] = B@Fj; T[n:, n:] = np.eye(d)
            O[d:, n:] = Fj
        R += Phi.T@O.T@O@Phi
        constant += float(np.trace(O@Q@O.T+D@Noise@D.T))
        Phi, Q = T@Phi, T@Q@T.T+L@Noise@L.T
    if rho(Phi) >= 1:
        raise ValueError('Unstable augmented controller.')
    P = lyap(Phi, Q)
    return float((np.trace(R@P)+constant)/h)


def population_gain(A, B, C, W, V, H):
    """Population direct predictor, stationary iid unit-covariance input."""
    Ptr = lyap(A, B@B.T+W)
    estimator = np.linalg.solve(C@Ptr@C.T+V, C@Ptr).T
    d, m = C.shape[0], B.shape[1]
    Gy = np.vstack([C@np.linalg.matrix_power(A,j+1)@estimator for j in range(H)])
    Gu = np.zeros((H*d,H*m))
    for j in range(H):
        for ell in range(j+1):
            Gu[j*d:(j+1)*d,ell*m:(ell+1)*m] = C@np.linalg.matrix_power(A,j-ell)@B
    return -np.linalg.solve(np.eye(H*m)+Gu.T@Gu, Gu.T@Gy)


def rational_matrix(values):
    return np.array([[Rat(v) for v in row] for row in values], dtype=object)


def exact_solve(A, B):
    A = np.array(A, dtype=object); B = np.array(B, dtype=object)
    z = np.concatenate((A, B), axis=1).copy()
    n = A.shape[0]
    for j in range(n):
        pivot = next(k for k in range(j,n) if z[k,j] != 0)
        z[[j,pivot]] = z[[pivot,j]]
        z[j] = z[j]/z[j,j]
        for k in range(n):
            if k != j:
                z[k] = z[k]-z[k,j]*z[j]
    return z[:,n:]


def exact_lyap(A, Q):
    n = A.shape[0]
    I = rational_matrix(np.eye(n*n,dtype=int).tolist())
    return exact_solve(I-np.kron(A,A), Q.reshape(-1,1)).reshape(n,n)


def exact_certificates(b_string):
    A = rational_matrix([['1/2',1],[0,'3/4']])
    B = rational_matrix([[b_string],[1]])
    C = rational_matrix([[1,0]])
    W = rational_matrix([[1,0],[0,1]])
    V = rational_matrix([[1]])
    H = 10
    Ptr = exact_lyap(A,B@B.T+W)
    estimator = Ptr@C.T/(C@Ptr@C.T+V)[0,0]
    powers = [np.linalg.matrix_power(A,j) for j in range(H+1)]
    Gy = np.vstack([C@powers[j+1]@estimator for j in range(H)])
    Gu = rational_matrix([[0]*H for _ in range(H)])
    for j in range(H):
        for ell in range(j+1):
            Gu[j,ell] = (C@powers[j-ell]@B)[0,0]
    F = -exact_solve(rational_matrix(np.eye(H,dtype=int).tolist())+Gu.T@Gu,Gu.T@Gy)
    F0,F1 = F[:1],F[1:2]
    K=F0@C; Ac=A+B@K; M=A@Ac+B@F1@C; L=A@B@F0+B@F1
    S=exact_lyap(Ac.T,C.T@C+K.T@K)
    D=V+B.T@S@B; E=B.T@S@A+D@K
    U=F1@C-K@Ac; N=F1-K@B@F0
    Rx=U.T@D@U+U.T@E@Ac+Ac.T@E.T@U
    Rw=K.T@D@K-K.T@E-E.T@K
    Rv=N.T@D@N+N.T@E@B@F0+F0.T@B.T@E.T@N-F0.T@D@F0
    Z=exact_lyap(M.T,Rx)
    Dw=Rw+Z+A.T@Z@A; Dv=Rv+L.T@Z@L
    aa,bb=np.trace(Dw),Dv[0,0]
    def jury(M):
        t=np.trace(M); d=M[0,0]*M[1,1]-M[0,1]*M[1,0]
        return [1-t+d,1+t+d,1-d]
    assert all(v>0 for v in jury(Ac)+jury(M))
    # Independent direct two-phase cost in exact arithmetic.
    def direct(wscale,vscale,h):
        w,v=wscale*W,vscale*V
        if h==1:
            P=exact_lyap(Ac,w+B@F0@v@F0.T@B.T)
            return np.trace((V+F0.T@F0)@(C@P@C.T+v))
        P=exact_lyap(M,L@v@L.T+w+A@w@A.T)
        P1=Ac@P@Ac.T+B@F0@v@F0.T@B.T+w
        return (np.trace(C@(P+P1)@C.T+2*v)+np.trace((F0.T@F0+F1.T@F1)@(C@P@C.T+v)))/2
    assert direct(Rat(1),Rat(1),2)-direct(Rat(1),Rat(1),1)==(aa+bb)/2
    if b_string=='1':
        assert aa>0 and bb<0
        threshold=-aa/bb
        assert Rat('1.96303')<threshold<Rat('1.96305')
    else:
        assert Dw[0,1]==Dw[1,0]
        assert Dw[0,0]<0 and Dw[0,0]*Dw[1,1]-Dw[0,1]*Dw[1,0]>0 and bb<0
        threshold=None
    return {'b':b_string,'H':H,'F0_F1':[float(F0[0,0]),float(F1[0,0])],
            'a':float(aa),'b_coefficient':float(bb),
            'threshold':None if threshold is None else float(threshold),
            'exact_threshold':None if threshold is None else str(threshold),
            'both_jury_stability_tests_exact':True,'exact_cost_identity':True,
            'Dw_negative_definite':b_string=='1/4','Dv_negative_definite':True,
            'Dw':np.asarray(Dw,dtype=float).tolist(),'Dv':np.asarray(Dv,dtype=float).tolist()}


def main():
    rng=np.random.default_rng(20261013)
    max_error=0.; cases=0; sign_counts={'negative':0,'positive':0,'zero':0}
    for _ in range(160):
        n=int(rng.integers(1,5)); m=int(rng.integers(1,3)); d=int(rng.integers(1,4))
        H=int(rng.choice([2,3,5,10,20]))
        A=rng.normal(size=(n,n)); A*=rng.uniform(.1,.88)/max(rho(A),1e-10)
        B=rng.normal(size=(n,m)); C=rng.normal(size=(d,n))
        if rng.random()<.5:
            F=population_gain(A,B,C,np.eye(n),np.eye(d),H)
        else:
            F=rng.normal(size=(H*m,d))*.06
        try: z=sign_matrices(A,B,C,F)
        except ValueError: continue
        Bw=rng.normal(size=(n,max(1,n-1))); Dv=rng.normal(size=(d,max(1,d-1)))
        for W,V in [(Bw@Bw.T,Dv@Dv.T),(np.eye(n),np.zeros((d,d))),
                    (np.zeros((n,n)),np.eye(d)),(np.zeros((n,n)),np.zeros((d,d)))]:
            val=decomposition(A,B,C,W,V,F)
            j1=independent_cost(A,B,C,W,V,F,1); j2=independent_cost(A,B,C,W,V,F,2)
            scale=max(1.,abs(j1),abs(j2)); delta=j2-j1
            err=max(abs(delta-val['delta']),abs(delta-val['coefficient_delta']))/scale
            max_error=max(max_error,err); cases+=1
            sign_counts['zero' if abs(delta)<1e-12 else 'positive' if delta>0 else 'negative']+=1
    assert max_error<1e-9
    # Residual-free full-state optimal-feedback check, V=0.
    from scipy.linalg import solve_discrete_are
    A=np.array([[.7,.2],[0.,.5]]); B=np.eye(2); C=np.eye(2)
    P=solve_discrete_are(A,B,np.eye(2),np.eye(2))
    K=-np.linalg.solve(np.eye(2)+B.T@P@B,B.T@P@A)
    F=np.vstack((K,K@(A+B@K)))
    q=decomposition(A,B,C,np.eye(2),np.zeros((2,2)),F)
    assert abs(q['alignment'])<1e-10 and q['delta']>0
    certs=[exact_certificates('1'),exact_certificates('1/4')]
    examples=[]
    for b in [1.,.25]:
        A=np.array([[.5,1.],[0.,.75]]); B=np.array([[b],[1.]])
        C=np.array([[1.,0.]]); W=np.eye(2); V=np.eye(1)
        F=population_gain(A,B,C,W,V,10)
        z=sign_matrices(A,B,C,F)
        for ratio in [1.,3.]:
            q=decomposition(A,B,C,W,ratio*V,F)
            examples.append({'plant_b':b,'H':10,'evaluation_variance_ratio':ratio,
                             'rho_h1':rho(z['Ac']),'rho_h2_block':rho(z['M']),
                             'J1':independent_cost(A,B,C,W,ratio*V,F,1),
                             'J2':independent_cost(A,B,C,W,ratio*V,F,2),**q})
    result={'scope':'p=1; H and predictor fixed within every h=1 versus h=2 comparison',
            'seed':20261013,'random_system_trials':160,'validated_noise_cases':cases,
            'sign_counts':sign_counts,'maximum_scaled_discrepancy':max_error,
            'optimal_feedback_zero_measurement_noise_check':True,
            'exact_rational_certificates':certs,'fixed_H10_examples':examples}
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
