"""Validate Step 1 only: covariance/cost identities, not horizon ordering.

Requires NumPy and SciPy. Run:
    python validate_lemma.py > validation_results.json

The finite-time reference propagates the physical system with one independent
coordinate per initial-state/noise component; summing squared output/action
coefficients computes its expectation exactly up to floating point. It does
not use the lemma's block covariance recursion. The stationary reference uses
a distinct augmented state [physical state; held initial observation].
"""

import json
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov


def maps(A, B, C, W, V, F, h):
    n, m, d = A.shape[0], B.shape[1], C.shape[0]
    out = []
    for j in range(h + 1):
        L, Omega = np.zeros((n, d)), np.zeros((n, n))
        for ell in range(j):
            L += np.linalg.matrix_power(A, j-1-ell) @ B @ F[ell*m:(ell+1)*m]
            Ap = np.linalg.matrix_power(A, ell)
            Omega += Ap @ W @ Ap.T
        out.append((np.linalg.matrix_power(A, j) + L @ C, L, Omega))
    return out


def stage(P, j, phase_maps, C, V, F, m):
    M, L, Omega = phase_maps[j]
    X = M @ P @ M.T + L @ V @ L.T + Omega
    Fj = F[j*m:(j+1)*m]
    Y, U = C @ X @ C.T + V, Fj @ (C @ P @ C.T + V) @ Fj.T
    return X, Y, U, float(np.trace(Y) + np.trace(U))


def finite_formula(A, B, C, W, V, F, h, P0, T):
    phase_maps = maps(A, B, C, W, V, F, h)
    Mh, Lh, Oh = phase_maps[h]
    P, cost, states, outputs, actions = P0.copy(), 0., [], [], []
    for t in range(T):
        j = t % h
        X, Y, U, val = stage(P, j, phase_maps, C, V, F, B.shape[1])
        states.append(X); outputs.append(Y); actions.append(U); cost += val
        if j == h-1:
            P = Mh @ P @ Mh.T + Lh @ V @ Lh.T + Oh
    return cost/T, states, outputs, actions


def physical_noise_basis(A, B, C, Bw, Dv, F, h, S0, T):
    n, m, dw, dv, d0 = A.shape[0], B.shape[1], Bw.shape[1], Dv.shape[1], S0.shape[1]
    width = d0 + T*(dw+dv)
    X = np.zeros((n, width)); X[:, :d0] = S0
    cost, states, outputs, actions = 0., [], [], []
    for t in range(T):
        states.append(X @ X.T)
        Y = C @ X
        Y[:, d0+T*dw+t*dv:d0+T*dw+(t+1)*dv] += Dv
        if t % h == 0:
            plan = F @ Y
        U = plan[(t % h)*m:(t % h+1)*m]
        outputs.append(Y @ Y.T); actions.append(U @ U.T)
        cost += float(np.sum(Y*Y) + np.sum(U*U))
        X = A @ X + B @ U
        X[:, d0+t*dw:d0+(t+1)*dw] += Bw
    return cost/T, states, outputs, actions


def stationary_formula(A, B, C, W, V, F, h):
    phase_maps = maps(A, B, C, W, V, F, h)
    Mh, Lh, Oh = phase_maps[h]
    rho = float(np.max(np.abs(np.linalg.eigvals(Mh))))
    if rho >= 1:
        return None, None, rho
    P = solve_discrete_lyapunov(Mh, Lh @ V @ Lh.T + Oh)
    J = sum(stage(P, j, phase_maps, C, V, F, B.shape[1])[3] for j in range(h))/h
    return J, P, rho


def stationary_augmented(A, B, C, W, V, F, h):
    n, m, d = A.shape[0], B.shape[1], C.shape[0]
    size = n+d
    Z = block_diag(W, V)
    Phi, N, R, c = np.eye(size), np.zeros((size, size)), np.zeros((size, size)), 0.
    for j in range(h):
        Fj = F[j*m:(j+1)*m]
        Tm, L = np.zeros((size, size)), np.zeros((size, size))
        O, D = np.zeros((d+m, size)), np.zeros((d+m, size))
        O[:d, :n], D[:d, n:] = C, np.eye(d)
        L[:n, :n] = np.eye(n)
        if j == 0:
            Tm[:n, :n], Tm[n:, :n] = A+B@Fj@C, C
            L[:n, n:], L[n:, n:] = B@Fj, np.eye(d)
            O[d:, :n], D[d:, n:] = Fj@C, Fj
        else:
            Tm[:n, :n], Tm[:n, n:], Tm[n:, n:] = A, B@Fj, np.eye(d)
            O[d:, n:] = Fj
        R += Phi.T @ O.T @ O @ Phi
        c += float(np.trace(O @ N @ O.T + D @ Z @ D.T))
        Phi, N = Tm @ Phi, Tm @ N @ Tm.T + L @ Z @ L.T
    if np.max(np.abs(np.linalg.eigvals(Phi))) >= 1:
        return None
    P = solve_discrete_lyapunov(Phi, N)
    return float((np.trace(R @ P)+c)/h)


def discrepancy(a, b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b)) / max(1., np.linalg.norm(b)))


def main():
    rng = np.random.default_rng(202610121551)
    errors = dict(finite_cost=0., state_covariance=0., output_covariance=0.,
                  action_covariance=0., stationary_cost=0., lyapunov_residual=0.,
                  h1_reduction=0., zero_control=0.)
    counts = dict(plants=0, finite_cases=0, stationary_comparisons=0,
                  non_schur_finite_cases=0, partial_final_chunks=0,
                  shorter_than_chunk=0)
    dimensions = [(1,1,1), (2,1,1), (3,2,2), (2,3,2), (4,2,3)]
    for case in range(25):
        n, m, d = dimensions[case % len(dimensions)]
        H = (1, 2, 3, 7, 12)[(case//len(dimensions)+case)%5]
        A = rng.normal(size=(n,n))
        A *= (.55 if case%4 else 1.08)/max(abs(np.linalg.eigvals(A)))
        B, C = rng.normal(size=(n,m)), rng.normal(size=(d,n))
        Bw, Dv, S0 = rng.normal(size=(n,n)), rng.normal(size=(d,d)), rng.normal(size=(n,n))
        if case%7 == 0: Dv[:] = 0
        if case%7 == 1: Bw[:] = 0
        if case%7 == 2: S0[:] = 0
        if case%7 == 3 and n>1: Bw[:, -1] = 0
        W, V, P0 = Bw@Bw.T, Dv@Dv.T, S0@S0.T
        F = .08*rng.normal(size=(H*m,d))
        counts['plants'] += 1
        for h in sorted(set([1, min(H,2), min(H,3), H])):
            J, P, rho = stationary_formula(A,B,C,W,V,F,h)
            reference = stationary_augmented(A,B,C,W,V,F,h)
            assert (J is None) == (reference is None)
            if J is not None:
                counts['stationary_comparisons'] += 1
                errors['stationary_cost'] = max(errors['stationary_cost'], discrepancy(J, reference))
                Mh,Lh,Oh = maps(A,B,C,W,V,F,h)[h]
                errors['lyapunov_residual'] = max(errors['lyapunov_residual'], discrepancy(P, Mh@P@Mh.T+Lh@V@Lh.T+Oh))
            for T in sorted(set([1, max(1,h-1), 3*h, 3*h+1])):
                got = finite_formula(A,B,C,W,V,F,h,P0,T)
                ref = physical_noise_basis(A,B,C,Bw,Dv,F,h,S0,T)
                counts['finite_cases'] += 1
                counts['non_schur_finite_cases'] += int(rho>=1)
                counts['partial_final_chunks'] += int(T%h!=0)
                counts['shorter_than_chunk'] += int(T<h)
                for name, x, y in zip(['finite_cost','state_covariance','output_covariance','action_covariance'],got,ref):
                    errors[name] = max(errors[name], discrepancy(x,y))
            if h==1 and J is not None:
                F0=F[:m]; Acl=A+B@F0@C
                P1=solve_discrete_lyapunov(Acl,W+B@F0@V@F0.T@B.T)
                expected=np.trace((np.eye(d)+F0.T@F0)@(C@P1@C.T+V))
                errors['h1_reduction']=max(errors['h1_reduction'],discrepancy(J,expected))
        if np.max(abs(np.linalg.eigvals(A)))<1:
            Pa=solve_discrete_lyapunov(A,W); expected=np.trace(C@Pa@C.T+V)
            for h in range(1,H+1):
                J,_,_=stationary_formula(A,B,C,W,V,0*F,h)
                errors['zero_control']=max(errors['zero_control'],discrepancy(J,expected))
    tolerance=1e-9
    assert max(errors.values())<tolerance, errors
    print(json.dumps({'scope':'Step 1 identities only; no cost ordering tested',
                      'seed':202610121551,'counts':counts,
                      'max_scaled_discrepancies':errors,'tolerance':tolerance,
                      'passed':True,'numpy_version':np.__version__},indent=2))


if __name__ == '__main__':
    main()
