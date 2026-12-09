"""Matched innovations-model MPC and exact periodic stationary evaluation.

Training never occurs here. True plant quantities enter only audit evaluation.
Timing: x[t+1]=A*x[t]+B*u[t]+w[t]; y[t]=C*x[t]+v[t].
An innovations model carries xi[t], its prior latent estimate before y[t].
eta[t]=(Ahat-Khat*Chat)xi[t]+Khat*y[t] predicts the next latent state
without the current control, and xi[t+1]=eta[t]+Bhat*u[t].
"""
import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov


def sym(x):
    return (x + x.T) / 2


def _mat(x, name):
    return np.asarray(x[name], dtype=float)


def planner(A, B, C, H=10, terminal=None):
    """Return F such that U=F*eta minimizes future-output/control cost.

    Objective sum_{j=1}^H ||yhat[t+j]||² + sum_{j=0}^{H-1} ||u[t+j]||²
    plus xhat[t+H]' terminal xhat[t+H], when terminal is supplied.
    Inputs must be SISO; latent dimension can be arbitrary. The fitted
    innovations covariance is action independent and therefore drops out.
    """
    A, B, C = [np.asarray(x, dtype=float) for x in (A, B, C)]
    n = A.shape[0]
    if H < 1 or B.shape != (n, 1) or C.shape != (1, n):
        raise ValueError('Expected H>=1 and SISO compatible matrices.')
    powers = [np.eye(n)]
    for _ in range(H):
        powers.append(powers[-1] @ A)
    O = np.vstack([C @ powers[j] for j in range(H)])
    T = np.zeros((H, H))
    for j in range(H):
        for k in range(j + 1):
            T[j, k] = (C @ powers[j-k] @ B).item()
    R = np.eye(H) + T.T @ T
    cross = T.T @ O
    if terminal is not None:
        terminal = np.asarray(terminal, dtype=float)
        if terminal.shape != (n, n):
            raise ValueError('terminal has the wrong latent-state shape')
        S = np.hstack([powers[H-1-j] @ B for j in range(H)])
        D = powers[H-1]
        R = R + S.T @ terminal @ S
        cross = cross + S.T @ terminal @ D
    # Positive-definite for the uncorrected and Riccati-corrected objectives.
    return -np.linalg.solve(sym(R), cross)


def oracle_model(plant):
    """Population-only innovations realization and terminal diagnostics.

    Pi is the prediction covariance before y[t], L is its measurement gain,
    and K=A*L is the one-step innovations gain. No learner uses this helper.
    """
    A, B, C, W, V = [_mat(plant, k) for k in ('A', 'B', 'C', 'W', 'V')]
    Pi = solve_discrete_are(A.T, C.T, W, V)
    L = np.linalg.solve(C @ Pi @ C.T + V, C @ Pi).T
    P = solve_discrete_are(A, B, C.T @ C, np.eye(B.shape[1]))
    Kcontrol = -np.linalg.solve(np.eye(1) + B.T @ P @ B, B.T @ P @ A)
    E = sym(Pi - L @ C @ Pi)
    S = np.eye(1) + B.T @ P @ B
    Jstar = float(np.trace(P @ W) + np.trace(Kcontrol.T @ S @ Kcontrol @ E) + np.trace(V))
    return dict(A=A, B=B, C=C, K=A @ L, L=L, Pi=Pi, P=P,
                terminal=sym(P-C.T@C), Kcontrol=Kcontrol, Jstar=Jstar)


def phase_maps(plant, model, memory, h, H=10, terminal=None, F=None):
    """Return (M,G,Y,U,d_u) for each phase and iid noise covariance Q.

    z=[x, xi, buffer], eps=[w,v], z_next=M z+G eps.
    y=Y z+v, u=U z+d_u v. Current eps is independent of pre-observation z.
    The action buffer has h entries; its old contents are discarded at phase 0.
    """
    if memory not in ('reset', 'carry') or not 1 <= h <= H:
        raise ValueError('memory must be reset/carry and 1<=h<=H')
    A, B, C, W, V = [_mat(plant, k) for k in ('A', 'B', 'C', 'W', 'V')]
    Ah, Bh, Ch, Kh = [_mat(model, k) for k in ('A', 'B', 'C', 'K')]
    n, m = A.shape[0], Ah.shape[0]
    if B.shape != (n,1) or C.shape != (1,n) or V.shape != (1,1):
        raise ValueError('Only SISO physical plants are supported')
    if Bh.shape != (m,1) or Ch.shape != (1,m) or Kh.shape != (m,1):
        raise ValueError('Incompatible innovations model matrices')
    F = planner(Ah, Bh, Ch, H, terminal) if F is None else np.asarray(F)
    if F.shape != (H, m):
        raise ValueError('F must have shape (H, model_state_dimension)')
    Ab = Ah - Kh @ Ch
    d = n + m + h
    Y = np.zeros((1,d)); Y[:,:n] = C
    Q = np.zeros((n+1,n+1)); Q[:n,:n]=W; Q[-1:,-1:]=V
    phases = []
    for j in range(h):
        M = np.zeros((d,d)); G = np.zeros((d,n+1))
        E = np.zeros((m,d)); E[:,:n] = Kh @ C
        if memory == 'carry' or j > 0:
            E[:,n:n+m] = Ab
        U = np.zeros((1,d))
        if j == 0:
            U = F[:1] @ E
            du = float((F[:1] @ Kh).item())
            M[n+m:,:] = F[:h] @ E
            G[n+m:,-1:] = F[:h] @ Kh
        else:
            U[0,n+m+j] = 1.
            du = 0.
            M[n+m:,n+m:] = np.eye(h)
        M[:n,:n] = A
        M[:n,:] += B @ U
        G[:n,:n] = np.eye(n)
        G[:n,-1:] = B * du
        M[n:n+m,:] = E + Bh @ U
        G[n:n+m,-1:] = Kh + Bh * du
        phases.append((M,G,Y.copy(),U,du))
    return phases, Q


def evaluate(plant, model, memory, h, H=10, terminal=None, return_internal=False, F=None):
    """Exact infinite-horizon per-physical-time cost for a fixed controller.

    'stable' requires strict Schur stability of the lifted internal dynamics.
    It is deliberately not inferred from a finite simulation. No stabilization
    projection or removal of unstable modes is performed. J=None if unstable.
    rho is the h-step monodromy spectral radius (rho_per_step=rho**(1/h)).
    """
    phases,Q = phase_maps(plant,model,memory,h,H,terminal,F)
    d = phases[0][0].shape[0]
    Mbar = np.eye(d); Qbar=np.zeros((d,d))
    for M,G,*_ in phases:
        Mbar=M@Mbar
        Qbar=sym(M@Qbar@M.T+G@Q@G.T)
    rho=float(np.max(np.abs(np.linalg.eigvals(Mbar))))
    out=dict(J=None,rho=rho,rho_per_step=rho**(1/h),stable=bool(np.isfinite(rho) and rho<1),
             phase_costs=None,lyapunov_residual=None,covariance_min_eigenvalue=None,
             covariance_min_relative_eigenvalue=None)
    if not out['stable']:
        return out
    P0=sym(solve_discrete_lyapunov(Mbar,Qbar))
    residual=float(np.linalg.norm(P0-Mbar@P0@Mbar.T-Qbar,ord='fro')/max(1.,np.linalg.norm(P0,ord='fro')))
    eigmin=float(np.min(np.linalg.eigvalsh(P0)))
    relmin=eigmin/max(1.,float(np.linalg.norm(P0,ord=2)))
    if not np.all(np.isfinite(P0)) or residual>1e-7 or relmin < -1e-8:
        raise ArithmeticError(f'Unreliable stationary covariance: residual={residual}, relative eigenvalue={relmin}')
    P=P0.copy(); costs=[]
    v=float(Q[-1,-1])
    phase_cov=[]
    for M,G,Y,U,du in phases:
        phase_cov.append(P.copy())
        costs.append(float((Y@P@Y.T+U@P@U.T).item()+v*(1.+du*du)))
        P=sym(M@P@M.T+G@Q@G.T)
    out.update(J=float(np.mean(costs)),phase_costs=costs,lyapunov_residual=residual,
               covariance_min_eigenvalue=eigmin,covariance_min_relative_eigenvalue=relmin)
    if return_internal:
        out.update(_P=P0,_M=Mbar,_Omega=Qbar,_phase_cov=phase_cov,_phases=phases,_noise=Q)
    return out


def simulate(plant,model,memory,h,H=10,terminal=None,T=200000,burn=10000,seed=0):
    """Direct scalar-time simulation, independent of the lifted matrix maps."""
    A,B,C,W,V=[_mat(plant,k) for k in ('A','B','C','W','V')]
    Ah,Bh,Ch,Kh=[_mat(model,k) for k in ('A','B','C','K')]
    F=planner(Ah,Bh,Ch,H,terminal)
    rng=np.random.default_rng(seed)
    x=np.zeros(len(A)); xi=np.zeros(len(Ah)); total=0.; sqtotal=0.
    Lw=np.linalg.cholesky(W); lv=np.sqrt(float(V.item()))
    actions=np.zeros(h)
    for t in range(T+burn):
        y=float((C@x).item()+lv*rng.standard_normal())
        j=t%h
        if j==0 and memory=='reset':
            xi[:]=0.
        eta=(Ah-Kh@Ch)@xi+Kh[:,0]*y
        if j==0:
            actions=(F[:h]@eta)
        u=float(actions[j])
        if t>=burn:
            cost=y*y+u*u; total+=cost; sqtotal+=cost*cost
        xi=eta+Bh[:,0]*u
        x=A@x+B[:,0]*u+Lw@rng.standard_normal(len(A))
    return dict(J=total/T, naive_standard_error=np.sqrt(max(0.,sqtotal/T-(total/T)**2)/T))
