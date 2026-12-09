"""Step 11: shared-trajectory, full-predictor execution/repair comparison.

All plant quantities in evaluation are auditor-only. OLS and planning use
observed input/output windows. Histories are oldest to newest observations,
followed by their intervening inputs. Physical cost is y_t^2 + u_t^2.
"""
from pathlib import Path
import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

H = 10
NS = (64, 256, 1024, 8192)
PS = (1, 4)
HS = (1, 2)
REPS = 200
MASTER_SEED = 20261026011


def sym(M):
    return (M + M.T) / 2


def plants():
    out = []
    for name, a, s in [('beneficial', .75, 8.49375), ('harmful', .5, 8.775),
                       ('near_tie', .75, 1.990781928942166)]:
        out.append(dict(name='delay_' + name, group='delayed_reference',
                        A=[[0., np.sqrt(s)], [0., a]], B=[[0.], [1.]],
                        C=[[1., 0.]], W=[[.5, 0.], [0., 1.]], V=[[.5]],
                        persistence=a, measurement_variance=.5))
    for a in (.3, .65, .85):
        for v in (.1, 1., 10.):
            out.append(dict(name=f'coupled_a{a:g}_v{v:g}', group='reciprocal_coupled',
                            A=[[.45, .6], [.05, a]], B=[[.25], [1.]], C=[[1., 0.]],
                            W=[[.5, 0.], [0., 1.]], V=[[v]],
                            persistence=a, measurement_variance=v))
    return out


def matrices(config):
    return tuple(np.asarray(config[k], dtype=float) for k in ('A', 'B', 'C', 'W', 'V'))


def oracle(config):
    A, B, C, W, V = matrices(config)
    P = solve_discrete_are(A, B, C.T @ C, np.eye(1))
    S = np.eye(1) + B.T @ P @ B
    K = -np.linalg.solve(S, B.T @ P @ A)
    Pi = solve_discrete_are(A.T, C.T, W, V)
    L = np.linalg.solve(C @ Pi @ C.T + V, C @ Pi).T
    E = sym(Pi - L @ C @ Pi)
    D = sym(Pi - E)
    Jstar = float(np.trace(P @ W) + np.trace(K.T @ S @ K @ E) + np.trace(V))
    return dict(P=P, S=S, K=K, Pi=Pi, L=L, E=E, D=D, Jstar=Jstar)


def missed_feedback(config, h, o=None):
    if o is None:
        o = oracle(config)
    A = np.asarray(config['A'])
    value = 0.
    for j in range(h):
        for ell in range(j):
            T = o['K'] @ np.linalg.matrix_power(A, ell)
            value += float(np.trace(o['S'] @ T @ o['D'] @ T.T))
    return value / h


def population(config, p, H=H):
    A, B, C, W, V = matrices(config)
    n = len(A)
    q = 2*p - 1
    Ptrain = solve_discrete_lyapunov(A, W + B @ B.T)
    Lp = np.zeros((n, q))
    E = Ptrain.copy()
    for i in range(p):
        gain = np.linalg.solve(C @ E @ C.T + V, C @ E).T
        J = np.eye(n) - gain @ C
        Lp = J @ Lp
        Lp[:, i:i+1] += gain
        E = sym(J @ E @ J.T + gain @ V @ gain.T)
        if i < p-1:
            Lp = A @ Lp
            Lp[:, p+i:p+i+1] += B
            E = sym(A @ E @ A.T + W)
    O = np.vstack([C @ np.linalg.matrix_power(A, j+1) for j in range(H)])
    T = np.zeros((H, H))
    for j in range(H):
        for ell in range(j+1):
            T[j, ell] = (C @ np.linalg.matrix_power(A, j-ell) @ B).item()
    G = np.hstack((O @ Lp, T))
    F = planner(G, q)
    o = oracle(config)
    Ac = A + B @ o['K']
    Fcorrected = np.vstack([o['K'] @ np.linalg.matrix_power(Ac, j) @ Lp for j in range(H)])
    return dict(G=G, F=F, Fcorrected=Fcorrected, Lp=Lp, Etrain=E, Ptrain=Ptrain)


def planner(G, q):
    Z, U = G[:, :q], G[:, q:]
    return -np.linalg.solve(np.eye(U.shape[1]) + U.T @ U, U.T @ Z)


def augmented(config, p, include_oracle=False, o=None):
    A, B, C, W, V = matrices(config)
    n = len(A)
    q = 2*p - 1
    d0 = n + q
    dim = d0 + (n if include_oracle else 0)
    Aa = np.zeros((dim, dim))
    Ba = np.zeros((dim, 1))
    Gnoise = np.zeros((dim, n+1))
    Z = np.zeros((q, dim)); Z[:, n:d0] = np.eye(q)
    O = np.zeros((1, dim)); O[0, n+p-1] = 1.
    Aa[:n, :n] = A; Ba[:n] = B; Gnoise[:n, :n] = np.eye(n)
    if p > 1:
        Aa[n:n+p-1, n+1:n+p] = np.eye(p-1)
    Aa[n+p-1:n+p, :n] = C @ A
    Ba[n+p-1:n+p] = C @ B
    Gnoise[n+p-1:n+p, :n] = C
    Gnoise[n+p-1, n] = 1.
    if p > 1:
        if p > 2:
            Aa[n+p:d0-1, n+p+1:d0] = np.eye(p-2)
        Ba[d0-1, 0] = 1.
    Tmean = None
    if include_oracle:
        if o is None:
            o = oracle(config)
        L = o['L']
        Aa[d0:, :n] = L @ C @ A
        Aa[d0:, d0:] = (np.eye(n) - L @ C) @ A
        Ba[d0:] = B
        Gnoise[d0:, :n] = L @ C
        Gnoise[d0:, n:] = L
        Tmean = np.zeros((n, dim)); Tmean[:, d0:] = np.eye(n)
    noise = np.zeros((n+1, n+1)); noise[:n, :n] = W; noise[n:, n:] = V
    Xi = sym(Gnoise @ noise @ Gnoise.T)
    return dict(A=Aa, B=Ba, Xi=Xi, Z=Z, O=O, mean=Tmean)


def stationary(config, F, p, h, mechanism=True, o=None, return_internal=False):
    """Exact stationary second moments in floating point, with oracle audit.

    No controller uses the oracle state. Appending its stable filter changes
    neither the physical dynamics nor the deployed finite-history controller.
    """
    if mechanism and o is None:
        o = oracle(config)
    a = augmented(config, p, include_oracle=mechanism, o=o)
    dim = len(a['A'])
    M, Om = np.eye(dim), np.zeros((dim, dim))
    phases = []
    for j in range(h):
        U = F[j:j+1] @ a['Z']
        phases.append((M.copy(), Om.copy(), U))
        M, Om = a['A'] @ M + a['B'] @ U, sym(a['A'] @ Om @ a['A'].T + a['Xi'])
    spectral = float(np.max(np.abs(np.linalg.eigvals(M))))
    physical = augmented(config, p, include_oracle=False)
    Mp = np.eye(len(physical['A']))
    for j in range(h):
        Mp = physical['A'] @ Mp + physical['B'] @ F[j:j+1] @ physical['Z']
    physical_spectral = float(np.max(np.abs(np.linalg.eigvals(Mp))))
    out = dict(stable=bool(physical_spectral < 1.), rho=physical_spectral, augmented_rho=spectral,
               J=None, D=None, B=None, decomposition_error=None, lyapunov_residual=None,
               covariance_min_eigenvalue=None)
    if physical_spectral >= 1.:
        return out
    if spectral >= 1.:
        raise RuntimeError('Stable physical controller but unstable augmented oracle filter.')
    P = sym(solve_discrete_lyapunov(M, Om))
    residual = np.linalg.norm(P - M @ P @ M.T - Om, ord='fro') / max(1., np.linalg.norm(P, ord='fro'))
    costs = []
    for Mj, Nj, Uj in phases:
        cov = Mj @ P @ Mj.T + Nj
        costs.append(float(np.trace(a['O'] @ cov @ a['O'].T) + np.trace(Uj @ P @ Uj.T)))
    J = float(np.mean(costs))
    out.update(J=J, phase_costs=costs, lyapunov_residual=float(residual),
               covariance_min_eigenvalue=float(np.min(np.linalg.eigvalsh(P))))
    if mechanism:
        A, B, _, _, _ = matrices(config)
        pred = a['mean'].copy()
        D = 0.
        direct_regret = 0.
        for Mj, Nj, Uj in phases:
            error = Uj - o['K'] @ pred
            D += float(np.trace(o['S'] @ error @ P @ error.T)) / h
            phaseerror = Uj - o['K'] @ a['mean'] @ Mj
            direct_regret += float(np.trace(o['S'] @ (phaseerror @ P @ phaseerror.T +
                                  o['K'] @ a['mean'] @ Nj @ a['mean'].T @ o['K'].T))) / h
            pred = A @ pred + B @ Uj
        Bh = missed_feedback(config, h, o)
        out.update(D=D, B=Bh, Jstar=o['Jstar'],
                   decomposition_error=float(J-o['Jstar']-D-Bh),
                   regret_identity_error=float(J-o['Jstar']-direct_regret),
                   repair_floor_margin=float(Bh-D) if h > 1 else None)
    if return_internal:
        out['_P'] = P; out['_M'] = M; out['_Omega'] = Om
    return out


def trajectory(config, case_index, rep, nmax=NS[-1]):
    """Stationary start, one raw exploration trajectory for every paired fit."""
    seed = np.random.SeedSequence([MASTER_SEED, case_index, rep])
    rng = np.random.Generator(np.random.PCG64(seed))
    A, B, C, W, V = matrices(config)
    T = nmax + H + 3
    P = solve_discrete_lyapunov(A, W + B @ B.T)
    x = np.linalg.cholesky(P) @ rng.standard_normal(len(A))
    inputs = rng.standard_normal(T)
    process = rng.standard_normal((T, len(A))) @ np.linalg.cholesky(W).T
    measurement = np.sqrt(V.item()) * rng.standard_normal(T)
    outputs = np.empty(T)
    for t in range(T):
        outputs[t] = (C @ x).item() + measurement[t]
        x = A @ x + B[:, 0] * inputs[t] + process[t]
    return outputs, inputs


def windows(outputs, inputs, nmax=NS[-1]):
    # Common t=3,...,nmax+2 ensures identical usable window counts.
    t = np.arange(3, nmax+3)
    history = np.column_stack([outputs[t+j] for j in range(-3, 1)] +
                              [inputs[t+j] for j in range(-3, 0)])
    future_inputs = np.column_stack([inputs[t+j] for j in range(H)])
    targets = np.column_stack([outputs[t+j] for j in range(1, H+1)])
    return np.hstack((history, future_inputs, targets))


def fit_from_scatter(scatter, p):
    q = 2*p - 1
    history_indices = [3] if p == 1 else list(range(7))
    feature_indices = history_indices + list(range(7, 7+H))
    gram = scatter[np.ix_(feature_indices, feature_indices)]
    cross = scatter[np.ix_(feature_indices, list(range(7+H, 7+2*H)))]
    G = np.linalg.solve(gram, cross).T
    return G, planner(G, q), float(np.linalg.cond(gram))
