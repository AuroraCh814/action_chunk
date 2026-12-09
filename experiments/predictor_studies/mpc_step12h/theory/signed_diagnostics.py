"""Exact retrospective attribution of learned h=1 repair cost.

Plant/population quantities are auditor-only. No confidence or data-only
selection claim is made. This module does not call the sufficient bound.
"""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov


def scalar(x):
    return float(np.asarray(x).item())


def sym(x):
    return (x + x.T) / 2


def planner_differential(G0, dG, q):
    """Exact Frechet derivative of F=−(I+U'U)^{-1}U'Z at G0=[Z,U]."""
    Z, U = G0[:, :q], G0[:, q:]
    dZ, dU = dG[:, :q], dG[:, q:]
    normal = np.eye(U.shape[1])+U.T@U
    F0 = -np.linalg.solve(normal, U.T@Z)
    return -np.linalg.solve(normal, dU.T@Z+U.T@dZ+(dU.T@U+U.T@dU)@F0)


def raw_learning_split(G0, Ghat, feature_scatter, target_feature_scatter,
                       feature_covariance, n_windows, gradient):
    """Equivalent score/Gram/planner split without whitening or large maps.

    Scatter blocks are uncentered as in the project's zero-mean OLS. The
    population feature covariance is fixed, not its empirical estimate.
    Under the preserved independent exploration policy it is diag(Gamma,I_H).
    """
    G0, Ghat = np.asarray(G0), np.asarray(Ghat)
    q = np.asarray(gradient).shape[-1]
    sample_cov = np.asarray(feature_scatter)/n_windows
    residual_cross = np.asarray(target_feature_scatter)/n_windows-G0@sample_cov
    score_perturbation = np.linalg.solve(feature_covariance, residual_cross.T).T
    fit_perturbation = Ghat-G0
    linear = lambda dG: scalar(np.asarray(gradient)@planner_differential(G0,dG,q)[:1].T)
    F0 = -np.linalg.solve(np.eye(G0.shape[0])+G0[:,q:].T@G0[:,q:],G0[:,q:].T@G0[:,:q])
    Fhat = -np.linalg.solve(np.eye(Ghat.shape[0])+Ghat[:,q:].T@Ghat[:,q:],Ghat[:,q:].T@Ghat[:,:q])
    score = linear(score_perturbation)
    gram = linear(fit_perturbation-score_perturbation)
    fitted_linear = linear(fit_perturbation)
    action_linear = scalar(np.asarray(gradient)@(Fhat[:1]-F0[:1]).T)
    return dict(score=score,gram_signed=gram,planner_signed=action_linear-fitted_linear,
                linear_predictor=fitted_linear,linear_action=action_linear,
                score_gram_identity_error=abs(score+gram-fitted_linear))


def geometry(pop):
    M, b, Z, c, Sigma = [np.asarray(pop[k], float) for k in ('M', 'b', 'Z', 'c', 'Sigma')]
    S = float(pop['S'])
    P = sym(solve_discrete_lyapunov(M.T, S*c.T@c))
    w = S*c+b.T@P@M
    return dict(M=M, b=b, Z=Z, c=c, Sigma=Sigma, S=S, P=P,
                w=w, r=S+scalar(b.T@P@b), gradient=2*w@Sigma@Z.T,
                D0=S*scalar(c@Sigma@c.T))


def decompose(pop, df, Xi, cost_map=None, normalized_fit=None, normalized_score=None,
              prepared=None):
    """Stable-fit exact scalar components; retain unstable result explicitly.

    df is the first-action coefficient change (1 x (2p-1)). Xi is the SAME
    augmented driving-noise covariance for nominal and learned dynamics.
    The optional predictor arrays use the Step12F normalization and C-order
    vectorization. All three must be supplied together to split the linear
    action term into regression score, Gram, and nonlinear planner terms.
    """
    g = geometry(pop) if prepared is None else prepared
    M, b, Z, c, Sigma, S = [g[k] for k in ('M','b','Z','c','Sigma','S')]
    df = np.asarray(df, float).reshape(1, Z.shape[0])
    Xi = sym(np.asarray(Xi, float))
    L = df@Z
    Mhat = M+b@L
    rho = float(np.max(abs(np.linalg.eigvals(Mhat))))
    out = dict(stable=bool(rho < 1), rho=rho, D0=g['D0'])
    if rho >= 1:
        out.update(Dhat=None, change=None, covariance_signed=None, quadratic=None,
                   linear_action=None, score=None, gram_signed=None,
                   planner_signed=None, decomposition_error=None)
        return out
    Shat = sym(solve_discrete_lyapunov(Mhat, Xi))
    Dhat = S*scalar((c+L)@Shat@(c+L).T)
    linear = scalar(g['gradient']@df.T)
    covariance = 2*scalar(g['w']@(Shat-Sigma)@L.T)
    quadratic = g['r']*scalar(L@Shat@L.T)
    out.update(Dhat=Dhat, change=Dhat-g['D0'], linear_action=linear,
               covariance_signed=covariance, quadratic=quadratic,
               decomposition_error=abs(Dhat-g['D0']-linear-covariance-quadratic),
               lyapunov_residual=float(np.linalg.norm(Shat-Mhat@Shat@Mhat.T-Xi)),
               covariance_min_eigenvalue=float(np.linalg.eigvalsh(Shat)[0]))
    optional = (cost_map, normalized_fit, normalized_score)
    if all(x is not None for x in optional):
        j = np.asarray(cost_map).reshape(1, -1)
        T = np.asarray(normalized_fit).ravel(order='C')
        C = np.asarray(normalized_score).ravel(order='C')
        score = scalar(j@C)
        gram = scalar(j@(T-C))
        planner = linear-scalar(j@T)
        out.update(score=score, gram_signed=gram, planner_signed=planner,
                   five_term_error=abs(out['change']-score-gram-planner-covariance-quadratic))
    elif any(x is not None for x in optional):
        raise ValueError('Supply all three normalized predictor inputs or none.')
    return out
