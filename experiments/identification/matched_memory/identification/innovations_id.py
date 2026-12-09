"""Fixed-lag ARX followed by a rank-n innovations-model realization.

The learner functions fit and fit_from_cov use observed input/output moments
only. The known plant and oracle filter are accepted ONLY by separately named
population/audit functions. This is a classical predictor realization baseline,
not a claim to implement every weighting step of PBSID_opt or a new algorithm.

Convention: y_t=C xi_t+e_t; xi_{t+1}=A xi_t+B u_t+K e_t.
ARX feature order is [y_{t-1},...,y_{t-q},u_{t-1},...,u_{t-q}].
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov


def _sym(x):
    return (x+x.T)/2


def realize(coefficients, q=20, n=2):
    """Realize the first q-1 finite ARX coefficients with balanced SVD.

    There are r=q//2 Hankel block rows and c=q-r block columns. The lag-q
    coefficient is fitted, but is not in the Hankel matrix. No stability
    projection, parameter clipping, pole selection, or plant input is used.
    """
    theta=np.asarray(coefficients,dtype=float).reshape(-1)
    if theta.shape!=(2*q,) or not np.all(np.isfinite(theta)):
        raise ValueError('Expected 2*q finite SISO coefficients.')
    r=q//2; c=q-r
    if n<1 or r-1<n or 2*c<n:
        raise ValueError('Hankel and shifted observability dimensions must support n.')
    # Markov coefficient k: [C Abar^(k-1) B, C Abar^(k-1) K].
    markov=np.column_stack((theta[q:],theta[:q]))
    hankel=np.empty((r,2*c))
    for i in range(r):
        for j in range(c):
            hankel[i,2*j:2*j+2]=markov[i+j]
    U,s,Vh=np.linalg.svd(hankel,full_matrices=False)
    tol=np.finfo(float).eps*max(hankel.shape)*s[0]
    if s[n-1]<=tol:
        raise np.linalg.LinAlgError('Estimated Hankel does not support supplied model order.')
    # Canonical sign choice affects coordinates only, not transfer functions.
    signs=np.sign(U[np.argmax(np.abs(U[:,:n]),axis=0),np.arange(n)])
    signs[signs==0]=1.
    Un=U[:,:n]*signs
    Vn=Vh[:n,:]*signs[:,None]
    observability=Un*np.sqrt(s[:n])[None,:]
    controllability=np.sqrt(s[:n])[:,None]*Vn
    O0=observability[:-1]; O1=observability[1:]
    Abar,_,rank,_=np.linalg.lstsq(O0,O1,rcond=None)
    if rank<n:
        raise np.linalg.LinAlgError('Shifted observability factor is rank deficient.')
    C=observability[:1].copy()
    B=controllability[:,:1].copy(); K=controllability[:,1:2].copy()
    A=Abar+K@C
    if not all(np.all(np.isfinite(v)) for v in (A,B,C,K)):
        raise FloatingPointError('Nonfinite realized model.')
    reconstructed=np.vstack([(C@np.linalg.matrix_power(Abar,k)@np.hstack((B,K))).reshape(2)
                              for k in range(q)])
    scale=max(1.,float(np.linalg.norm(markov)))
    diagnostics=dict(q=int(q),known_order=int(n),hankel_rows=r,hankel_columns=c,
        hankel_lags_used=q-1,arx_lags_fitted=q,
        hankel_singular_values=s.tolist(),hankel_rank_n_tail_norm=float(np.linalg.norm(s[n:])),
        hankel_rank_n_relative_tail=float(np.linalg.norm(s[n:])/max(np.linalg.norm(s),np.finfo(float).tiny)),
        observability_shift_condition=float(np.linalg.cond(O0)),
        observability_shift_relative_residual=float(np.linalg.norm(O0@Abar-O1)/max(1.,np.linalg.norm(O1))),
        markov_realization_relative_residual=float(np.linalg.norm(reconstructed-markov)/scale),
        rho_A=float(np.max(np.abs(np.linalg.eigvals(A)))),
        rho_Abar=float(np.max(np.abs(np.linalg.eigvals(Abar)))),
        stability_projection=False,uses_true_plant=False,
        algorithm='fixed_lag_arx_unweighted_hankel_svd_observability_shift')
    return dict(A=A,B=B,C=C,K=K,diagnostics=diagnostics)


def fit_from_cov(gram,cross,target_variance,q=20,n=2,n_samples=None):
    """Fit from mean-normalized observed moments, not scatter sums.

    gram=E_N[z z']; cross=E_N[y z']; target_variance=E_N[y^2].
    Dependent overlapping windows are accepted as deterministic observations;
    this function makes no independence or inferential guarantee.
    """
    gram=_sym(np.asarray(gram,dtype=float));cross=np.asarray(cross,dtype=float).reshape(-1)
    if gram.shape!=(2*q,2*q) or cross.shape!=(2*q,):
        raise ValueError('Moment dimensions must match 2*q features.')
    if not (np.all(np.isfinite(gram)) and np.all(np.isfinite(cross)) and np.isfinite(target_variance)):
        raise ValueError('Moments must be finite.')
    if n_samples is not None and n_samples<2*q:
        raise np.linalg.LinAlgError('Fewer ARX rows than regressors; underdetermined fit rejected.')
    evals=np.linalg.eigvalsh(gram)
    tol=np.finfo(float).eps*(2*q)*max(abs(evals[-1]),1.)
    if evals[0]<=tol:
        raise np.linalg.LinAlgError('ARX Gram matrix is not numerically positive definite.')
    theta=np.linalg.solve(gram,cross)
    result=realize(theta,q=q,n=n)
    residual=float(target_variance-2*theta@cross+theta@gram@theta)
    # No clipping: materially negative residual is a numerical/data error.
    if residual < -1e-10*max(1.,float(abs(target_variance))):
        raise FloatingPointError('Negative ARX residual variance beyond roundoff.')
    result['coefficients']=theta
    result['diagnostics'].update(n_samples=None if n_samples is None else int(n_samples),
        gram_min_eigenvalue=float(evals[0]),gram_condition=float(evals[-1]/evals[0]),
        normal_equation_relative_residual=float(np.linalg.norm(gram@theta-cross)/max(1.,np.linalg.norm(cross))),
        arx_residual_variance=residual,target_second_moment=float(target_variance),
        zero_mean_no_intercept=True,moment_normalization='per_regression_row')
    return result


def observed_moments(u,y,q=20):
    u=np.asarray(u,dtype=float).reshape(-1);y=np.asarray(y,dtype=float).reshape(-1)
    if len(u)!=len(y) or len(y)<=q:
        raise ValueError('u,y must have equal length greater than q.')
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(y))):
        raise ValueError('u,y must be finite.')
    t=np.arange(q,len(y))
    Z=np.column_stack([y[t-j] for j in range(1,q+1)]+[u[t-j] for j in range(1,q+1)])
    Y=y[t];N=len(t)
    return Z.T@Z/N,Y@Z/N,float(Y@Y/N),N


def fit(u,y,q=20,n=2):
    gram,cross,var,N=observed_moments(u,y,q=q)
    return fit_from_cov(gram,cross,var,q=q,n=n,n_samples=N)


def population_moments(plant,q=20):
    """Auditor-only moments under stationary unit-variance iid input.

    The model class is SISO, independent white process/measurement/input
    noises and strictly causal physical dynamics. No such moments enter fit.
    """
    A,B,C,W,V=(np.asarray(plant[k],dtype=float) for k in ('A','B','C','W','V'))
    if B.shape!=(len(A),1) or C.shape!=(1,len(A)) or V.size!=1:
        raise ValueError('Population audit is defined for SISO plants only.')
    if max(abs(np.linalg.eigvals(A)))>=1:
        raise ValueError('Stationary exploratory population requires stable A.')
    P=_sym(solve_discrete_lyapunov(A,W+B@B.T))
    powA=[np.linalg.matrix_power(A,k) for k in range(q+1)]
    var=float((C@P@C.T+V).item())
    cyy=[var]+[float((C@powA[k]@P@C.T).item()) for k in range(1,q+1)]
    cyu=[float((C@powA[k]@B).item()) for k in range(q)]
    gram=np.zeros((2*q,2*q))
    for i in range(q):
        for j in range(q):
            gram[i,j]=cyy[abs(i-j)]
            # y[t-(i+1)] includes u[t-(j+1)] iff j>i.
            gram[i,q+j]=cyu[j-i-1] if j>i else 0.
    gram[q:,:q]=gram[:q,q:].T
    gram[q:,q:]=np.eye(q)
    cross=np.array(cyy[1:]+cyu)
    return gram,cross,var


def oracle_innovations(plant):
    """Auditor-only exact infinite-history innovations model."""
    A,B,C,W,V=(np.asarray(plant[k],dtype=float) for k in ('A','B','C','W','V'))
    Pi=solve_discrete_are(A.T,C.T,W,V)
    L=np.linalg.solve(C@Pi@C.T+V,C@Pi).T
    return dict(A=A.copy(),B=B.copy(),C=C.copy(),K=A@L,
                innovation_variance=float((C@Pi@C.T+V).item()),
                diagnostics=dict(uses_true_plant=True,source='oracle_infinite_history'))


def population(plant,q=20,n=2):
    """Auditor-only finite-ARX population limit, not an oracle learner."""
    gram,cross,var=population_moments(plant,q=q)
    result=fit_from_cov(gram,cross,var,q=q,n=n)
    oracle=oracle_innovations(plant)
    A,B,C,K=(oracle[k] for k in ('A','B','C','K'));Ab=A-K@C
    mark=np.vstack([(C@np.linalg.matrix_power(Ab,k)@np.hstack((B,K))).reshape(2)
                    for k in range(q)])
    infinite_theta=np.r_[mark[:,1],mark[:,0]]
    result['diagnostics'].update(uses_true_plant=True,source='finite_q_population_projection',
        finite_arx_infinite_markov_absolute_error=float(np.linalg.norm(result['coefficients']-infinite_theta)),
        finite_arx_infinite_markov_relative_error=float(np.linalg.norm(result['coefficients']-infinite_theta)/max(1.,np.linalg.norm(infinite_theta))),
        oracle_Abar_rho=float(max(abs(np.linalg.eigvals(Ab)))),
        oracle_innovation_variance=oracle['innovation_variance'],
        population_arx_excess_prediction_variance=float(result['diagnostics']['arx_residual_variance']-oracle['innovation_variance']))
    return result
