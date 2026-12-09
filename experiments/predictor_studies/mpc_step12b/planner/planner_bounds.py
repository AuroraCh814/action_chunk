"""Finite-error propagation for the complete direct multistep planner.

History errors are right-weighted by an arbitrary SPD history metric W.
No function ignores uncertainty in the future-input predictor block.
"""
import numpy as np


def planner(G, q):
    Z, U = G[:, :q], G[:, q:]
    return -np.linalg.solve(np.eye(U.shape[1]) + U.T @ U, U.T @ Z)


def sqrt_spd(W):
    w, v = np.linalg.eigh((W+W.T)/2)
    if w[0] <= 0:
        raise ValueError('The history metric must be positive definite.')
    return (v*np.sqrt(w))@v.T


def op(M):
    return float(np.linalg.norm(M, 2))


def constants(G, q, W, history_factor=None):
    """Constants for global spectral- and local Frobenius-error balls."""
    Z, U = np.asarray(G)[:, :q], np.asarray(G)[:, q:]
    H = U.shape[1]
    F = planner(G, q)
    A = np.eye(H) + U.T@U
    aev, avec = np.linalg.eigh(A)
    Ai2 = (avec / np.sqrt(aev)) @ avec.T
    W2 = sqrt_spd(W) if history_factor is None else np.asarray(history_factor)
    if not np.allclose(W2@W2.T,W,rtol=1e-9,atol=1e-11):
        raise ValueError('history_factor must satisfy L L^T = W.')
    Fb, Rb = F@W2, (Z+U@F)@W2
    a = op(Ai2)
    alpha = op(U@Ai2)
    lam = float(np.linalg.norm(Ai2[:, 0]))
    r, g = op(Rb), np.sqrt(1+op(Fb)**2)
    c = a*r + alpha*g
    # Exact first-row derivative with respect to row-major vec([D W^1/2,E]).
    Jac = np.zeros((q, G.size))
    for k in range(G.size):
        dG = np.zeros_like(G); dG.flat[k] = 1.
        Db, Eu = dG[:, :q], dG[:, q:]
        linear = -np.linalg.solve(A, Eu.T@Rb + U.T@(Db+Eu@Fb))
        Jac[:, k] = linear[0]
    return dict(Z=Z,U=U,F=F,A=A,Ai2=Ai2,W2=W2,Fb=Fb,Rb=Rb,
                a=a,alpha=alpha,lam=lam,r=r,g=float(g),c=float(c),
                global_constant=float(r+.5*g),jacobian=Jac,
                local_linear_constant=op(Jac))


def normalized_jacobian(c, output_factor):
    """Derivative wrt row-major normalized error T, where Ebar=B T.

    B may be any chosen square-root factor of the prediction-residual
    covariance. The history factor used in constants() must match the
    statistical feature normalization, not merely have the same covariance.
    """
    B=np.asarray(output_factor)
    d=c['jacobian'].shape[1]//B.shape[0]
    return c['jacobian']@np.kron(B,np.eye(d))


def local_remainder_radius(e, c):
    """Uniform remainder after the linear planner derivative (spectral input).

    Returns None if the sufficient preconditioned inverse condition fails.
    This condition is needed by this local bound, not by planner existence.
    """
    t=2*c['alpha']*c['a']*e+c['a']**2*e**2
    if t>=1:
        return None
    return c['lam']/(1-t)*(t*c['c']*e+c['a']*c['g']*e**2)


def normalized_uniform_bound(epsilon, c, output_factor):
    """Uniform bound when ||T||F <= epsilon and Ebar=output_factor @ T."""
    B=np.asarray(output_factor)
    e=op(B)*float(epsilon)
    J=normalized_jacobian(c,B)
    rem=normalized_remainder_radius(float(epsilon),c,B)
    local=op(J)*epsilon+rem if rem is not None else None
    glob=c['global_constant']*e
    return dict(bound=min(glob,local) if local is not None else glob,
                global_bound=glob,local_bound=local,remainder_bound=rem,
                normalized_linear_constant=op(J),whitened_error_radius=e)


def normalized_remainder_radius(epsilon, c, output_factor):
    """Residual-geometry version of the finite planner remainder.

    Assumes ||T||F <= epsilon and Ebar=B T. Retains B inside nominal
    products before taking norms, instead of multiplying every constant by
    ||B||. It is never larger than local_remainder_radius(||B||epsilon,c)
    when both use exact arithmetic and the latter is applicable.
    """
    B=np.asarray(output_factor); e=float(epsilon)
    m=op(B)
    bB=op(B.T@c['U']@c['Ai2'])
    rB=op(B.T@c['Rb'])
    cB=c['a']*rB+bB*c['g']
    t=2*c['a']*bB*e+(c['a']*m*e)**2
    if t>=1:
        return None
    return c['lam']/(1-t)*(t*cB*e+c['a']*m*m*c['g']*e**2)


def refined_normalized_constants(c, output_factor):
    """Additional finite-error constants; does not alter frozen main bounds.

    Uses the exact Frobenius-induced linear RHS map and the shared Frobenius
    budget between history and future-input blocks for the quadratic RHS.
    """
    B=np.asarray(output_factor); H=B.shape[0];q=c['Fb'].shape[1]
    Jpre=np.zeros((H*q,H*(q+H)))
    for k in range(H*(q+H)):
        T=np.zeros((H,q+H));T.flat[k]=1.
        Db,Eu=B@T[:,:q],B@T[:,q:]
        V=c['Ai2']@(Eu.T@c['Rb']+c['U'].T@(Db+Eu@c['Fb']))
        Jpre[:,k]=V.ravel()
    m=op(B)
    bB=op(B.T@c['U']@c['Ai2'])
    old_c=c['a']*op(B.T@c['Rb'])+bB*c['g']
    f=op(c['Fb'])
    return dict(m=m,bB=bB,c_linear=min(old_c,op(Jpre)),
                c_linear_triangle=old_c,c_linear_jacobian=op(Jpre),
                quadratic_split_constant=(f+np.sqrt(1+f*f))/2)


def refined_normalized_remainder_radius(epsilon,c,output_factor,rc=None):
    if rc is None:
        rc=refined_normalized_constants(c,output_factor)
    e=float(epsilon)
    t=2*c['a']*rc['bB']*e+(c['a']*rc['m']*e)**2
    if t>=1:
        return None
    return c['lam']/(1-t)*(t*rc['c_linear']*e+
           c['a']*rc['m']**2*rc['quadratic_split_constant']*e**2)


def uniform_bound(epsilon, c, error_norm='fro'):
    """Bound ||(fhat-f)W^1/2|| for a full whitened predictor error ball.

    The global bound works for spectral or Frobenius error epsilon. The
    sharper Jacobian bound below requires Frobenius error epsilon. Strict
    preconditioned inverse condition is used only for the local bound.
    """
    e=float(epsilon)
    global_value=c['global_constant']*e
    t=2*c['alpha']*c['a']*e + c['a']**2*e**2
    local=None; remainder=None
    if error_norm=='fro' and t<1:
        remainder=c['lam']/(1-t)*(t*c['c']*e+c['a']*c['g']*e**2)
        local=c['local_linear_constant']*e+remainder
    return dict(bound=min(global_value,local) if local is not None else global_value,
                global_bound=global_value,local_bound=local,
                local_remainder_bound=remainder,preconditioned_change_bound=t)


def realized_bounds(Ghat, G, q, W, c=None):
    """Exact finite-error identity and conservative realized-direction bounds."""
    if c is None:
        c=constants(G,q,W)
    Zh, Uh = Ghat[:, :q], Ghat[:, q:]
    Dz, Eu = Zh-c['Z'], Uh-c['U']
    Ah=np.eye(Uh.shape[1])+Uh.T@Uh
    Qb=Dz@c['W2']+Eu@c['Fb']
    V1=Eu.T@c['Rb']+c['U'].T@Qb
    V2=Eu.T@Qb
    exact=-np.linalg.solve(Ah,Eu.T@c['Rb']+Uh.T@Qb)
    linear=-np.linalg.solve(c['A'],V1)
    dA=Ah-c['A']
    remainder=-np.linalg.solve(Ah,V2+dA@linear)
    first_inverse=np.linalg.solve(Ah,np.eye(len(Ah))[:,0])
    direction_bound=(np.linalg.norm(Eu@first_inverse)*c['r']+
                     np.linalg.norm(Uh@first_inverse)*op(Qb))
    # This sharper a posteriori remainder uses the actual perturbation matrices.
    rem_bound=(np.linalg.norm(first_inverse)*
               (op(V2)+op(dA@linear)))
    Ebar=np.hstack((Dz@c['W2'],Eu))
    predicted=planner(Ghat,q)@c['W2']-c['Fb']
    return dict(exact_error=float(np.linalg.norm(exact[0])),
                direction_bound=float(direction_bound),
                linear_error=float(np.linalg.norm(linear[0])),
                exact_remainder=float(np.linalg.norm(remainder[0])),
                remainder_bound=float(rem_bound),
                directional_linear_bound=float(np.linalg.norm(linear[0])+rem_bound),
                predictor_fro=float(np.linalg.norm(Ebar,'fro')),
                predictor_spectral=op(Ebar),
                normal_identity_residual=float(np.max(np.abs(exact-predicted))),
                remainder_identity_residual=float(np.max(np.abs(exact-linear-remainder))),
                global_spectral_bound=uniform_bound(op(Ebar),c,'spectral')['bound'],
                uniform_fro=uniform_bound(np.linalg.norm(Ebar,'fro'),c,'fro'))
