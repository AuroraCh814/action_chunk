"""Right-projected finite predictor error bounds for the response condition.

The normalized action error is g=(fhat-f0)L, with LL'=Gamma.  For any
fixed q-by-k matrix W, this module retains the error in gW rather than
bounding it by ||g|| ||W||.  All predictor blocks remain learned.
"""
from pathlib import Path
import importlib.util
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'baseline/mpc_step12c'
if not BASE.exists(): BASE=ROOT.parent/'mpc_step12c'
spec=importlib.util.spec_from_file_location('step12c_row_geometry_response',BASE/'planner/row_geometry.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)

def op(M): return float(np.linalg.norm(M,2))
def sym(M): return (M+M.T)/2

def right_projection_geometry(c,B,W,geometry=None):
    """Fixed maps of row-major normalized full predictor error T.

    Output maps q,x,linear correspond to QW,XW,-v'XW.  Shared maps
    b,s,l,a correspond to D,S1,S1v,Dv and are taken from geometry.
    Matrix outputs use row-major vectorization and Euclidean output norm,
    which is their Frobenius norm. No output singular direction is removed.
    """
    if geometry is None: geometry=old.row_geometry(c,B)
    W=np.asarray(W,dtype=float)
    if W.ndim==1: W=W[:,None]
    H,q=c['Fb'].shape
    if W.ndim!=2 or W.shape[0]!=q: raise ValueError('W must have q rows.')
    action=np.kron(np.eye(H),W.T)
    maps={'q':action@geometry['maps']['q'],
          'x':action@geometry['maps']['x'],
          'linear':W.T@geometry['maps']['linear']}
    return dict(maps=maps,map_norms={k:op(J) for k,J in maps.items()},
                W=W,output_shape=(H,W.shape[1]),action_output_dimension=W.shape[1],
                A_norm=geometry['A_norm'])

def right_bound(shared,projected,A_norm):
    """Bound ||gW|| from simultaneous shared and projected norms.

    shared has b,s,l,a; projected has q,x,linear.  Values may be actual
    projected norms or proved simultaneous confidence upper bounds.
    """
    return old.row_bound({**{k:float(shared[k]) for k in ('b','s','l','a')},
                          **{k:float(projected[k]) for k in ('q','x','linear')}},A_norm)

def psd_upper_factor(covariance):
    """Numerical PSD factor with explicitly recorded conservative repair.

    Material negative eigenvalues are rejected.  If roundoff makes the
    smallest eigenvalue nonpositive, add a documented scalar diagonal
    shift to the symmetrized input.  No eigenvalue is silently discarded.
    This is floating-point evaluation, not formal interval verification.
    """
    M=sym(np.asarray(covariance,dtype=float))
    eig,V=np.linalg.eigh(M)
    tol=64*np.finfo(float).eps*max(1.,op(M))*len(M)
    if eig[0] < -tol: raise ValueError('Covariance has a material negative eigenvalue.')
    shift=max(0.,-float(eig[0])+tol) if eig[0]<=0 else 0.
    vals=eig+shift
    if min(vals)<0: raise RuntimeError('PSD repair failed.')
    E=(V*np.sqrt(vals))@V.T
    upper=M+shift*np.eye(len(M))
    info=dict(minimum_input_eigenvalue=float(eig[0]),maximum_input_eigenvalue=float(eig[-1]),
              diagonal_shift=shift,negative_eigenvalue_tolerance=float(tol),
              factor_residual=float(np.max(abs(E@E.T-upper))),
              material_negative_rejected=True,
              interpretation='Explicit PSD upper envelope of floating-point covariance; not interval certification.')
    return E,info

def response_weights(population,L):
    """Forcing covariance and response impulse weights in one normalization.

    The existing impulse sequence is Z M^j b, j=0,...,J-1.  The retained
    analytic tail bounds sum_{j>=J} ||L^-1 Z M^j b||.  Its value is invariant
    under replacing the Cholesky factor of Gamma by another square root:
    the two whitenings differ by an orthogonal matrix.
    """
    L=np.asarray(L,dtype=float);Gamma=np.asarray(population['Gamma'])
    if not np.allclose(L@L.T,Gamma,rtol=1e-9,atol=1e-11):
        raise ValueError('History factor does not represent exploration covariance.')
    Ea,psd=psd_upper_factor(population['Sigma_z'])
    forcing=np.linalg.solve(L,Ea)
    impulses=np.asarray(population['impulse_z'])
    Wj=np.linalg.solve(L,impulses.T).T
    return dict(forcing=forcing,impulses=[w[:,None] for w in Wj],
                forcing_factor=Ea,covariance_factor_audit=psd,
                impulse_count=len(Wj),tail_beta=float(population['tail']['beta_tail']),
                alpha=op(forcing),beta=float(population['beta']),
                history_factor_residual=float(np.max(abs(L@L.T-Gamma))))

def response_bound(forcing_bound,impulse_bounds,full_gain_bound,weights,population):
    """Combine one simultaneous event with componentwise valid fallbacks."""
    full=float(full_gain_bound)
    forcing_direct=float(forcing_bound)
    loop_direct=float(sum(impulse_bounds)+weights['tail_beta']*full)
    forcing_uniform=float(population['nu'])*full
    loop_uniform=float(population['beta'])*full
    forcing=min(forcing_direct,forcing_uniform)
    loop=min(loop_direct,loop_uniform)
    gamma=float(population['gap_sqrt']);kappa=float(population['kappa'])
    lhs=kappa*forcing+gamma*loop
    bound=(np.sqrt(population['U'])+kappa*forcing/(1-loop))**2 if loop<1 else None
    return dict(forcing_bound=forcing,loop_bound=loop,
                forcing_direct=forcing_direct,forcing_uniform=forcing_uniform,
                loop_direct=loop_direct,loop_uniform=loop_uniform,
                tail_contribution=weights['tail_beta']*full,
                response_lhs=lhs,response_rhs=gamma,certificate=bool(gamma>0 and loop<1 and lhs<gamma),
                stability=bool(loop<1),decision_penalty_bound=bound,
                cost_margin=None if bound is None else float(population['B2']-bound))

def realized_right(T,c,B,W,geometry=None,matrix_norm='fro'):
    """Evaluate projected error identity and a finite remainder for auditing."""
    if geometry is None: geometry=old.row_geometry(c,B)
    values=old.projected_quantities(T,c,B)
    W=np.asarray(W,dtype=float)
    if W.ndim==1: W=W[:,None]
    norm=lambda V: float(np.linalg.norm(V,'fro')) if matrix_norm=='fro' and V.ndim==2 else op(V)
    shared={k:norm(values[k]) for k in ('b','s','l','a')}
    projected={k:norm(values[k]@W) for k in ('q','x','linear')}
    result=right_bound(shared,projected,geometry['A_norm'])
    D=values['b'];S=values['s']+D.T@D;M=np.eye(len(S))+S
    error=-values['v']@np.linalg.solve(M,values['x']+D.T@values['q'])@W
    linear=values['linear']@W
    remainder=error-linear
    identity=values['v']@S@np.linalg.solve(M,(values['x']+D.T@values['q'])@W)-values['v']@D.T@values['q']@W
    result.update(exact_error=op(error),exact_remainder=op(remainder),
                  exact_linear=op(linear),identity_residual=float(np.max(abs(identity-remainder))),
                  bound_slack=result['bound']-op(error),remainder_slack=result['remainder']-op(remainder))
    return result
