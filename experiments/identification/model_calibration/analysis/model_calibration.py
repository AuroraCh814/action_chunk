"""Model-only scalar gain calibration for a SISO order-two innovations fit.

No true plant or evaluation outcomes enter this module. All costs below use
unit innovation variance; a positive fitted variance multiplies every cost
and therefore does not change the selected gain. Numerical root tolerances
are explicit and logged. This is not an interval-certified learned guarantee.
"""
from __future__ import annotations
import numpy as np
from numpy.polynomial import Polynomial as Poly
from scipy.linalg import solve_discrete_lyapunov


def model_terms(A,B,C,K):
    A=np.asarray(A,float).reshape(2,2)
    B=np.asarray(B,float).reshape(2,1)
    C=np.asarray(C,float).reshape(1,2)
    K=np.asarray(K,float).reshape(2,1)
    if not all(np.all(np.isfinite(v)) for v in (A,B,C,K)):
        raise ValueError('Nonfinite fitted matrix.')
    adj=np.array([[A[1,1],-A[0,1]],[-A[1,0],A[0,0]]])
    Abar=A-K@C
    return dict(A=A,B=B,C=C,K=K,t0=float(np.trace(A)),
        t1=float((C@B).item()),d0=float(np.linalg.det(A)),
        d1=float((C@adj@B).item()),tb=float(np.trace(Abar)),
        db=float(np.linalg.det(Abar)),Abar=Abar)


def stability_interval(terms):
    """The full open Schur interval, from the three affine Jury conditions."""
    t0,t1,d0,d1=(terms[k] for k in ('t0','t1','d0','d1'))
    lines=[(1-t0+d0,-t1+d1),(1+t0+d0,t1+d1),(1-d0,-d1)]
    lo,hi=-np.inf,np.inf
    for alpha,beta in lines:
        if beta==0:
            if alpha<=0:return None,lines
        elif beta>0:lo=max(lo,-alpha/beta)
        else:hi=min(hi,-alpha/beta)
    return ((float(lo),float(hi)) if lo<hi else None),lines


def objective_polynomials(terms, midpoint=0., halfwidth=1.):
    """N(x),D(x) for Jhat/sigma²=N/D, k=midpoint+halfwidth*x."""
    k=Poly([midpoint,halfwidth]);t=terms['t0']+terms['t1']*k
    d=terms['d0']+terms['d1']*k;tb=terms['tb'];db=terms['db']
    denominator=(1-d)*((1+d)*(1+d)-t*t)
    variance_numerator=(1+d)*(1+tb*tb+db*db-2*db*d)+2*db*t*t-2*tb*(1+db)*t
    numerator=(1+k*k)*variance_numerator
    return numerator,denominator


def model_cost(A,B,C,K,k):
    """Direct independent covariance evaluation, unit innovation variance."""
    A=np.asarray(A,float).reshape(2,2);B=np.asarray(B,float).reshape(2,1)
    C=np.asarray(C,float).reshape(1,2);K=np.asarray(K,float).reshape(2,1)
    M=A+B*k@C;noise=K+B*k
    rho=float(np.max(np.abs(np.linalg.eigvals(M))))
    if not np.isfinite(rho) or rho>=1:
        return dict(stable=False,J=None,rho=rho)
    P=solve_discrete_lyapunov(M,noise@noise.T);P=(P+P.T)/2
    residual=float(np.linalg.norm(P-M@P@M.T-noise@noise.T)/max(1.,np.linalg.norm(P)))
    mineig=float(np.linalg.eigvalsh(P).min())
    value=float((1+k*k)*(1+(C@P@C.T).item()))
    reliable=bool(np.all(np.isfinite(P)) and np.isfinite(value) and value>0 and residual<1e-8
                  and mineig>=-1e-8*max(1.,np.linalg.norm(P,2)))
    return dict(stable=True,J=value,rho=rho,lyapunov_residual=residual,
                covariance_min_eigenvalue=mineig,reliable=reliable)


def select_gain(A,B,C,K,base_gain,*,coefficient_trim=1e-12,
                root_imag_tol=1e-7,root_residual_tol=1e-7,
                boundary_zero_tol=1e-10):
    """Select a numerically global stationary minimum of the learned model.

    The actual action is alpha*(base_gain*y), alpha=k/base_gain. A zero
    baseline gain has no multiplicative recalibration and is unavailable.
    If the innovations numerator has a near-unit-circle zero, generic boundary
    divergence is not assumed: this degenerate case is explicitly unresolved.
    All candidate gains, interval constraints and numerical diagnostics return.
    """
    out=dict(status='unresolved',k=None,alpha=None,base_gain=float(base_gain),
             uses_true_plant=False,innovation_variance_normalized=1.,
             candidates=[],coefficient_trim=coefficient_trim,
             root_imag_tol=root_imag_tol,root_residual_tol=root_residual_tol,
             boundary_zero_tol=boundary_zero_tol)
    if not np.isfinite(base_gain):out['status']='invalid_baseline_gain';return out
    if base_gain==0:out['status']='zero_baseline_gain';return out
    try:terms=model_terms(A,B,C,K)
    except Exception as exc:out['status']='invalid_model';out['error']=str(exc);return out
    interval,lines=stability_interval(terms)
    out['jury_affine_conditions']=[list(v) for v in lines]
    out['interval']=None if interval is None else list(interval)
    if interval is None:out['status']='no_model_stable_gain';return out
    lo,hi=interval
    if not np.isfinite(lo) or not np.isfinite(hi):
        if terms['t1']==0 and terms['d1']==0:
            check=model_cost(A,B,C,K,0.)
            if check.get('reliable',False):
                out.update(status='selected',k=0.,alpha=0.,J_model_unit=check['J'],
                           model_evaluation=check,degenerate_zero_input_output_transfer=True)
            else:out['status']='degenerate_model_evaluation_failure'
        else:out['status']='nonfinite_interval_numerical_failure'
        return out
    numerator_eigs=np.linalg.eigvals(terms['Abar'])
    circle_distance=float(np.min(np.abs(np.abs(numerator_eigs)-1)))
    out['innovations_numerator_unit_circle_distance']=circle_distance
    if circle_distance<=boundary_zero_tol:
        out['status']='boundary_cancellation_unresolved';return out
    # On finite stable intervals, absence of a unit-circle numerator zero
    # guarantees boundary cost divergence. All global minimizers are interior
    # roots of N'D-ND'. Work on x in(-1,1), retaining the untrimmed derivative
    # for Newton refinement and residual verification.
    mid=(lo+hi)/2;half=(hi-lo)/2
    if half<=0 or not np.isfinite(half):out['status']='interval_numerical_failure';return out
    num,den=objective_polynomials(terms,mid,half)
    deriv=num.deriv()*den-num*den.deriv()
    co=np.asarray(deriv.coef,dtype=float)
    scale=float(np.max(np.abs(co)))
    if not np.isfinite(scale) or scale==0:
        out['status']='degenerate_stationarity_polynomial';return out
    normalized=co/scale
    degree=len(normalized)-1
    while degree>0 and abs(normalized[degree])<coefficient_trim:degree-=1
    dropped=float(np.sum(np.abs(normalized[degree+1:])))
    rootpoly=Poly(normalized[:degree+1]);fullpoly=Poly(normalized)
    out.update(stationarity_coefficients=normalized.tolist(),root_degree=degree,
               dropped_coefficient_l1=dropped,midpoint=mid,halfwidth=half)
    roots=rootpoly.roots()
    out['all_stationary_roots']=[[float(z.real),float(z.imag)] for z in roots]
    seen=[]
    for z in roots:
        if abs(z.imag)>root_imag_tol*(1+abs(z.real)):continue
        x=float(z.real)
        if not -1<x<1:continue
        for _ in range(6):
            slope=float(fullpoly.deriv()(x))
            if slope==0 or not np.isfinite(slope):break
            trial=x-float(fullpoly(x))/slope
            if not -1<trial<1 or not np.isfinite(trial):break
            if abs(trial-x)<1e-14:x=trial;break
            x=trial
        residual=abs(float(fullpoly(x)))/max(1.,float(np.sum(np.abs(normalized))))
        if residual>root_residual_tol:continue
        if any(abs(x-old)<1e-9 for old in seen):continue
        seen.append(x);k=float(mid+half*x)
        check=model_cost(A,B,C,K,k)
        margins=[alpha+beta*k for alpha,beta in lines]
        record=dict(x=x,k=k,alpha=k/base_gain,stationary_residual=residual,
                    jury_margins=margins,model_evaluation=check,
                    J_polynomial=float(num(x)/den(x)))
        record['valid']=bool(min(margins)>0 and check.get('reliable',False)
            and abs(record['J_polynomial']-check['J'])<1e-7*max(1.,abs(check['J'])))
        out['candidates'].append(record)
    good=[r for r in out['candidates'] if r['valid']]
    if not good:out['status']='no_reliable_stationary_candidate';return out
    selected=min(good,key=lambda r:(r['model_evaluation']['J'],abs(r['k']),r['k']))
    out.update(status='selected',k=selected['k'],alpha=selected['alpha'],
               J_model_unit=selected['model_evaluation']['J'],
               model_evaluation=selected['model_evaluation'],
               selected_jury_margins=selected['jury_margins'],
               selected_stationary_residual=selected['stationary_residual'])
    return out
