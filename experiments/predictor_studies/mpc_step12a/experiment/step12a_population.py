"""Step 12A: ex ante population certificate, separately audited after creation.

No deployed finite-window covariance enters build_certificate(). Exact physical
costs appear only in audit_deployment(), imported from the existing Step 11 code.
Run: python step12a_population.py --run
"""
from pathlib import Path
from decimal import Decimal, localcontext
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import scipy
from scipy.linalg import solve_discrete_lyapunov

HERE = Path(__file__).resolve().parent
CORE_CANDIDATES = [HERE.parent / 'baseline/mpc_step11/experiment/step11_core.py',
                   HERE.parent.parent / 'mpc_step11/experiment/step11_core.py']
CORE_PATH = next((p for p in CORE_CANDIDATES if p.is_file()), None)
if CORE_PATH is None:
    raise FileNotFoundError('Expected the preserved Step 11 core in baseline/mpc_step11 or sibling mpc_step11.')
spec = importlib.util.spec_from_file_location('step11_core', CORE_PATH)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def scalar(x):
    return float(np.asarray(x).item())


def sym(x):
    return (x + x.T) / 2


def jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [jsonable(v) for v in x]
    return x


def inflate(x):
    return float(np.nextafter((1 + 1e-12) * x + 1e-14, np.inf))


def min_quadratic(coeff):
    """Exact candidate rule for an ascending quadratic on [-1,1]."""
    a0, a1, a2 = coeff
    one = a0 * 0 + 1
    points = [-one, one]
    if a2 > 0:
        vertex = -a1 / (2*a2)
        if -one < vertex < one:
            points.append(vertex)
    values = [a0 + a1*x + a2*x*x for x in points]
    index = min(range(len(values)), key=values.__getitem__)
    return values[index], points[index]


def transfer_polynomials(A, b, c, feedthrough=0, decimal=False):
    """Squared magnitudes of real two-state SISO transfer on |z|=1.

    Result is ascending coefficients in x=cos(omega). Decimal inputs are
    created from the stored IEEE float entries, not the rounded coefficients.
    """
    cast = Decimal.from_float if decimal else float
    a00, a01, a10, a11 = [cast(float(v)) for v in A.ravel()]
    b0, b1 = [cast(float(v)) for v in b.ravel()]
    c0row, c1row = [cast(float(v)) for v in c.ravel()]
    t = a00+a11
    d = a00*a11-a01*a10
    q1 = c0row*b0+c1row*b1
    q0 = c0row*(-a11*b0+a01*b1)+c1row*(a10*b0-a00*b1)
    denominator = [(1-d)**2+t*t, -2*t*(1+d), 4*d]
    if feedthrough == 0:
        numerator = [q1*q1+q0*q0, 2*q1*q0, q0*0]
    elif feedthrough == 1:
        r1, r0 = q1-t, d+q0
        numerator = [(1-r0)**2+r1*r1, 2*r1*(1+r0), 4*r0]
    else:
        raise ValueError('Only feedthrough 0 or 1 is used in this theorem.')
    return numerator, denominator


def analytic_hinf(A, b, c, feedthrough=0):
    """Unit-circle extrema plus independent 80-digit quadratic majorization.

    This validates the Hinf upper bound for the stored matrices. It does not
    claim interval verification of the preceding Riccati/Lyapunov solutions.
    """
    n, d = transfer_polynomials(A, b, c, feedthrough)
    n0,n1,n2=n; d0,d1,d2=d
    derivative = np.array([n2*d1-n1*d2, 2*(n2*d0-n0*d2), n1*d0-n0*d1])
    derivative = np.trim_zeros(derivative, trim='f')
    roots = np.roots(derivative) if len(derivative)>1 else np.array([])
    points = [-1., 1.]
    for z in roots:
        if abs(z.imag) <= 1e-10 and -1 <= z.real <= 1:
            points.append(float(z.real))
    values = [(n0+n1*x+n2*x*x)/(d0+d1*x+d2*x*x) for x in points]
    raw = float(np.sqrt(max(0., max(values))))
    upper = inflate(raw)
    with localcontext() as ctx:
        ctx.prec = 80
        nn, dd = transfer_polynomials(A,b,c,feedthrough,decimal=True)
        gg = Decimal.from_float(upper)
        majorant = [gg*gg*x-y for x,y in zip(dd,nn)]
        denmin, denarg = min_quadratic(dd)
        margin, arg = min_quadratic(majorant)
        checked = bool(denmin>0 and margin>=0)
        check = dict(precision_digits=80,
                     denominator_min=str(denmin), denominator_argmin=str(denarg),
                     majorant_min=str(margin), majorant_argmin=str(arg),
                     passed=checked,
                     denominator_coefficients=[str(x) for x in dd],
                     numerator_coefficients=[str(x) for x in nn])
    if not checked:
        raise ArithmeticError(f'Analytic Hinf majorant check failed: {check}')
    return dict(raw=raw,upper=upper,feedthrough=feedthrough,
                numerator=n,denominator=d,
                candidates=points,candidate_squared_magnitudes=values,
                critical_polynomial_descending=derivative,
                check=check)


def l1_upper(A,b,c,terms=64):
    """Impulse absolute sum plus a weighted-Lyapunov geometric tail.

    P-A'PA=I implies ||A||_P=sqrt(1-1/lambda_max(P)).
    The remainder after M terms is bounded by
    ||c A^M P^-1/2|| ||P^1/2 b||/(1-r).
    """
    P=sym(solve_discrete_lyapunov(A.T,np.eye(len(A))))
    lam=np.linalg.eigvalsh(P)
    r=float(np.sqrt(max(0.,1-1/lam[-1])))
    if r>=1 or lam[0]<=0:
        raise ArithmeticError('Lyapunov contraction did not certify a stable tail.')
    Ap=np.eye(len(A)); partial=0.
    for j in range(terms):
        partial+=abs(scalar(c@Ap@b));Ap=Ap@A
    row=c@Ap
    tail=np.sqrt(max(0.,scalar(row@np.linalg.solve(P,row.T))) *
                 max(0.,scalar(b.T@P@b)))/(1-r)
    total=float(partial+tail)
    residual=float(np.linalg.norm(P-A.T@P@A-np.eye(len(A)),ord='fro'))
    return dict(upper=inflate(total),raw=total,partial=partial,tail=float(tail),
                terms=terms,contraction=r,metric=P,lyapunov_residual=residual)


def nominal_state_plan(A,B,C,H):
    O=np.vstack([C@np.linalg.matrix_power(A,j+1) for j in range(H)])
    T=np.zeros((H,H))
    for j in range(H):
        for ell in range(j+1):
            T[j,ell]=scalar(C@np.linalg.matrix_power(A,j-ell)@B)
    return -np.linalg.solve(np.eye(H)+T.T@T,T.T@O)


def window_maps(A,B,C,W,V,L,p):
    prior=sym(solve_discrete_lyapunov(A,W+B@B.T))
    cov=prior.copy(); F=None; Ns=[]; gains=[]; posteriors=[]
    for i in range(p):
        Li=np.linalg.solve(C@cov@C.T+V,C@cov).T
        J=np.eye(len(A))-Li@C
        if i==0:
            F=J.copy()
        else:
            F=J@A@F
            Ns=[J@A@N for N in Ns]
        Ns.append(Li-L)
        gains.append(Li)
        cov=sym(J@cov@J.T+Li@V@Li.T)
        posteriors.append(cov)
        if i<p-1:
            cov=sym(A@cov@A.T+W)
    return dict(Ptrain=prior,Fp=F,Ns=Ns,gains=gains,posteriors=posteriors)


def build_certificate(config,p,H=10,mode='standard_H10_primary'):
    """Ex ante bound: never calls population() or stationary()."""
    A,B,C,W,V=core.matrices(config)
    o=core.oracle(config)
    K,S,L=o['K'],o['S'],o['L']
    KH=nominal_state_plan(A,B,C,H)[:1] if mode=='standard_H10_primary' else K.copy()
    AH=A+B@KH
    rho=float(max(abs(np.linalg.eigvals(AH))))
    if rho>=1:
        raise ArithmeticError('Reference planner must be stable.')
    Sy=C@o['Pi']@C.T+V
    D=sym(L@Sy@L.T)
    M0=sym(solve_discrete_lyapunov(AH,D))
    Q0=sym(AH@M0@AH.T)
    delta=KH-K
    Dref=max(0.,float(np.trace(S@delta@M0@delta.T)))
    B2=float(np.trace(S@K@D@K.T))/2
    wm=window_maps(A,B,C,W,V,L,p)
    Fp,Ns=wm['Fp'],wm['Ns']
    prior_cov=Fp@Q0@Fp.T
    innovation_covs=[N@Sy@N.T for N in Ns]
    prior_energy=float(np.trace(S@KH@prior_cov@KH.T))
    innovation_energies=[float(np.trace(S@KH@T@KH.T)) for T in innovation_covs]
    energy2=max(0.,prior_energy+sum(innovation_energies))
    eta=analytic_hinf(AH,B,KH@Fp)
    kappa=analytic_hinf(AH,B,delta,feedthrough=1)
    eta_l1=l1_upper(AH,B,KH@Fp)
    kappa_l1_term=l1_upper(AH,B,delta)
    kappa_l1=inflate(1+kappa_l1_term['raw'])
    def upper(e,k):
        return float((np.sqrt(Dref)+k*np.sqrt(energy2)/(1-e))**2) if e<1 else None
    U=upper(eta['upper'],kappa['upper'])
    Ul1=upper(eta_l1['upper'],kappa_l1)
    return dict(plant=config['name'],group=config['group'],p=p,H=H,h=1,mode=mode,
                matrices=dict(A=A,B=B,C=C,W=W,V=V,P=o['P'],S=S,K=K,
                              Pi=o['Pi'],L=L,Sy=Sy,D=D,KH=KH,AH=AH,
                              deltaK=delta,M0=M0,Q0=Q0),
                reference_rho=rho,window=wm,forcing=dict(
                    forgotten_prior_covariance=prior_cov,
                    innovation_covariances=innovation_covs,
                    forgotten_prior_energy=prior_energy,
                    innovation_energies=innovation_energies,E2=energy2),
                eta=eta,kappa=kappa,eta_l1=eta_l1,
                kappa_l1=dict(upper=kappa_l1,strict_transfer=kappa_l1_term),
                Dref=Dref,B2=B2,U=U,U_l1=Ul1,
                U_over_B2=U/B2 if U is not None else None,
                U_l1_over_B2=Ul1/B2 if Ul1 is not None else None,
                small_gain_certified=eta['upper']<1,
                beats_h2_floor_certified=bool(U is not None and U<B2),
                beats_h2_floor_l1_certified=bool(Ul1 is not None and Ul1<B2),
                reference_lyapunov_residual=float(np.linalg.norm(M0-AH@M0@AH.T-D,'fro')))


def audit_deployment(config,cert):
    """Separate evaluator: actual deployed covariance is validation only."""
    p,H=cert['p'],cert['H']
    population=core.population(config,p,H)
    F=population['F'] if cert['mode']=='standard_H10_primary' else population['Fcorrected']
    result=core.stationary(config,F,p,1)
    KH=cert['matrices']['KH']; Lp=population['Lp']
    gain_match=float(np.linalg.norm(F[:1]-KH@Lp,'fro'))
    U=cert['U']; D=result['D']; B2=cert['B2']
    # This is a diagnostic resolution scale, not a rigorous roundoff enclosure.
    resolution=100*np.finfo(float).eps*max(1.,abs(result['J']),abs(result['Jstar']),abs(D),abs(U or 0.))
    slack=None if D is None or U is None else U-D
    if U is None:
        status='inapplicable_small_gain'
    elif slack>resolution:
        status='resolved_pass'
    elif slack < -resolution:
        status='resolved_failure'
    else:
        status='unresolved_at_float_resolution'
    check=dict(plant=cert['plant'],p=p,mode=cert['mode'],
               gain_factorization_residual=gain_match,
               eta_majorization=cert['eta']['check'],
               kappa_majorization=cert['kappa']['check'],
               actual=result,
               U_minus_actualD=slack,
               bound_applicable=U is not None,
               bound_check_status=status,
               bound_validated=(True if status=='resolved_pass' else False if status=='resolved_failure' else None),
               floating_point_resolution_scale=resolution,
               actual_penalty_below_resolution=abs(D)<=resolution,
               actual_penalty_negative_raw=bool(D<0),
               exact_repair_beats_floor=bool(D is not None and D<B2),
               cost_identity_residual=result.get('decomposition_error'))
    return result,check


def summarize(rows,checks):
    summary=dict(total_rows=len(rows),all_majorization_checks_passed=all(
        c['eta_majorization']['passed'] and c['kappa_majorization']['passed'] for c in checks),
        all_deployments_stable=all(c['actual']['stable'] for c in checks),
        applicable_bound_count=sum(c['bound_applicable'] for c in checks),
        inapplicable_bound_count=sum(not c['bound_applicable'] for c in checks),
        resolved_bound_pass_count=sum(c['bound_check_status']=='resolved_pass' for c in checks),
        resolved_bound_failure_count=sum(c['bound_check_status']=='resolved_failure' for c in checks),
        unresolved_at_float_resolution_count=sum(c['bound_check_status']=='unresolved_at_float_resolution' for c in checks),
        raw_negative_penalty_count=sum(c['actual_penalty_negative_raw'] for c in checks),
        all_resolved_applicable_U_bounds_validated=all(c['bound_validated'] for c in checks
            if c['bound_check_status'] in ('resolved_pass','resolved_failure')),
        max_gain_factorization_residual=max(c['gain_factorization_residual'] for c in checks),
        max_cost_identity_residual=max(abs(c['cost_identity_residual']) for c in checks),
        plants=[])
    for name in dict.fromkeys(r['plant'] for r in rows):
        item=dict(plant=name)
        for mode in ('standard_H10_primary','riccati_corrected_secondary'):
            rr=[r for r in rows if r['plant']==name and r['mode']==mode]
            cc=[c for c in checks if c['plant']==name and c['mode']==mode]
            item[mode]=dict(
                B2=rr[0]['B2'],Dref=rr[0]['Dref'],
                certified_histories=[r['p'] for r in rr if r['beats_h2_floor_certified']],
                l1_certified_histories=[r['p'] for r in rr if r['beats_h2_floor_l1_certified']],
                exact_histories_beating_floor=[c['p'] for c in cc if c['exact_repair_beats_floor']],
                first_certified_history=next((r['p'] for r in rr if r['beats_h2_floor_certified']),None),
                first_l1_certified_history=next((r['p'] for r in rr if r['beats_h2_floor_l1_certified']),None),
                first_exact_history_beating_floor=next((c['p'] for c in cc if c['exact_repair_beats_floor']),None),
                values=[dict(p=r['p'],U_over_B2=r['U_over_B2'],
                             U=r['U'],actual_D=c['actual']['D'],B2=r['B2'],
                             U_l1_over_B2=r['U_l1_over_B2'],
                             actual_D_over_B2=c['actual']['D']/r['B2'],
                             eta=r['eta']['upper'],rho=c['actual']['rho'])
                        for r,c in zip(rr,cc)])
        summary['plants'].append(item)
    return summary


def run():
    protocol=json.loads((HERE/'protocol.json').read_text())
    configs=core.plants()
    if len(configs)!=12 or sum(c['group']=='reciprocal_coupled' for c in configs)!=9:
        raise RuntimeError('Frozen plant population does not match the Step 11 source.')
    source_paths=[HERE/'protocol.json',Path(__file__),CORE_PATH]
    manifest=dict(started_utc=datetime.now(timezone.utc).isoformat(),
                  python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                  sources={os.path.relpath(p,HERE.parent):hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in source_paths},
                  certificate_build_completed_before_deployment_audit=True)
    # Build every ex ante certificate before running any deployed-cost evaluator.
    rows=[build_certificate(c,p,H=protocol['prediction_horizon'],mode=mode)
          for c in configs for mode in protocol['planner_modes'] for p in protocol['history_lengths']]
    (HERE/'population_results.json').write_text(json.dumps(jsonable(rows),indent=2,allow_nan=False)+'\n')
    byname={c['name']:c for c in configs}; checks=[]
    for row in rows:
        actual,check=audit_deployment(byname[row['plant']],row)
        checks.append(check)
    summary=summarize(rows,checks)
    (HERE/'numerical_checks.json').write_text(json.dumps(jsonable(checks),indent=2,allow_nan=False)+'\n')
    (HERE/'summary.json').write_text(json.dumps(jsonable(summary),indent=2,allow_nan=False)+'\n')
    manifest['completed_utc']=datetime.now(timezone.utc).isoformat()
    (HERE/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='plants'},indent=2))
    for item in summary['plants']:
        s=item['standard_H10_primary'];r=item['riccati_corrected_secondary']
        print(item['plant'],'standard',s['certified_histories'],
              'l1',s['l1_certified_histories'],'exact',s['exact_histories_beating_floor'],
              'corrected',r['certified_histories'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.run:
        run()
