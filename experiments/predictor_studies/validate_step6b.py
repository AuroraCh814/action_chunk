"""Exact rational and symbolic checks, independent of the covariance formula.

Requires sympy. Numeric grid validation is in step6b_conditions.py.
"""
import json
import sympy as s
from step6b_conditions import HERE, family_pair


def stationary(M,N):
    x,y,z=s.symbols('x y z');X=s.Matrix([[x,y],[y,z]])
    R=X-M*X*M.T-N
    A,b=s.linear_eq_to_matrix([R[0,0],R[0,1],R[1,1]],[x,y,z])
    sol=A.inv()*b
    X=s.Matrix([[sol[0],sol[1]],[sol[1],sol[2]]])
    assert X-M*X*M.T-N==s.zeros(2)
    return X


def exact_case(a,alpha,estimator):
    q=w=ru=s.Rational(1);r=a*a
    coupling_squared=alpha/(1-alpha)-r*alpha
    beta=alpha if estimator=='steady_gain_reset' else coupling_squared*(w+ru)/(coupling_squared*(w+ru)+q*(1-r))
    g=r*alpha*beta;f=a*(1-alpha);v=coupling_squared
    assert alpha/(1-alpha)-r*alpha==v
    if estimator=='steady_gain_reset': assert beta/(1-beta)-r*beta==v*w/q
    M1=s.Matrix([[0,1],[-g,a]]);N1=s.diag(q/v,w)
    M2=s.Matrix([[-g,a],[-g*(a+f),r]])
    N2=s.Matrix([[w+q/v,a*w],[a*w,(1+r)*w]])
    X1=stationary(M1,N1);X2=stationary(M2,N2)
    J1=s.factor((v+g*g)*X1[0,0])
    J2=s.factor(((v+g*g*(1+f*f))*X2[0,0]+v*X2[1,1]+q)/2)
    delta=s.factor(J2-J1)
    margins=[]
    for M in [M1,M2]:
        t=s.trace(M);d=M.det();mm=[1-d,1-t+d,1+t+d]
        assert all(x>0 for x in mm);margins.append([str(x) for x in mm])
    ref=family_pair(float(a),float(s.sqrt(v)),1.,estimator=estimator)
    assert abs(float(delta)-ref['delta'])<1e-12
    p=alpha/(1-alpha);e=1/(1-r+r*alpha)
    Jstar=1+p+(1+p)*r*alpha**2*e
    B2=(1+p)*r**2*alpha**3*e/2
    penalties=[s.factor(J1-Jstar),s.factor(J2-Jstar-B2)]
    assert all(x>=0 for x in penalties)
    return dict(a=str(a),alpha=str(alpha),c_squared=str(v),c=float(s.sqrt(v)),
        estimator=estimator,beta=str(beta),g=str(g),f=str(f),
        J1=str(J1),J2=str(J2),delta=str(delta),delta_decimal=float(delta),
        J1_decimal=float(J1),J2_decimal=float(J2),jury_margins=margins,
        Jstar=str(s.factor(Jstar)),B2=str(s.factor(B2)),
        estimation_penalties=[str(x) for x in penalties],
        exact_lyapunov_residual_zero=True,scalar_riccati_equations_verified=True)


def symbolic_checks():
    a,b,c,d,x,y,z=s.symbols('a b c d x y z')
    M=s.Matrix([[a,b],[c,d]]);N=s.Matrix([[x,y],[y,z]])
    t=s.trace(M);dd=M.det();D=(1-dd)*((1+dd)**2-t*t)
    R=(1+dd-(1-dd)*t*t)*N-t*dd*(M*N+N*M.T)+(1+dd)*M*N*M.T
    residual=R-M*R*M.T-D*N
    assert all(s.expand(v)==0 for v in residual)
    a,w=s.symbols('a w',positive=True);r=a*a
    M1=s.Matrix([[0,1],[-r,a]])
    X1=w/(1-r**3)*s.Matrix([[1+r,a],[a,1+r]])
    assert all(s.factor(v)==0 for v in X1-M1*X1*M1.T-s.diag(0,w))
    M2=s.Matrix([[-r,a],[-a*r,r]]);N2=w*s.Matrix([[1,a],[a,1+r]])
    X2=w*s.Matrix([[1+r,a*(1+r)],[a*(1+r),1+r+r*r]])
    assert M2*M2==s.zeros(2)
    assert all(s.factor(v)==0 for v in X2-M2*X2*M2.T-N2)
    delta=s.factor(s.trace(X2)/2-X1[0,0])
    target=w*r*r*(1-2*r-2*r*r-r**3)/(2*(1-r**3))
    assert s.factor(delta-target)==0
    return dict(cayley_hamilton_covariance_identity=True,limiting_covariances=True,
        nilpotent_two_step_limit=True,limiting_gap_factorization=True,
        sympy_version=s.__version__)


def main():
    checks=symbolic_checks();proto=json.loads((HERE/'protocol_step6b.json').read_text())
    rows=[]
    for cfg in proto['exact_rational_certificates']:
        for est in ['steady_gain_reset','population']:
            rows.append(exact_case(s.Rational(cfg['a']),s.Rational(cfg['alpha']),est))
    out=dict(method='Exact rational stationary equations solved by independent three-variable elimination; symbolic identities. These selected examples are exact certificates, unlike floating-point grid checks.',
             checks=checks,cost_certificates=len(rows)*2,gap_certificates=len(rows),rows=rows)
    (HERE/'step6b_rational_certificates.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(dict(checks=checks,gaps=[{k:r[k] for k in ['a','alpha','estimator','delta_decimal']} for r in rows]),indent=2))


if __name__=='__main__':main()
