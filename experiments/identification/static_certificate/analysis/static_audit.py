"""Exact scalar benchmark for Step 14A. No chunk fitting or optimization."""
from fractions import Fraction as F
from decimal import Decimal, localcontext
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

S=F(1359,160); A=F(3,4); R=F(1); W2=F(1)
C=R*(1-A*A)+S*W2
D=R*(1+A*A)+S*W2
Q=[16621929,32672656,-69662432,41422096,230400]
def pmul(p,q):
    out=[F(0)]*(len(p)+len(q)-1)
    for i,x in enumerate(p):
        for j,y in enumerate(q):out[i+j]+=x*y
    return out
def pdiff(p):return [i*p[i] for i in range(1,len(p))]
# Exact polynomial identity underlying the derivative proof.
num=[1942011,-2186631,228640,-257440]
den=[7,-25,-16,16]
left=pmul(pdiff(num),den); right=pmul(num,pdiff(den))
der=[x-y for x,y in zip(left,right)]
assert der==[2*x for x in Q]+[0]
def poly(co,x):
    v=F(0)
    for c in reversed(co): v=v*x+c
    return v

def cost(g):
    return (S+g*g)*(C-D*g)/(S*(1+g)*((1-g)**2-A*A))
def dec(f):
    with localcontext() as ctx:
        ctx.prec=50
        return str(Decimal(f.numerator)/Decimal(f.denominator))

lo,hi=F(-1),F(0)
while hi-lo>F(1,10**16):
    mid=(lo+hi)/2
    if poly(Q,mid)<0:lo=mid
    else:hi=mid
assert poly(Q,lo)<0<poly(Q,hi)
# All factors below are positive on this negative isolating interval.
jlo=(S+hi*hi)*(C-D*hi)/(S*(1+hi)*((1-lo)**2-A*A))
jhi=(S+lo*lo)*(C-D*lo)/(S*(1+lo)*((1-hi)**2-A*A))
assert F('15.29724686545655')<jlo<jhi<F('15.29724686545656')
print('g isolate exact',str(lo),str(hi))
print('g isolate decimal',dec(lo),dec(hi))
print('Jstar enclosures',dec(jlo),dec(jhi))
g=F(-3,10); k=float(g)/np.sqrt(float(S))
b=np.sqrt(float(S)); Mat=np.array([[0,b],[0,.75]]); B=np.array([[0.],[1.]]); Obs=np.array([[1.,0.]])
Ak=Mat+B*k*Obs
P=solve_discrete_lyapunov(Ak,np.diag([.5,1.])+k*k*.5*(B@B.T))
jlyap=(1+k*k)*(float((Obs@P@Obs.T)[0,0])+.5)
assert abs(jlyap-float(cost(g)))<1e-12
rho=float(max(abs(np.linalg.eigvals(Ak))))
result={
 'parameters':{'a':'3/4','s':'1359/160','w1':'1/2','w2':'1','V':'1/2'},
 'stability_interval_g':['-1','1/4'],
 'cost_numerator_coeff_ascending':[1942011,-2186631,228640,-257440],
 'cost_denominator':'13590*(1+g)*(16*g**2-32*g+7)',
 'derivative_numerator_q_coeff_ascending':Q,
 'derivative':'2*q(g)/(13590*((1+g)*(16*g**2-32*g+7))**2)',
 'q_minus1':str(poly(Q,F(-1))),'q_zero':str(poly(Q,F(0))),
 'q_derivative_lower_negative_interval':32672656-921600,
 'q_lower_nonnegative_interval':str(F(16621929)-F(69662432,16)),
 'global_minimizer_g_interval_exact':[str(lo),str(hi)],
 'global_minimizer_g_interval_decimal':[dec(lo),dec(hi)],
 'global_minimum_cost_interval_decimal':[dec(jlo),dec(jhi)],
 'witness':{'g':str(g),'k':k,'cost_exact':str(cost(g)),'cost':float(cost(g)),
            'independent_lyapunov_cost':jlyap,'spectral_radius':rho}
}
Path(__file__).with_name('static_audit_results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
