"""Exact scalar global static-feedback benchmark for Step17B.3.

The plant has A=[[e,c],[0,a]], B=[beta,1]', C=[1,0], W=I,V=1.
All arithmetic for the cost polynomial, complete stability interval, Sturm
root counts and final cost bounds uses fractions.Fraction. No gain grid or
local optimization is used. Returned floating bounds are rounded outward.
This certifies the static benchmark, not floating-point learned chunk costs.
"""
from fractions import Fraction as F
from functools import lru_cache
import math


def rational(x):
    if isinstance(x,F): return x
    if isinstance(x,float):
        q=F(str(x)).limit_denominator(1000000)
        if abs(float(q)-x)>1e-14: raise ValueError('use an exact rational string')
        return q
    return F(x)


def trim(p):
    p=list(map(rational,p))
    while len(p)>1 and p[-1]==0: p.pop()
    return p or [F(0)]


def add(p,q):
    r=[F(0)]*max(len(p),len(q))
    for i,v in enumerate(p): r[i]+=v
    for i,v in enumerate(q): r[i]+=v
    return trim(r)


def scale(p,s): return trim([rational(s)*v for v in p])
def sub(p,q): return add(p,scale(q,-1))


def mul(p,q):
    r=[F(0)]*(len(p)+len(q)-1)
    for i,a in enumerate(p):
        for j,b in enumerate(q): r[i+j]+=a*b
    return trim(r)


def deriv(p): return trim([i*p[i] for i in range(1,len(p))])


def value(p,x):
    out=F(0)
    for v in reversed(p): out=out*x+v
    return out


def divrem(p,q):
    p=trim(p);q=trim(q)
    if q==[0]: raise ZeroDivisionError
    quotient=[F(0)]*max(1,len(p)-len(q)+1)
    while p!=[0] and len(p)>=len(q):
        j=len(p)-len(q);v=p[-1]/q[-1]
        quotient[j]=v
        p=sub(p,[F(0)]*j+scale(q,v))
    return trim(quotient),trim(p)


def det3(M):
    return add(sub(mul(M[0][0],sub(mul(M[1][1],M[2][2]),mul(M[1][2],M[2][1]))),
                   mul(M[0][1],sub(mul(M[1][0],M[2][2]),mul(M[1][2],M[2][0])))),
               mul(M[0][2],sub(mul(M[1][0],M[2][1]),mul(M[1][1],M[2][0]))))


def sturm_sequence(p):
    p=trim(p)
    if len(p)<2:return [p]
    out=[p,deriv(p)]
    while out[-1]!=[0]:
        _,r=divrem(out[-2],out[-1])
        if r==[0]:break
        r=scale(r,-1)
        # Positive normalization preserves signs, reducing rational growth.
        r=scale(r,1/abs(r[-1]))
        out.append(r)
    return out


def variations(seq,x):
    signs=[]
    for p in seq:
        v=value(p,x)
        if v:signs.append(1 if v>0 else -1)
    return sum(a!=b for a,b in zip(signs,signs[1:]))


def isolate_roots(p,lo,hi,width):
    """Isolate every distinct real root in (lo,hi); endpoints must not be roots."""
    p=trim(p);seq=sturm_sequence(p)
    if value(p,lo)==0 or value(p,hi)==0:raise ValueError('endpoint derivative root')
    count=variations(seq,lo)-variations(seq,hi)
    todo=[(lo,hi,count)];found=[];steps=0
    while todo:
        l,r,n=todo.pop();steps+=1
        if steps>20000:raise RuntimeError('root isolation did not converge')
        if n==0:continue
        if n==1 and r-l<=width:
            found.append((l,r));continue
        m=(l+r)/2
        denominator=3
        while value(p,m)==0:
            m=((denominator-1)*l+r)/denominator
            denominator+=1
            if denominator>len(p)+5:raise RuntimeError('failed to find nonroot split')
        vl,vm,vr=variations(seq,l),variations(seq,m),variations(seq,r)
        assert vl-vr==n and vl>=vm>=vr
        todo.extend([(l,m,vl-vm),(m,r,vm-vr)])
    return sorted(found),count,steps


def interval_mul(x,y):
    vals=[a*b for a in x for b in y]
    return min(vals),max(vals)


def interval_value(p,x):
    out=(F(0),F(0))
    for v in reversed(p):
        lo,hi=interval_mul(out,x)
        out=lo+v,hi+v
    return out


def cost_polynomials(a,e,c,beta):
    a,e,c,beta=map(rational,(a,e,c,beta))
    one=[F(1)];k=[F(0),F(1)];k2=mul(k,k);m=[e,beta]
    # Symmetric Lyapunov system in [S11,S12,S22].
    L=[[sub(one,mul(m,m)),scale(m,-2*c),[-c*c]],
       [scale(mul(m,k),-1),sub(sub(one,scale(m,a)),scale(k,c)),[-c*a]],
       [scale(k2,-1),scale(k,-2*a),[1-a*a]]]
    q=[add(one,scale(k2,beta*beta)),scale(k2,beta),add(one,k2)]
    denominator=det3(L)
    L1=[[q[i],L[i][1],L[i][2]] for i in range(3)]
    numerator_s11=det3(L1)
    numerator=mul(add(one,k2),add(numerator_s11,denominator))
    T=[a+e,beta];D=[a*e,a*beta-c]
    factors=[sub(one,D),add(sub(one,T),D),add(add(one,T),D)]
    assert denominator==mul(mul(factors[0],factors[1]),factors[2])
    return numerator,denominator,factors


def stable_interval(factors):
    lo=None;hi=None
    for p in factors:
        v=p[0];s=p[1] if len(p)>1 else F(0)
        if s>0:lo=max(lo,-v/s) if lo is not None else -v/s
        elif s<0:hi=min(hi,-v/s) if hi is not None else -v/s
        elif v<=0:raise ValueError('empty Schur set')
    if lo is None or hi is None or lo>=hi:raise ValueError('benchmark requires nonempty bounded Schur interval')
    assert all(value(p,(lo+hi)/2)>0 for p in factors)
    return lo,hi


def bound_float(q,direction):
    return math.nextafter(float(q),-math.inf if direction=='lower' else math.inf)


@lru_cache(maxsize=None)
def global_static_benchmark(a='2/3',e='0',c='10',beta='0',root_width='1e-24'):
    """Return a certified bracket on inf_{Schur k} E[y^2+u^2].

    Inputs should be exact rational strings. Fractions and simple rational
    floats are accepted. The result contains exact rational bounds alongside
    outward floating bounds. The maximum root interval width is fixed, and
    all roots are counted, including any non-minimizing critical points.
    """
    a,e,c,beta=map(rational,(a,e,c,beta));width=rational(root_width)
    p,d,factors=cost_polynomials(a,e,c,beta)
    lo,hi=stable_interval(factors)
    # Positive numerator and positive interior denominator prove divergent
    # costs at both boundaries, so a global minimizer is interior.
    if not (value(d,lo)==0 and value(d,hi)==0 and value(p,lo)>0 and value(p,hi)>0):
        raise ValueError('boundary-divergence certificate unavailable')
    derivative_numerator=sub(mul(deriv(p),d),mul(p,deriv(d)))
    roots,n,steps=isolate_roots(derivative_numerator,lo,hi,width)
    if not n:raise RuntimeError('no interior stationary point despite divergent boundaries')
    candidates=[]
    for l,r in roots:
        pn=interval_value(p,(l,r));dn=interval_value(d,(l,r))
        if dn[0]<=0:raise ValueError('root interval too wide for positive denominator')
        values=[v/w for v in pn for w in dn]
        lower,upper=min(values),max(values)
        midpoint=(l+r)/2;feasible=value(p,midpoint)/value(d,midpoint)
        assert lower<=feasible<=upper
        candidates.append(dict(gain_interval_exact=[str(l),str(r)],
            cost_interval_exact=[str(lower),str(upper)],
            feasible_gain_exact=str(midpoint),feasible_cost_exact=str(feasible),
            gain_interval=[float(l),float(r)],
            cost_interval=[bound_float(lower,'lower'),bound_float(upper,'upper')]))
    lower=min(F(q['cost_interval_exact'][0]) for q in candidates)
    witness=min(candidates,key=lambda q:F(q['feasible_cost_exact']))
    upper=F(witness['feasible_cost_exact'])
    assert lower<=upper
    return dict(parameters={'a':str(a),'e':str(e),'c':str(c),'beta':str(beta)},
        e_exact=str(e), beta_exact=str(beta),
        J_static_lower=bound_float(lower,'lower'),J_static_upper=bound_float(upper,'upper'),
        stable_gain_interval_exact=[str(lo),str(hi)],
        stable_gain_interval=[float(lo),float(hi)],
        cost_numerator_ascending=[str(v) for v in p],
        cost_denominator_ascending=[str(v) for v in d],
        jury_factors_ascending=[[str(v) for v in f] for f in factors],
        derivative_numerator_ascending=[str(v) for v in derivative_numerator],
        derivative_root_count=n,root_isolation_steps=steps,
        root_width_exact=str(width),critical_points=candidates,
        optimum_lower_exact=str(lower),optimum_upper_exact=str(upper),
        optimum_lower=bound_float(lower,'lower'),optimum_upper=bound_float(upper,'upper'),
        feasible_gain_exact=witness['feasible_gain_exact'],
        feasible_gain=float(F(witness['feasible_gain_exact'])),
        feasible_cost=float(upper),
        boundary_numerators_exact=[str(value(p,lo)),str(value(p,hi))],
        method='Exact rational cost; complete Jury interval; Sturm isolation of every derivative root; exact interval cost enclosure; rational feasible upper witness',
        scope='Static benchmark is exact-rational certified. Learned controller costs require their separate numerical audit.')


if __name__=='__main__':
    # Algebraic self-tests only; no fixed experimental plant is evaluated here.
    p=mul(mul([-F(1,3),1],[F(2,5),1]),[-F(3,4),1])
    intervals,n,_=isolate_roots(p,F(-1),F(1),F('1e-12'))
    assert n==3
    for actual,(lo,hi) in zip([F(-2,5),F(1,3),F(3,4)],intervals):assert lo<actual<hi
    print('Exact polynomial/Sturm self-tests passed; no experimental controller outcomes evaluated.')
