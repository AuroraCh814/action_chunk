"""Independent exact audit of the complete static-gain benchmark.

Derives the cost from an AR2 transfer identity, not the primary Cramer system.
Polynomial, Sturm and interval arithmetic below do not import static_global.
"""
from fractions import Fraction as R
from pathlib import Path
from data_paths import result_path
import json


def norm(p):
    p=[R(v) for v in p]
    while len(p)>1 and not p[-1]: p.pop()
    return p or [R(0)]

def plus(*polys):
    out=[R(0)]*max(map(len,polys))
    for p in polys:
        for i,v in enumerate(p): out[i]+=v
    return norm(out)

def times(*polys):
    out=[R(1)]
    for p in polys:
        q=[R(0)]*(len(out)+len(p)-1)
        for i,a in enumerate(out):
            for j,b in enumerate(p):q[i+j]+=a*b
        out=norm(q)
    return out

def neg(p):return [-v for v in p]
def differentiate(p):return norm([R(i)*p[i] for i in range(1,len(p))])
def evaluate(p,x):return sum((c*x**i for i,c in enumerate(p)),R(0))

def remainder(p,q):
    out=norm(p);q=norm(q)
    while len(out)>=len(q) and out!=[0]:
        mult=out[-1]/q[-1];shift=len(out)-len(q)
        out=plus(out,[R(0)]*shift+[-mult*c for c in q])
    return out

def sturm(p):
    seq=[norm(p),differentiate(p)]
    while True:
        rem=neg(remainder(seq[-2],seq[-1]))
        if rem==[0]:return seq
        # Normalize by a positive rational scale, independently of primary.
        fac=max(abs(c) for c in rem)
        seq.append([c/fac for c in rem])

def signchanges(seq,x):
    signs=[1 if v>0 else -1 for v in [evaluate(p,x) for p in seq] if v]
    return sum(a*b<0 for a,b in zip(signs,signs[1:]))

def interval_product(x,y):
    candidates=[a*b for a in x for b in y]
    return min(candidates),max(candidates)

def interval_polynomial(p,l,r):
    out=(R(0),R(0))
    for c in reversed(p):
        lo,hi=interval_product(out,(l,r));out=(lo+c,hi+c)
    return out

def ar2_polynomials(a,e,c,beta):
    one=[R(1)];k2=[R(0),R(0),R(1)]
    T=[a+e,beta];D=[a*e,a*beta-c]
    q11=plus(one,times([beta**2],k2));q22=plus(one,k2);q12=times([beta],k2)
    n11=plus(times(plus(one,D),plus(times([1+a*a],q11),times([c*c],q22),times([-2*a*c],q12))),
             times(T,plus(times([-2*a],q11),times([2*c],q12))))
    factors=[plus(one,neg(D)),plus(one,neg(T),D),plus(one,T,D)]
    den=times(*factors)
    return times(plus(one,k2),plus(n11,den)),den,factors

def audit_certificates(path):
    data=json.loads(Path(path).read_text());records=[]
    for cell in data['cases']:
        pars={k:R(v) for k,v in cell['parameters'].items()}
        p,d,factors=ar2_polynomials(pars['a'],pars['e'],pars['c'],pars['beta'])
        assert p==list(map(R,cell['cost_numerator_ascending']))
        assert d==list(map(R,cell['cost_denominator_ascending']))
        assert factors==[list(map(R,f)) for f in cell['jury_factors_ascending']]
        lows=[];highs=[]
        for f in factors:
            if len(f)==1:assert f[0]>0
            elif f[1]>0:lows.append(-f[0]/f[1])
            else:highs.append(-f[0]/f[1])
        lo,hi=max(lows),min(highs)
        assert lo<hi and [lo,hi]==list(map(R,cell['stable_gain_interval_exact']))
        assert all(evaluate(f,(lo+hi)/2)>0 for f in factors)
        assert evaluate(d,lo)==evaluate(d,hi)==0
        assert evaluate(p,lo)>0 and evaluate(p,hi)>0
        dp=plus(times(differentiate(p),d),neg(times(p,differentiate(d))))
        assert dp==list(map(R,cell['derivative_numerator_ascending']))
        seq=sturm(dp)
        assert evaluate(dp,lo) and evaluate(dp,hi)
        total=signchanges(seq,lo)-signchanges(seq,hi)
        assert total==cell['derivative_root_count']==len(cell['critical_points'])
        lower_candidates=[];upper_candidates=[];right=lo
        for cp in cell['critical_points']:
            l,r=map(R,cp['gain_interval_exact'])
            assert lo<l<r<hi and l>=right and r-l<=R(cell['root_width_exact'])
            right=r
            assert evaluate(dp,l) and evaluate(dp,r)
            assert signchanges(seq,l)-signchanges(seq,r)==1
            pn=interval_polynomial(p,l,r);dn=interval_polynomial(d,l,r)
            assert dn[0]>0
            ratios=[u/v for u in pn for v in dn]
            bound=(min(ratios),max(ratios))
            assert bound==tuple(map(R,cp['cost_interval_exact']))
            k=R(cp['feasible_gain_exact']);J=R(cp['feasible_cost_exact'])
            assert l<k<r and J==evaluate(p,k)/evaluate(d,k)
            assert bound[0]<=J<=bound[1]
            lower_candidates.append(bound[0]);upper_candidates.append(J)
        L,U=map(R,[cell['optimum_lower_exact'],cell['optimum_upper_exact']])
        assert L==min(lower_candidates) and U==min(upper_candidates)
        assert 0<=U-L<=R('1e-10')
        assert R(cell['J_static_lower'])<=L<=U<=R(cell['J_static_upper'])
        records.append({'e':str(pars['e']),'beta':str(pars['beta']),
            'sturm_root_count':total,'exact_global_lower':str(L),'exact_global_upper':str(U),
            'float_width':cell['J_static_upper']-cell['J_static_lower'],
            'status':'PASS'})
    assert len(records)==10
    return {'status':'PASS','cases':records,
        'method':'Independent AR2 transfer cost; independently implemented Fraction polynomial, Sturm and interval arithmetic; full Jury interval and boundary divergence checked',
        'imports_primary_code':False,
        'scope':'Exact rational certificate of the static-class benchmark. Numerical controller costs are checked separately.'}

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    result=audit_certificates(result_path('static_results.json'))
    (root/'audit_static.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'cases':len(result['cases'])}))
