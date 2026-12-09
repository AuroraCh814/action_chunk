"""Independent Step 14B audit via exact Cramer covariance polynomials.

Selection is audited from saved learned matrices only. Actual-plant evaluation
is audited separately. No production scalar objective formula is imported.
"""
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize_scalar

ROOT=Path(__file__).resolve().parents[1]

def trim(p):
    p=list(p)
    while len(p)>1 and p[-1]==0:p.pop()
    return p
def add(*ps):
    out=[F(0)]*max(map(len,ps))
    for p in ps:
        for i,x in enumerate(p):out[i]+=x
    return trim(out)
def scale(a,p):return trim([a*x for x in p])
def mul(p,q):
    out=[F(0)]*(len(p)+len(q)-1)
    for i,x in enumerate(p):
        for j,y in enumerate(q):out[i+j]+=x*y
    return trim(out)
def derivative(p):return trim([i*p[i] for i in range(1,len(p))] or [F(0)])
def ev(p,x):
    out=0
    for c in reversed(p):out=out*x+c
    return out
def det3(M):
    out=[F(0)]
    for perm in permutations(range(3)):
        sign=(-1)**sum(perm[i]>perm[j] for i in range(3) for j in range(i+1,3))
        out=add(out,scale(sign,mul(mul(M[0][perm[0]],M[1][perm[1]]),M[2][perm[2]])))
    return out
def compose_affine(p,center,width):
    out=[F(0)];aff=[center,width]
    for a in reversed(p):out=add(mul(out,aff),[a])
    return out

def independent_polynomials(A,B,C,K):
    a=[[F(float(x)) for x in row] for row in A]
    b=[F(float(x)) for x in np.ravel(B)]
    c=[F(float(x)) for x in np.ravel(C)]
    kk=[F(float(x)) for x in np.ravel(K)]
    m=[[[a[i][j],b[i]*c[j]] for j in range(2)] for i in range(2)]
    d=[[kk[i],b[i]] for i in range(2)]
    one=[F(1)]
    L=[
        [add(one,scale(-1,mul(m[0][0],m[0][0]))),scale(-2,mul(m[0][0],m[0][1])),scale(-1,mul(m[0][1],m[0][1]))],
        [scale(-1,mul(m[0][0],m[1][0])),add(one,scale(-1,mul(m[0][0],m[1][1])),scale(-1,mul(m[0][1],m[1][0]))),scale(-1,mul(m[0][1],m[1][1]))],
        [scale(-1,mul(m[1][0],m[1][0])),scale(-2,mul(m[1][0],m[1][1])),add(one,scale(-1,mul(m[1][1],m[1][1])))]
    ]
    q=[mul(d[0],d[0]),mul(d[0],d[1]),mul(d[1],d[1])]
    den=det3(L);weights=[c[0]**2,2*c[0]*c[1],c[1]**2]
    varn=den.copy()
    for j in range(3):
        R=[[q[i] if col==j else L[i][col] for col in range(3)] for i in range(3)]
        varn=add(varn,scale(weights[j],det3(R)))
    num=mul([F(1),F(0),F(1)],varn)
    grad=add(mul(derivative(num),den),scale(-1,mul(num,derivative(den))))
    t=add(m[0][0],m[1][1])
    delta=add(mul(m[0][0],m[1][1]),scale(-1,mul(m[0][1],m[1][0])))
    juries=[add(one,scale(-1,t),delta),add(one,t,delta),add(one,scale(-1,delta))]
    lo=None;hi=None
    for p in juries:
        assert len(p)<=2
        p0=p[0];p1=p[1] if len(p)>1 else F(0)
        if p1==0:
            if p0<=0:return dict(empty=True,num=num,den=den,grad=grad)
        elif p1>0:
            end=-p0/p1;lo=end if lo is None else max(lo,end)
        else:
            end=-p0/p1;hi=end if hi is None else min(hi,end)
    return dict(empty=lo is not None and hi is not None and lo>=hi,lo=lo,hi=hi,num=num,den=den,grad=grad)

def direct_cost(A,B,C,K,k):
    M=A+B*k@C;D=K+B*k
    if max(abs(np.linalg.eigvals(M)))>=1:return float('inf')
    P=solve_discrete_lyapunov(M,D@D.T)
    return float((1+k*k)*((C@P@C.T).item()+1))

def audit_model(A,B,C,K,k):
    pol=independent_polynomials(A,B,C,K)
    if pol['empty']:return dict(empty=True)
    lo,hi=pol['lo'],pol['hi']
    assert lo is not None and hi is not None
    center=(lo+hi)/2;width=(hi-lo)/2
    gp=compose_affine(pol['grad'],center,width)
    coeff=np.array([float(x/max(map(abs,gp))) for x in gp])
    roots=np.polynomial.polynomial.polyroots(coeff)
    rr=sorted(float(z.real) for z in roots if abs(z.imag)<1e-7 and -1<z.real<1)
    candidates=[float(center)+float(width)*r for r in rr]
    vals=[direct_cost(A,B,C,K,x) for x in candidates]
    assert candidates
    jbest=min(vals);kbest=candidates[int(np.argmin(vals))]
    j=direct_cost(A,B,C,K,k)
    jr=float(ev(pol['num'],F(float(k)))/ev(pol['den'],F(float(k))))
    # Independent bounded minimizer provides a second local numerical check.
    opt=minimize_scalar(lambda x:direct_cost(A,B,C,K,x),bounds=(float(lo),float(hi)),method='bounded',options={'xatol':1e-13})
    return dict(empty=False,stable_interval=[float(lo),float(hi)],k_selected=k,k_independent=kbest,
                candidate_count=len(candidates),candidate_gains=candidates,
                selected_cost=j,independent_best_cost=jbest,rational_cost=jr,
                relative_objective_error=abs(j-jbest)/max(1,abs(jbest)),
                relative_rational_error=abs(j-jr)/max(1,abs(jr)),
                independent_bounded_gain=float(opt.x),independent_bounded_cost=float(opt.fun),
                exact_polynomial_degrees=[len(pol[x])-1 for x in ['num','den','grad']],
                gain_difference=abs(k-kbest))

if __name__=='__main__':
    import time,hashlib
    start=time.time()
    models=np.load(ROOT/'reference/saved_learned_models.npz')
    selected=json.loads((ROOT/'results/selected_gains.json').read_text())
    evaluated=json.loads((ROOT/'results/evaluation.json').read_text())
    archived=json.loads((ROOT/'reference/archived_comparators.json').read_text())
    assert selected['true_plant_used_for_selection'] is False
    assert selected['protocol_sha256']==hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()
    assert evaluated['selected_file_sha256']==hashlib.sha256((ROOT/'results/selected_gains.json').read_bytes()).hexdigest()
    details=[];true_checks=[];failures=[]
    max_base_error=0.;max_true_error=0.;max_summary_error=0.
    for i,(sel,out) in enumerate(zip(selected['rows'],evaluated['rows'])):
        rep,budget=map(int,models['rep_budget'][i])
        assert (sel['index'],sel['rep'],sel['B'])==(i,rep,budget)
        assert (out['index'],out['rep'],out['B'])==(i,rep,budget)
        A,B,C,K=(models[x][i] for x in ['A','B','C','K'])
        # Independently rebuild the finite-H reset gain from output responses.
        powers=[np.linalg.matrix_power(A,j) for j in range(10)]
        T=np.array([[(C@powers[j-k]@B).item() if k<=j else 0 for k in range(10)] for j in range(10)])
        signal=np.array([(C@powers[j]@K).item() for j in range(10)])
        base=float(np.linalg.solve(np.eye(10)+T.T@T,-T.T@signal)[0])
        max_base_error=max(max_base_error,abs(base-sel['base_gain']))
        assert abs(base-sel['base_gain'])<1e-10
        assert out['comparators']==archived[f'{rep}:{budget}']
        if sel['status']=='selected':
            assert sel['uses_true_plant'] is False
            assert abs(sel['alpha']*base-sel['k'])<1e-10
            r=audit_model(A,B,C,K,sel['k']);r.update(index=i,rep=rep,B=budget)
            assert not r['empty']
            assert r['relative_rational_error']<1e-9
            assert r['relative_objective_error']<1e-9
            assert abs(r['selected_cost']-sel['J_model_unit'])/max(1,abs(r['selected_cost']))<1e-9
            assert r['candidate_count']==len(sel['candidates'])
            details.append(r)
            # Actual physical plant audit uses the independently derived scalar formula.
            g=float(np.sqrt(1359/160)*sel['k']);stable=bool(-1<g<.25)
            J=(160*g*g+1359)*(1429-1609*g)/(13590*(1+g)*(16*g*g-32*g+7)) if stable else None
            assert stable==out['calibrated']['stable']
            if stable:
                assert J>=15.29724686545655-1e-12
                err=abs(J-out['calibrated']['J'])/max(1,abs(J));max_true_error=max(max_true_error,err)
                assert err<1e-9
            true_checks.append(dict(index=i,g=g,stable=stable,J_formula=J))
        else:
            p=independent_polynomials(A,B,C,K)
            assert sel['status']=='no_model_stable_gain' and p['empty']
            assert out['calibrated']['stable'] is False
            failures.append(dict(index=i,rep=rep,B=budget,status=sel['status'],independent_empty_interval=True))
    assert len(details)+len(failures)==1000
    # Recompute all summary counts and continuous summaries from row outcomes.
    audited_summary=[]
    def check_num(x,y):
        global max_summary_error
        if x is None or y is None:assert x is y;return
        err=abs(float(x)-float(y))/max(1,abs(float(x)))
        max_summary_error=max(max_summary_error,err);assert err<1e-10
    for summary in evaluated['summary']:
        b=summary['B'];rows=[r for r in evaluated['rows'] if r['B']==b]
        gains=[r for r in selected['rows'] if r['B']==b]
        assert len(rows)==summary['n']==200
        assert sum(r['status']=='selected' for r in gains)==summary['selection_success']
        assert sum(r['calibrated']['stable'] for r in rows)==summary['calibrated_stable']
        joint=0
        for r in rows:
            st=r['calibrated']['stable'];J=r['calibrated']['J']
            event=st and all(r['comparators'][ref]['stable'] and J<r['comparators'][ref]['J'] for ref in ['reset_h1','reset_h2'])
            assert bool(event)==r['joint_reset_win'];joint+=event
            for ref,cmp in r['comparisons'].items():
                other=r['comparators'][ref];both=st and other['stable']
                assert both==cmp['both_stable']
                if both:
                    gap=J-other['J'];check_num(gap,cmp['gap'])
                    assert (gap<0)==cmp['calibration_wins']
                    assert (gap>0)==cmp['calibration_loses']
                assert (st and not other['stable'])==cmp['calibration_stable_reference_unstable']
                assert (not st and other['stable'])==cmp['calibration_unstable_reference_stable']
        assert joint==summary['joint_reset_win']
        for arm,summ in summary['arms'].items():
            vals=[r['calibrated'] if arm=='calibrated' else r['comparators'][arm] for r in rows]
            costs=[r['J'] for r in vals if r['stable']]
            assert len(costs)==summ['stable'] and 200-len(costs)==summ['unstable_or_unavailable']
            for name,q in [('median_cost_stable',.5),('q10_cost_stable',.1),('q90_cost_stable',.9)]:check_num(float(np.quantile(costs,q)),summ[name])
        for ref,summ in summary['comparisons'].items():
            for field in ['both_stable','calibration_wins','calibration_loses','tie','calibration_stable_reference_unstable','calibration_unstable_reference_stable']:
                assert sum(r['comparisons'][ref][field] for r in rows)==summ[field]
            pair=[r for r in rows if r['comparisons'][ref]['both_stable']]
            check_num(float(np.median([r['calibrated']['J']-r['comparators'][ref]['J'] for r in pair])),summ['median_gap_both_stable'])
            check_num(float(np.median([(r['comparators'][ref]['J']-r['calibrated']['J'])/r['comparators'][ref]['J'] for r in pair])),summ['median_relative_reduction_both_stable'])
        ok=[r for r in gains if r['status']=='selected']
        check_num(float(np.median([r['k'] for r in ok])),summary['gain_summary']['median_k'])
        check_num(float(np.median([r['alpha'] for r in ok])),summary['gain_summary']['median_alpha'])
        audited_summary.append(dict(B=b,selection_success=summary['selection_success'],calibrated_stable=summary['calibrated_stable'],joint_reset_win=joint,
            wins_over_chunk=summary['comparisons']['reset_h2']['calibration_wins'],wins_over_carry=summary['comparisons']['carry_h1']['calibration_wins']))
    result=dict(all_checks_passed=True,selected_models=len(details),empty_stable_intervals=len(failures),
        method='Exact Fraction Cramer covariance polynomials; independent stationary roots and direct Lyapunov evaluation; separate physical scalar cost; all summary fields recomputed.',
        formal_global_certificate=False,reason='Polynomial coefficients exact for stored binary matrices; roots and objective comparisons numerical, not interval root isolation.',
        maximum_relative_rational_lyapunov_error=max(r['relative_rational_error'] for r in details),
        maximum_relative_selected_objective_error=max(r['relative_objective_error'] for r in details),
        maximum_gain_difference=max(r['gain_difference'] for r in details),
        maximum_baseline_gain_error=max_base_error,maximum_relative_true_cost_error=max_true_error,
        maximum_summary_error=max_summary_error,
        global_static_floor_check=True,
        maximum_bounded_optimizer_cost_improvement=max(r['selected_cost']-r['independent_bounded_cost'] for r in details),
        candidate_count_distribution={str(n):sum(r['candidate_count']==n for r in details) for n in sorted(set(r['candidate_count'] for r in details))},
        summary=audited_summary,failures=failures,elapsed_seconds=time.time()-start,
        provenance=dict(protocol_sha256=selected['protocol_sha256'],selected_file_sha256=evaluated['selected_file_sha256']))
    (ROOT/'validation/independent_audit_results.json').write_text(json.dumps(result,indent=2)+'\n')
    (ROOT/'validation/independent_audit_details.json').write_text(json.dumps(dict(models=details,true_plant_checks=true_checks),indent=2)+'\n')
    print(json.dumps(result,indent=2))
