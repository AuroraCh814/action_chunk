"""80-digit validation of reported costs and transition bracket signs."""
import json
from step6a_estimators import HERE,config2,run_config
from check_step5_high_precision import mp,matrix,dare,plans,finite_estimator,cost


def steady_mp(A,B,C,L,p):
    n,m,d=A.rows,B.cols,C.rows;q=p*d+(p-1)*m
    Z=mp.zeros(n,q);J=mp.eye(n)-L*C
    for i in range(p):
        Z=J*Z;Z[:,i*d:(i+1)*d]=Z[:,i*d:(i+1)*d]+L
        if i<p-1:
            Z=A*Z;Z[:,p*d+i*m:p*d+(i+1)*m]=Z[:,p*d+i*m:p*d+(i+1)*m]+B
    return Z


def main():
    data=json.loads((HERE/'step6a_results.json').read_text());tests=[]
    for c in [0.,.65,1.]:
        conf=config2(c,.75,1.)
        for est in ['population','steady_gain_reset','recursive_kf']:
            tests.append((conf,est,None if est=='recursive_kf' else 1,[1,2]))
    for name in ['four_state_02','four_state_08']:
        conf=next(c for c in data['configs'] if c['case']==name)
        for est in ['population','steady_gain_reset']:tests.append((conf,est,8,[1,2,3]))
    special=next(s for s in data['summary'] if s['group']=='primary' and s['estimator']=='steady_gain_reset' and s['p']==2 and s['classification']=='longer_better')
    conf=next(c for c in data['configs'] if c['case']==special['case'])
    tests.append((conf,'steady_gain_reset',2,[1,2,special['best_h']]))
    for br in data['transition_brackets']:
        for side in ['low','high']:
            conf=config2(br[side],.75,1.,f"bracket_{br['estimator']}_{side}",'bracket')
            tests.append((conf,br['estimator'],1,[1,2]))
    cache={};rows=[];gaps=[];maxerr=0.
    for conf,est,p,hs in tests:
        key=conf['case']
        if key not in cache:
            A,B,C,W,V=[matrix(conf[k]) for k in ['A','B','C','W','V']]
            P=dare(A,B,C.T*C,mp.eye(B.cols));Pi=dare(A.T,C.T,W,V)
            L=Pi*C.T*(C*Pi*C.T+V)**-1;gg=plans(A,B,C,10,P,True)
            cache[key]=(A,B,C,W,V,L,gg)
        A,B,C,W,V,L,gg=cache[key]
        Z=None if p is None else finite_estimator(A,B,C,W,V,p) if est=='population' else steady_mp(A,B,C,L,p)
        refs=run_config(conf,ps=() if p is None else (p,),hs=sorted(set(hs)),include_kf=p is None)
        costs={}
        for h in sorted(set(hs)):
            J=cost(A,B,C,W,V,gg,h,Z,p,L);costs[h]=J
            ref=next(r for r in refs if r['estimator']==est and r['h']==h)
            e=abs(float(J)-ref['J'])/max(1.,abs(float(J)));maxerr=max(maxerr,e)
            rows.append(dict(case=key,estimator=est,p=p,h=h,J=mp.nstr(J,70),relative_float_error=e))
        delta=costs[2]-costs[1]
        gaps.append(dict(case=key,estimator=est,p=p,delta2=mp.nstr(delta,70)))
        if conf['group']=='bracket':assert (delta>0)==key.endswith('low')
        print(key,est,p,'delta2',mp.nstr(delta,12),flush=True)
    assert maxerr<1e-9,maxerr
    report=dict(decimal_precision=80,cost_checks=len(rows),max_relative_error=maxerr,
        method='Independent Riccati iteration, literal finite-window recursion, backward planning, Lyapunov doubling.',
        outward_rounded_certificate=False,rows=rows,gaps=gaps)
    (HERE/'step6a_high_precision.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['rows','gaps']},indent=2))


if __name__=='__main__':main()
