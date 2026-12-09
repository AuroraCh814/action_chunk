"""Independent 80-decimal physical-buffer checks and asymptotic approach.

Reuses the unchanged Step 5 iterative Riccati and Lyapunov-doubling code;
does not use the new 2x2 covariance formula for reference costs.
"""
import json
from step6b_conditions import HERE, physical_pair, family_pair, limits, matrices
from step5_mechanism import oracle
from check_step5_high_precision import mp, matrix, dare, plans, finite_estimator, cost


def main():
    configs=json.loads((HERE/'step6b_configs.json').read_text())
    names=['delay_a0.2_c0.4_q5','delay_a0.59_c44.8_q0.2','delay_a0.61_c44.8_q5',
           'delay_a0.94_c44.8_q5','delay_a0.82_c5.6_q1','delay_a0.7_c1.4_q0.2',
           'c0.7_a0.68_v2','c1.65_a0.84_v7']
    tests=[next(c for c in configs if c['case']==name) for name in names]
    for a in [.59,.61]:
        for c in [100.,1000.,10000.]:
            tests.append(dict(case=f'limit_a{a:g}_c{c:g}',group='asymptotic_check',a=a,c=c,q=5.,
                A=[[0.,c],[0.,a]],B=[[0.],[1.]],C=[[1.,0.]],W=[[2.5,0.],[0.,1.]],V=[[2.5]]))
    rows=[];gaps=[];maxerr=0.;unstable=[]
    for conf in tests:
        A,B,C,W,V=[matrix(conf[k]) for k in ['A','B','C','W','V']]
        P=dare(A,B,C.T*C,mp.eye(1));Pi=dare(A.T,C.T,W,V)
        L=Pi*C.T*(C*Pi*C.T+V)**-1;gg=plans(A,B,C,10,P,True)
        for est in ['steady_gain_reset','population']+([] if conf['group']=='asymptotic_check' else ['recursive_kf']):
            Z=L if est=='steady_gain_reset' else finite_estimator(A,B,C,W,V,1) if est=='population' else None
            if conf['group'] in ['delayed_observation','asymptotic_check'] and est!='recursive_kf':
                ref=family_pair(conf['a'],conf['c'],conf['q'],estimator=est)
            elif est!='recursive_kf':
                Af,Bf,Cf,Wf,Vf=matrices(conf);of=oracle(Af,Bf,Cf,Wf,Vf)
                import numpy as np
                G=np.array(Z.tolist(),dtype=float)
                ref=physical_pair(Af,Bf,Cf,Wf,Vf,of,G)
            else: ref=None
            costs={}
            for h in (1,2):
                if ref is not None and not ref['blocks'][h-1]['stable']:
                    unstable.append(dict(case=conf['case'],estimator=est,h=h));continue
                J=cost(A,B,C,W,V,gg,h,Z,None if Z is None else 1,L);costs[h]=J
                err=None
                if ref is not None:
                    err=abs(float(J)-ref['blocks'][h-1]['J'])/max(1.,abs(float(J)))
                    maxerr=max(maxerr,err)
                rows.append(dict(case=conf['case'],estimator=est,h=h,J=mp.nstr(J,70),scaled_float_error=err))
            if len(costs)==2:
                delta=costs[2]-costs[1]
                entry=dict(case=conf['case'],estimator=est,delta=mp.nstr(delta,70))
                if conf['group']=='asymptotic_check':
                    normalized=delta/mp.mpf(str(conf['c']))**2
                    lim=limits(conf['a'])['delta']
                    entry.update(normalized_delta=mp.nstr(normalized,70),analytic_limit=lim,
                                 distance_to_limit=float(abs(normalized-lim)))
                gaps.append(entry)
        print(conf['case'],'checked',flush=True)
    assert maxerr<1e-10,maxerr
    out=dict(decimal_precision=80,cost_checks=len(rows),skipped_unstable=unstable,
        max_scaled_float_error=maxerr,method='Independent Riccati iteration, backward planning, physical observation buffer, Lyapunov doubling.',
        interval_certificate=False,rows=rows,gaps=gaps)
    (HERE/'step6b_high_precision.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k not in ['rows','gaps']},indent=2))


if __name__=='__main__':main()
