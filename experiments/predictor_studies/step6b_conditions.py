"""Step 6B: exact parameter tests and a delayed-observation family.

Run with OPENBLAS_NUM_THREADS=1 python step6b_conditions.py.
The unchanged augmented Step 5 evaluator is used only for validation,
not by either parameter-test function.
"""
from pathlib import Path
import sys
import json
import csv
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
for folder in ['mpc_step6a','mpc_step5','mpc_step4b','mpc_step4a','mpc_step3','mpc_step2']:
    if (HERE.parent/folder).exists(): sys.path.insert(0,str(HERE.parent/folder))
from step6a_estimators import config2, matrices
from step5_mechanism import oracle, plan_gain, evaluate, public
from population_history import population_predictor


def cov2(M,N):
    """Closed form from Cayley-Hamilton; returns no covariance if not Schur."""
    t=float(np.trace(M)); d=float(np.linalg.det(M))
    margins=[1-d,1-t+d,1+t+d]
    den=(1-d)*((1+d)**2-t*t)
    if min(margins)<=0:
        return dict(stable=False,trace=t,det=d,jury=margins,denominator=den)
    R=((1+d-(1-d)*t*t)*N-t*d*(M@N+N@M.T)+(1+d)*M@N@M.T)
    return dict(stable=True,trace=t,det=d,jury=margins,denominator=den,
                R=R,Sigma=R/den)


def sign_pair(blocks):
    """Blocks are (M,N,cost_weight,cost_constant), one for each h."""
    out=[]
    for M,N,Q,kappa in blocks:
        r=cov2(M,N)
        r.update(M=M,N=N,Q=Q,kappa=float(kappa))
        if r['stable']:
            r['numerator']=float(np.trace(Q@r['R']))
            r['J']=r['numerator']/r['denominator']+kappa
        else: r['J']=None
        out.append(r)
    ans=dict(blocks=out,stable=all(r['stable'] for r in out))
    if ans['stable']:
        r1,r2=out;d1,d2=r1['denominator'],r2['denominator']
        phi=r2['numerator']*d1-r1['numerator']*d2+(r2['kappa']-r1['kappa'])*d1*d2
        ans.update(phi=float(phi),delta=float(phi/(d1*d2)))
    else: ans.update(phi=None,delta=None)
    return ans


def physical_pair(A,B,C,W,V,o,G):
    """General n=2,m=d=1,p=1 condition; only fixed gains and matrices.

    G is the current-observation estimate xhat=G*y. The estimate is frozen
    across h, with u_j=K Ac^j G*y_boundary.
    """
    assert A.shape==(2,2) and B.shape==(2,1) and C.shape==(1,2)
    k0=float((o['K']@G).item()); k1=float((o['K']@(A+B@o['K'])@G).item())
    v=float(V.item());Q=C.T@C
    M1=A+B*k0@C;N1=W+(B*k0)@V@(B*k0).T
    b2=A@B*k0+B*k1
    M2=A@A+b2@C;N2=A@W@A.T+W+b2@V@b2.T
    Q1=(1+k0*k0)*Q;kappa1=(1+k0*k0)*v
    Q2=((1+k0*k0+k1*k1)*Q+M1.T@Q@M1)/2
    kappa2=v+((k0*k0+k1*k1)*v+float(np.trace(Q@N1)))/2
    ans=sign_pair([(M1,N1,Q1,kappa1),(M2,N2,Q2,kappa2)])
    ans.update(k0=k0,k1=k1)
    return ans


def fraction_gain(s,a):
    """x in (0,1) solving x(1-a^2+a^2*x)/(1-x)=s."""
    b=s+a*a-1
    root=np.hypot(b,2*np.sqrt(s))
    p=(b+root)/2 if b>=0 else 2*s/(root-b)
    return float(p/(1+p))


def family_parameters(a,c,q,w=1.,estimator='steady_gain_reset',ru=1.):
    if not (0<a<1 and c>0 and q>0 and w>0 and ru>0): raise ValueError('Outside theorem domain')
    s=c*c;alpha=fraction_gain(s,a)
    if estimator=='steady_gain_reset': beta=fraction_gain(s*w/q,a)
    elif estimator=='population': beta=s*(w+ru)/(s*(w+ru)+q*(1-a*a))
    else: raise ValueError(estimator)
    return dict(a=a,c=c,s=s,q=q,w=w,ru=ru,alpha=alpha,beta=beta,
                f=a*(1-alpha),g=a*a*alpha*beta)


def family_pair(a,c,q,w=1.,estimator='steady_gain_reset',ru=1.):
    """Exact finite-c test using z=[y/c,x_hidden] and independent white noise.

    Only two scalar positive roots and 2x2 products, no stationary solve.
    All variables in this family test are determined by a,c,q,w,Ru.
    """
    p=family_parameters(a,c,q,w,estimator,ru)
    s=p['s'];f=p['f'];g=p['g']
    M1=np.array([[0.,1.],[-g,a]])
    N1=np.diag([q/s,w]);Q1=np.diag([s+g*g,0.])
    M2=np.array([[-g,a],[-g*(a+f),a*a]])
    N2=np.array([[w+q/s,a*w],[a*w,(1+a*a)*w]])
    Q2=np.diag([s+g*g*(1+f*f),s])/2
    ans=sign_pair([(M1,N1,Q1,0.),(M2,N2,Q2,q/2)])
    ans.update(parameters=p)
    return ans


def limits(a,w=1.):
    r=a*a
    return dict(J1=w*(1+r)/(1-r**3),J2=w*(1+r+r*r/2),
        Jstar=w*(1+r),B2=w*r*r/2,E1=w*r**3*(1+r)/(1-r**3),E2=0.,
        delta=w*r*r*(1-2*r-2*r*r-r**3)/(2*(1-r**3)))


def compact_pair(ans):
    return dict(stable=ans['stable'],delta=ans['delta'],phi=ans['phi'],
        J=[b['J'] for b in ans['blocks']],jury=[b['jury'] for b in ans['blocks']],
        denominators=[b['denominator'] for b in ans['blocks']])


def main():
    proto_path=HERE/'protocol_step6b.json';proto=json.loads(proto_path.read_text())
    configs=[];pf=proto['prospective_family']
    for a in pf['a']:
        for c in pf['c']:
            for q in pf['q']:
                configs.append(dict(case=f'delay_a{a:g}_c{c:g}_q{q:g}',group='delayed_observation',
                    a=a,c=c,q=q,A=[[0.,c],[0.,a]],B=[[0.],[1.]],C=[[1.,0.]],
                    W=[[q/2,0.],[0.,1.]],V=[[q/2]]))
    pf=proto['original_family_validation']
    for a in pf['a']:
        for c in pf['c']:
            for v in pf['v']:configs.append(config2(c,a,v,group='original_family'))
    (HERE/'step6b_configs.json').write_text(json.dumps(configs,indent=2))
    rows=[];pairs=[];max_cost_error=0.;max_cov_residual=0.;max_gap_error=0.;max_gain_error=0.
    for config in configs:
        A,B,C,W,V=matrices(config);o=oracle(A,B,C,W,V)
        plan=plan_gain(A,B,C,10,o,'riccati')
        pop=population_predictor(A,B,C,np.eye(1),W,V,1,10)
        for estimator,G in [('steady_gain_reset',o['L']),('population',pop['L'])]:
            pred=physical_pair(A,B,C,W,V,o,G)
            fp=None
            if config['group']=='delayed_observation':
                fp=family_pair(config['a'],config['c'],config['q'],estimator=estimator)
                max_gain_error=max(max_gain_error,abs(pred['k0']+fp['parameters']['g']/config['c']),
                    abs(pred['k1']+fp['parameters']['g']*fp['parameters']['f']/config['c']))
            rr=[]
            for h in (1,2):
                val=public(evaluate(A,B,C,W,V,plan,o,h,1,G))
                val.update(case=config['case'],group=config['group'],estimator=estimator,p=1,h=h)
                b=pred['blocks'][h-1]
                assert val['stable']==b['stable'],(config,estimator,h)
                if val['stable']:
                    err=abs(val['J']-b['J'])/max(1.,abs(val['J']))
                    max_cost_error=max(max_cost_error,err)
                    residual=b['Sigma']-b['M']@b['Sigma']@b['M'].T-b['N']
                    max_cov_residual=max(max_cov_residual,float(np.linalg.norm(residual)/max(1.,np.linalg.norm(b['Sigma']))))
                    if fp is not None:
                        max_cost_error=max(max_cost_error,abs(val['J']-fp['blocks'][h-1]['J'])/max(1.,abs(val['J'])))
                rr.append(val);rows.append(val)
            actual=None if not all(r['stable'] for r in rr) else rr[1]['J']-rr[0]['J']
            if actual is not None:
                max_gap_error=max(max_gap_error,abs(pred['delta']-actual)/max(1.,abs(rr[0]['J']),abs(rr[1]['J'])))
                assert abs(actual-pred['delta'])<1e-8*max(1.,rr[0]['J'],rr[1]['J'])
            pairs.append(dict(case=config['case'],group=config['group'],estimator=estimator,
                prediction=compact_pair(pred),family_prediction=None if fp is None else compact_pair(fp),
                actual_delta=actual,J1=rr[0]['J'],J2=rr[1]['J'],
                rho1=rr[0]['rho'],rho2=rr[1]['rho'],
                stability=('both_stable' if pred['stable'] else 'unstable_candidate')))
        for h in (1,2):
            val=public(evaluate(A,B,C,W,V,plan,o,h))
            val.update(case=config['case'],group=config['group'],estimator='recursive_kf',p=None,h=h)
            rows.append(val)
    counts={}
    for group in ['delayed_observation','original_family']:
        for est in ['steady_gain_reset','population']:
            pp=[p for p in pairs if p['group']==group and p['estimator']==est]
            counts[f'{group}/{est}']=dict(total=len(pp),both_stable=sum(p['actual_delta'] is not None for p in pp),
                h2_better=sum(p['actual_delta'] is not None and p['actual_delta']<-1e-9*max(1.,p['J1'],p['J2']) for p in pp),
                h1_better=sum(p['actual_delta'] is not None and p['actual_delta']>1e-9*max(1.,p['J1'],p['J2']) for p in pp))
    validation=dict(systems=len(configs),controller_evaluations=len(rows),window_pairs=len(pairs),
        stable_controller_evaluations=sum(r['stable'] for r in rows),
        max_scaled_cost_error=max_cost_error,max_scaled_gap_error=max_gap_error,
        max_scaled_covariance_residual=max_cov_residual,max_gain_error=max_gain_error)
    assert max(max_cost_error,max_gap_error,max_cov_residual,max_gain_error)<1e-8
    report=dict(protocol_sha256=hashlib.sha256(proto_path.read_bytes()).hexdigest(),
                counts=counts,validation=validation,pairs=pairs,rows=rows)
    (HERE/'step6b_results.json').write_text(json.dumps(report,indent=2))
    with (HERE/'step6b_results.csv').open('w',newline='') as f:
        fields=['case','group','estimator','p','h','stable','rho','J','Jstar','estimation','missed']
        wr=csv.DictWriter(f,fields,extrasaction='ignore');wr.writeheader();wr.writerows(rows)
    print(json.dumps(dict(counts=counts,validation=validation),indent=2))


if __name__=='__main__': main()
