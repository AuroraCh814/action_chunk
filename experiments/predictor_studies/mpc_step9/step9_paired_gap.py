"""Direct finite-perturbation bound for shared-controller execution cost gaps.
The linear term is paired before taking its norm; a proved remainder is retained.
"""
from pathlib import Path
import sys,json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as lyap
from scipy.optimize import brentq
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mpc_step8'))
from step8_certificate import (blocks,metric,training,alpha,n2,nf,radius as old_radius,
                              scalar_bound as old_bound,N_sufficient,eps_iid,eps_trajectory,CASES)


def sensitivity(M,N,Q,kappa,dMs,dQ1s,dQ2=None,dDs=None,D=None):
    """Common Euclidean parameter coordinates. dQ2 is exact for scalar input.
    General dDs/D supply Q=D.T@D and a uniform quadratic bound.
    """
    m=metric(M,N,Q,kappa);T,Ti,S=m['T'],m['Ti'],m['Sigma']
    V=lyap(M.T,Q);Vbar=Ti.T@V@Ti
    Ebars=[T@E@Ti for E in dMs]
    Hs=[Q1+E.T@V@M+M.T@V@E for E,Q1 in zip(dMs,dQ1s)]
    Hbars=[Ti.T@H@Ti for H in Hs]
    L=n2(np.column_stack([E.reshape(-1) for E in Ebars]))
    A1=n2(np.column_stack([H.reshape(-1) for H in Hbars]))
    if dQ2 is not None:
        assert len(dMs)==1
        K=dQ2+dMs[0].T@V@dMs[0];A2=nf(Ti.T@K@Ti)
    else:
        LD=n2(np.column_stack([(D1@Ti).reshape(-1) for D1 in dDs]))
        A2=LD*LD+n2(Vbar)*L*L
    gradient=np.array([np.trace(H@S) for H in Hs],dtype=float)
    m.update(V=V,gradient=gradient,L=L,A1=A1,A2=A2,Hs=Hs,dMs=dMs,dQ1s=dQ1s)
    return m

def scalar_models(a,s,b=None):
    if b is None:b=training(a,s)['b']
    k=a*alpha(a,s);f=a*(1-alpha(a,s));out=[]
    for h,(M,N,Q,c) in enumerate(blocks(a,s,b),1):
        E=k*(np.array([[0.,0.],[-1.,0.]]) if h==1 else np.array([[-1.,0.],[-(a+f),0.]]))
        factor=1. if h==1 else .5*(1+f*f)
        Q1=np.diag([2*factor*k*k*b,0.]);Q2=np.diag([factor*k*k,0.])
        out.append(sensitivity(M,N,Q,c,[E],[Q1],dQ2=Q2))
    return out

def remainder(m,epsilon):
    e=m['L']*epsilon
    if m['r']+e>=1:return float('inf')
    d=(2*m['r']*e+e*e)*m['sigma']/(1-(m['r']+e)**2)
    return m['A1']*epsilon*d+m['A2']*epsilon**2*(m['sigma']+d)

def paired_bound(models,epsilon):
    g=models[1]['gradient']-models[0]['gradient']
    return float(np.linalg.norm(g)*epsilon+sum(remainder(m,epsilon) for m in models))

def unpaired_first_order_bound(models,epsilon):
    return float(sum(np.linalg.norm(m['gradient'])*epsilon+remainder(m,epsilon) for m in models))

def scalar_result(name,a,s):
    ms=scalar_models(a,s);gap=ms[1]['J']-ms[0]['J'];old=old_radius(a,s)
    upper=min((1-m['r'])/m['L'] for m in ms)*.99999
    root=brentq(lambda e:paired_bound(ms,e)-abs(gap),0,upper,xtol=1e-14)
    sep_root=brentq(lambda e:unpaired_first_order_bound(ms,e)-abs(gap),0,upper,xtol=1e-14)
    safe=.9*root
    gs=[float(m['gradient'][0]) for m in ms]
    return dict(case=name,a=a,s=s,b=training(a,s)['b'],J=[m['J'] for m in ms],population_gap=gap,
       gradients=gs,gap_gradient=gs[1]-gs[0],linear_cancellation_fraction=1-abs(gs[1]-gs[0])/sum(abs(g) for g in gs),
       step8_safe_radius=old['epsilon_safe'],paired_boundary=root,paired_safe_radius=safe,
       separate_first_order_safe_radius=.9*sep_root,radius_improvement_over_step8=safe/old['epsilon_safe'],
       bound_at_safe_radius=paired_bound(ms,safe),stability_radius=upper/.99999,
       N_iid_95=N_sufficient(eps_iid,a,s,safe),N_trajectory_95=N_sufficient(eps_trajectory,a,s,safe),
       step8_bound_at_001=old_bound(a,s,.01)[0],paired_bound_at_001=paired_bound(ms,.01),
       model_constants=[dict(r=m['r'],sigma=m['sigma'],L=m['L'],A1=m['A1'],A2=m['A2']) for m in ms])

def cost_direct(block):
    M,N,Q,k=block
    S=np.linalg.solve(np.eye(M.size)-np.kron(M,M),N.reshape(-1,order='F')).reshape(M.shape,order='F')
    return np.trace(Q@S)+k

def validate_scalar():
    rows=[];max_gradient_error=0.;max_identity_error=0.;max_ratio=0.;count=0
    for name,a,s in CASES:
        row=scalar_result(name,a,s);b=row['b'];ms=scalar_models(a,s)
        for j in [0,1]:
            val=cost_direct(blocks(a,s,b+1j*1e-25)[j]).imag/1e-25
            max_gradient_error=max(max_gradient_error,abs(val-ms[j]['gradient'][0]))
        for e in np.linspace(-2*row['paired_boundary'],2*row['paired_boundary'],401):
            if abs(e)>=row['stability_radius']:continue
            alt=blocks(a,s,b+e);values=[]
            for m,(M,N,Q,k) in zip(ms,alt):
                Sh=lyap(M,N);v=float(np.trace(Q@Sh)+k);values.append(v)
                exact=float(np.trace((Q-m['Q']+M.T@m['V']@M-m['M'].T@m['V']@m['M'])@Sh))
                max_identity_error=max(max_identity_error,abs(exact-(v-m['J'])))
            err=abs((values[1]-values[0])-row['population_gap']);bd=paired_bound(ms,abs(e))
            assert err<=bd+1e-10
            if bd>1e-12:max_ratio=max(max_ratio,err/bd)
            if bd<abs(row['population_gap']):assert np.sign(values[1]-values[0])==np.sign(row['population_gap'])
            count+=1
        rows.append(row)
    assert max_gradient_error<1e-9
    return dict(cases=rows,validation=dict(scalar_paired_checks=count,max_gradient_error=max_gradient_error,max_exact_identity_residual=max_identity_error,max_gap_error_to_bound_ratio=max_ratio))

if __name__=='__main__':
    r=validate_scalar();(HERE/'step9a_results.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
