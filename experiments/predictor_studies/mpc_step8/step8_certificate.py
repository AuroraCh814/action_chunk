"""Finite-data sign certificate: weighted Lyapunov perturbation + Gaussian OLS.
All bounds concern deployment on the same true plant. No resampling or gain clipping.
"""
from pathlib import Path
import sys,json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as lyap
from scipy.optimize import brentq
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mpc_step7'))
from reproduce_step7 import CASES,alpha

def n2(x):return float(np.linalg.norm(x,2))
def nf(x):return float(np.linalg.norm(x,'fro'))
def sqrt_pd(P):
    e,U=np.linalg.eigh(P);return (U*np.sqrt(e))@U.T

def blocks(a,s,b):
    al=alpha(a,s);f=a*(1-al);g=a*al*b
    return [(np.array([[0.,1.],[-g,a]]),np.diag([1/s,1.]),np.diag([s+g*g,0.]),0.),
            (np.array([[-g,a],[-g*(a+f),a*a]]),np.array([[1+1/s,a],[a,1+a*a]]),np.diag([s+g*g*(1+f*f),s])/2,.5)]

def metric(M,N,Q,kappa=0.):
    P=lyap(M.T,np.eye(len(M)));T=sqrt_pd(P);Ti=np.linalg.inv(T)
    Sigma=lyap(M,N);S=T@Sigma@T.T;Qc=Ti.T@Q@Ti
    return dict(P=P,T=T,Ti=Ti,r=n2(T@M@Ti),sigma=nf(S),q=nf(Qc),J=float(np.trace(Q@Sigma)+kappa),Sigma=Sigma,Q=Q,M=M,N=N,kappa=kappa)

def error_bound(m,eM,eN=0.,eQ=0.,ek=0.):
    if m['r']+eM>=1:return float('inf')
    D=(eN+(2*m['r']*eM+eM**2)*m['sigma'])/(1-(m['r']+eM)**2)
    return eQ*m['sigma']+(m['q']+eQ)*D+ek

def training(a,s):
    P=2/(1-a*a);V=P+1/s;b=a*P/V;R=V-a*a*P*P/V
    def gam(k):return V if k==0 else P*a**abs(k)
    def lag(k):
        g=gam(k);gp=gam(k+1);gm=gam(k-1)
        return np.array([[g/V,(gp-b*g)/np.sqrt(V*R)],[(gm-b*g)/np.sqrt(V*R),((1+b*b)*g-b*(gp+gm))/R]])
    kappa=1+2*n2(lag(1))+2*n2(lag(2))/(1-a)
    return dict(b=b,V=V,R=R,kappa=kappa,P=P)

def scalar_bound(a,s,eps):
    tr=training(a,s);b=tr['b'];g=a*alpha(a,s)*b;f=a*(1-alpha(a,s));dg=a*alpha(a,s)*eps
    total=0.;details=[]
    for h,(M,N,Q,k) in enumerate(blocks(a,s,b),1):
        m=metric(M,N,Q,k)
        Dm=np.array([[0.,0.],[-1.,0.]]) if h==1 else np.array([[-1.,0.],[-(a+f),0.]])
        eM=n2(m['T']@Dm@m['Ti'])*dg
        fac=1. if h==1 else .5*(1+f*f)
        eQ=fac*(2*abs(g)*dg+dg*dg)*float(np.sum(m['Ti'][0]**2))
        bound=error_bound(m,eM,0.,eQ,0.);total+=bound
        details.append(dict(h=h,r=m['r'],margin=1-m['r'],eM=eM,eQ=eQ,B=bound,J=m['J']))
    return total,details

def radius(a,s):
    b=training(a,s)['b'];bb=blocks(a,s,b);gap=metric(*bb[1])['J']-metric(*bb[0])['J']
    hi=.001
    while scalar_bound(a,s,hi)[0]<abs(gap):hi*=2
    star=brentq(lambda e:scalar_bound(a,s,e)[0]-abs(gap),0,hi,xtol=1e-15)
    # Strict, reviewable radius safely inside the sufficient-condition boundary.
    safe=.9*star
    total,details=scalar_bound(a,s,safe)
    return dict(b=b,population_delta=gap,epsilon_boundary=star,epsilon_safe=safe,Bsum=total,blocks=details)

def eps_trajectory(N,a,s,delta=.05):
    t=np.log(3/delta);tr=training(a,s);k=tr['kappa'];den=1-2*k*np.sqrt(t/N)
    if den<=0:return float('inf')
    return np.sqrt(tr['R']/tr['V'])*k*(np.sqrt(2*t/N)+t/N)/den

def eps_iid(N,a,s,delta=.05):
    t=np.log(3/delta);tr=training(a,s);den=N-2*np.sqrt(N*t)
    return np.sqrt(2*t*tr['R']/(tr['V']*den)) if den>0 else float('inf')

def N_sufficient(bound,a,s,eps):
    lo=1;hi=32
    while bound(hi,a,s)>eps:hi*=2
    while lo<hi:
        mid=(lo+hi)//2
        if bound(mid,a,s)<=eps:hi=mid
        else:lo=mid+1
    return lo

def validate():
    rows=[];max_ratio=0.;max_resid=0.;evals=0
    for name,a,s in CASES:
        r=radius(a,s);tr=training(a,s)
        r.update(case=name,a=a,s=s,training_kappa=tr['kappa'],N_iid_95=N_sufficient(eps_iid,a,s,r['epsilon_safe']),N_trajectory_95=N_sufficient(eps_trajectory,a,s,r['epsilon_safe']))
        b=tr['b'];nom=[metric(*v) for v in blocks(a,s,b)]
        # Include both signs of perturbations and radii up to 2x the sign threshold.
        for e in np.linspace(-2*r['epsilon_boundary'],2*r['epsilon_boundary'],401):
            bd,det=scalar_bound(a,s,abs(e))
            hat=[metric(*v) for v in blocks(a,s,b+e)]
            for j in [0,1]:
                err=abs(hat[j]['J']-nom[j]['J']);B=det[j]['B']
                assert err<=B+1e-10
                if B>1e-14 and np.isfinite(B):max_ratio=max(max_ratio,err/B)
                mm=hat[j];max_resid=max(max_resid,nf(mm['Sigma']-mm['M']@mm['Sigma']@mm['M'].T-mm['N'])/max(1,nf(mm['Sigma'])))
                evals+=1
            if bd<abs(r['population_delta']):
                assert np.sign(hat[1]['J']-hat[0]['J'])==np.sign(r['population_delta'])
        rows.append(r)
    # Arbitrary stable, nonnormal M with changing noise and costs exercises general bound.
    rng=np.random.default_rng(20261021);general=0
    for dim in [2,3,5]:
        for rep in range(100):
            M=rng.normal(size=(dim,dim));M*=.7/max(abs(np.linalg.eigvals(M)))
            L=rng.normal(size=(dim,dim));N=L@L.T
            D=rng.normal(size=(dim,dim));Q=D.T@D;nom=metric(M,N,Q)
            dM=rng.normal(size=M.shape);dM*=.2*(1-nom['r'])/n2(nom['T']@dM@nom['Ti'])
            Lh=L+.001*rng.normal(size=L.shape);Nh=Lh@Lh.T
            Dh=D+.001*rng.normal(size=D.shape);Qh=Dh.T@Dh
            eM=n2(nom['T']@dM@nom['Ti']);eN=nf(nom['T']@(Nh-N)@nom['T'].T);eQ=nf(nom['Ti'].T@(Qh-Q)@nom['Ti'])
            B=error_bound(nom,eM,eN,eQ,.001)
            alt=metric(M+dM,Nh,Qh,.001);err=abs(alt['J']-nom['J'])
            assert err<=B+1e-8
            max_ratio=max(max_ratio,err/B);general+=1
    return dict(cases=rows,validation=dict(scalar_controller_evaluations=evals,general_perturbations=general,max_error_to_bound_ratio=max_ratio,max_scaled_lyapunov_residual=max_resid))

if __name__=='__main__':
    result=validate();(HERE/'step8_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
