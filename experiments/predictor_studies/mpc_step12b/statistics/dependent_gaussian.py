"""Full-predictor OLS confidence under the existing overlapping trajectory law.

The normalized error is R^-1/2 (Ghat-G) Sigma^1/2.  No conditioning on the
entire regressor stack is used.  Gaussian quadratic forms retain all temporal
dependence; finite lag variances are evaluated by a four-dimensional resolvent.
This is an exact-arithmetic theorem evaluated numerically, not interval code.
"""
from pathlib import Path
import importlib.util
import json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as lyap

HERE=Path(__file__).resolve().parent
CANDIDATES=[HERE.parents[1]/'research_step12a/baseline/mpc_step11/experiment/step11_core.py',
            HERE.parents[1]/'mpc_step11/experiment/step11_core.py']
CORE=next(p for p in CANDIDATES if p.exists())
spec=importlib.util.spec_from_file_location('step11_statistics_core',CORE)
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)

def sym(M):return (M+M.T)/2
def op(M):return float(np.linalg.norm(M,2))
def root(M,inverse=False):
    w,v=np.linalg.eigh(sym(M))
    if min(w)<=0:raise ValueError('Covariance is not positive definite.')
    return (v*(1/np.sqrt(w) if inverse else np.sqrt(w)))@v.T

def raw_cov(config,items,lag=0):
    A,B,C,W,V=core.matrices(config)
    P=lyap(A,W+B@B.T)
    def one(left,right):
        kind,i=left;kind2,j=right
        if kind=='u' and kind2=='u':return float(i==j)
        if kind=='y' and kind2=='y':
            return float((C@np.linalg.matrix_power(A,abs(i-j))@P@C.T).item())+(float(V.item()) if i==j else 0.)
        if kind=='u':return one(right,left)
        return float((C@np.linalg.matrix_power(A,i-j-1)@B).item()) if i>j else 0.
    return np.array([[one(a,(s,t+lag)) for s,t in items] for a in items])

def build(config,p,H=10,tail_cut=100):
    A,B,C,W,V=core.matrices(config)
    q=2*p-1;d=q+H;m=H
    items=[('y',j) for j in range(-p+1,1)]+[('u',j) for j in range(-p+1,0)]+[('u',j) for j in range(H)]+[('y',j) for j in range(1,H+1)]
    raw=raw_cov(config,items)
    Sigma=raw[:d,:d];cross=raw[d:,:d]
    G=np.linalg.solve(Sigma,cross.T).T
    R=sym(raw[d:,d:]-G@Sigma@G.T)
    Si=root(Sigma,True);Sh=root(Sigma);Ri=root(R,True);Rh=root(R)
    transform=np.block([[Si,np.zeros((d,m))],[-Ri@G,Ri]])
    lag0=transform@raw@transform.T
    assert np.max(np.abs(lag0-np.eye(d+m)))<1e-10
    # Nonnegative time offsets make the tail representation require no inverse A.
    shifted=[(s,j+p-1) for s,j in items]
    base=H+p
    P=lyap(A,W+B@B.T)
    L0=np.vstack([(C@P@np.linalg.matrix_power(A,base-j).T) if s=='y'
                  else (B.T@np.linalg.matrix_power(A,base-j-1).T) for s,j in shifted])
    O0=np.column_stack([(C@np.linalg.matrix_power(A,j)).T[:,0] if s=='y' else np.zeros(len(A)) for s,j in shifted])
    L=transform@L0;O=O0@transform.T
    gam=[transform@raw_cov(config,items,k)@transform.T for k in range(base)]
    # Tail is L (A')^(k-base) O.  Z - A Z A'=I is a metric for A'.
    Z=sym(lyap(A,np.eye(len(A))));Zi=root(Z,True);Zh=root(Z)
    r=float(np.sqrt(1-1/np.linalg.eigvalsh(Z)[-1]))
    partial=sum(op(L@np.linalg.matrix_power(A.T,k-base)@O) for k in range(base,tail_cut))
    Lcut=L@np.linalg.matrix_power(A.T,tail_cut-base)
    tail=op(Lcut@Zi)*op(Zh@O)/(1-r)
    K=op(gam[0])+2*(sum(op(g) for g in gam[1:])+partial+tail)
    K=float(np.nextafter(K*(1+1e-12)+1e-12,np.inf))
    Kk=np.kron(A.T,A.T);Id=np.eye(len(Kk));resolvent=np.linalg.solve(Id-Kk,Id)
    out=dict(config=config,p=p,H=H,q=q,d=d,m=m,items=items,Sigma=Sigma,Sh=Sh,Si=Si,R=R,Rh=Rh,Ri=Ri,G=G,
             transform=transform,gam=gam,L=L,O=O,A=A,base=base,K=K,Kk=Kk,resolvent=resolvent,
             covariance_tail_bound=tail,tail_cut=tail_cut,metric_contraction=r,
             whitening_residual=float(np.max(np.abs(lag0-np.eye(d+m)))))
    # Cached selectors and scalar quadratic-form variance coefficients.
    selectors=[]
    for i in range(d):
        for j in range(i,d):
            M=np.zeros((d+m,d+m));M[i,j]+=.5;M[j,i]+=.5
            selectors.append(('gram',i,j,M))
    for i in range(m):
        for j in range(d):
            M=np.zeros((d+m,d+m));M[d+i,j]=M[j,d+i]=.5
            selectors.append(('score',i,j,M))
    out['selectors']=selectors
    out['selector_stats']=[variance_parts(out,M) for _,_,_,M in selectors]
    return out

def variance_parts(model,M):
    L,O=model['L'],model['O']
    X=L.T@M@L;Y=O@M@O.T
    return dict(t0=float(np.trace(M@M)),head=np.array([float(np.trace(M@g@M@g.T)) for g in model['gam'][1:]]),
                x=X.reshape(-1,order='F'),y=Y.reshape(-1,order='F'),op=op(M))

def variance_from_parts(model,s,N):
    base=model['base'];val=N*s['t0']
    stop=min(N,base)
    if stop>1:val+=2*float(np.arange(N-1,N-stop,-1)@s['head'][:stop-1])
    D=N-base
    if D>0:
        K=model['Kk'];I=np.eye(len(K));R=model['resolvent']
        weighted=(D*I-(D+1)*K+np.linalg.matrix_power(K,D+1))@R@R
        val+=2*float(s['x']@weighted@s['y'])
    return max(0.,2*val/(N*N))

def confidence(model,N,delta=.05):
    d,m=model['d'],model['m'];count=len(model['selectors']);t=float(np.log(2*count/delta))
    gram=np.zeros((d,d));score=np.zeros((m,d))
    for (kind,i,j,_),s in zip(model['selectors'],model['selector_stats']):
        var=variance_from_parts(model,s,N)
        b=np.sqrt(2*var*t)+2*model['K']*s['op']*t/N
        if kind=='gram':gram[i,j]=gram[j,i]=b
        else:score[i,j]=b
    rho=op(gram);beta=float(np.linalg.norm(score,'fro'))
    return dict(N=int(N),delta=delta,union_count=count,tail_log=t,gram_radius=rho,score_radius=beta,
                normalized_predictor_radius=beta/(1-rho) if rho<1 else None,
                gram_invertibility_certified=bool(rho<1),dependence_bound=model['K'])

def add_task_geometry(model,planner_module):
    """Attach only population-determined first-action score directions."""
    q=model['q'];W=model['Sigma'][:q,:q]
    L=model['Sh'][:q,:q]
    # Future exploration controls are independent of the history, so Sigma is
    # block diagonal and the symmetric full square root has history block L.
    assert np.max(abs(model['Sigma'][:q,q:]))<1e-12
    c=planner_module.constants(model['G'],q,W,history_factor=L)
    J=planner_module.normalized_jacobian(c,model['Rh'])
    d,m=model['d'],model['m'];directions=[]
    for row in J:
        D=row.reshape(m,d);M=np.zeros((d+m,d+m))
        M[d:,:d]=D/2;M[:d,d:]=D.T/2
        directions.append(variance_parts(model,M))
    model['planner_constants']=c;model['task_J']=J
    model['task_stats']=directions;model['planner_module']=planner_module
    model['refined_remainder_constants']=planner_module.refined_normalized_constants(c,model['Rh'])
    return model

def task_confidence(model,N,delta=.05,observed_gram=None):
    """Gain-coordinate concentration + exact Gram and planner corrections.

    The optional observed_gram version does not condition probability on that
    Gram value. It uses the same unconditional score event and checks its
    deterministic consequences at the realized Gram, a population-dependent
    a posteriori diagnostic. The default is a fixed-N a priori guarantee.
    """
    d,m,q=model['d'],model['m'],model['q']
    count=len(model['selectors'])+q;t=float(np.log(2*count/delta))
    gram=np.zeros((d,d));score=np.zeros((m,d))
    for (kind,i,j,_),s in zip(model['selectors'],model['selector_stats']):
        var=variance_from_parts(model,s,N)
        b=np.sqrt(2*var*t)+2*model['K']*s['op']*t/N
        if kind=='gram':gram[i,j]=gram[j,i]=b
        else:score[i,j]=b
    rho=op(gram);beta=float(np.linalg.norm(score,'fro'))
    coords=[np.sqrt(2*variance_from_parts(model,s,N)*t)+2*model['K']*s['op']*t/N for s in model['task_stats']]
    linear=float(np.linalg.norm(coords));Jnorm=op(model['task_J'])
    result=dict(N=int(N),delta=delta,union_count=count,gram_radius=rho,score_radius=beta,
                linear_task_radius=linear,first_action_gain_radius=None,planner_remainder=None,
                normalized_predictor_radius=None,gram_correction=None,
                normalized_J_norm=Jnorm,observed_gram_used=observed_gram is not None)
    if observed_gram is None:
        if rho>=1:return result
        invnorm=1/(1-rho);inverse_gap=rho/(1-rho)
    else:
        eig=np.linalg.eigvalsh(sym(observed_gram))
        if eig[0]<=0:return result
        invnorm=1/eig[0];inverse_gap=max(abs(1/eig-1))
    e=beta*invnorm;gramcorrection=Jnorm*beta*inverse_gap
    c=model['planner_constants'];pm=model['planner_module']
    remainder=pm.refined_normalized_remainder_radius(e,c,model['Rh'],model['refined_remainder_constants'])
    bound=linear+gramcorrection+remainder if remainder is not None else None
    uniform=pm.normalized_uniform_bound(e,c,model['Rh'])['bound']
    if remainder is not None:uniform=min(uniform,Jnorm*e+remainder)
    result.update(normalized_predictor_radius=e,gram_correction=gramcorrection,
                  planner_remainder=remainder,directional_first_action_gain_radius=bound,
                  uniform_first_action_gain_radius=uniform,
                  first_action_gain_radius=min(uniform,bound) if bound is not None else uniform)
    return result

def sample_size_for_gain(model,radius,delta=.05,cap=10**15):
    def good(n):
        r=task_confidence(model,n,delta)['first_action_gain_radius']
        return r is not None and r<radius
    hi=max(1,model['d']);lo=0
    while not good(hi):
        lo=hi;hi*=2
        if hi>cap:return dict(N=None,cap=cap,target_gain_radius=radius)
    while hi-lo>1:
        mid=(lo+hi)//2
        if good(mid):hi=mid
        else:lo=mid
    return dict(N=hi,target_gain_radius=radius,confidence=task_confidence(model,hi,delta),
                below_candidate=task_confidence(model,max(1,hi-1),delta))

def sample_size_for_radius(model,radius,delta=.05,cap=10**15):
    """A sufficient fixed-N threshold, not a necessary training size.

    Search uses bisection as an efficient candidate finder, then evaluates
    the final returned N directly. No global monotonicity claim is needed.
    """
    def good(n):
        e=confidence(model,n,delta)['normalized_predictor_radius']
        return e is not None and e<radius
    hi=max(1,model['d']);lo=0
    while not good(hi):
        lo=hi;hi*=2
        if hi>cap:return dict(N=None,cap=cap,target_radius=radius)
    while hi-lo>1:
        mid=(lo+hi)//2
        if good(mid):hi=mid
        else:lo=mid
    return dict(N=hi,target_radius=radius,confidence=confidence(model,hi,delta),
                below_candidate=confidence(model,max(1,hi-1),delta))

def validate(model):
    """Dense stack check at N=5, plus algebraic tail and population checks."""
    N=5;dim=model['d']+model['m'];config=model['config'];T=model['transform']
    stack=np.block([[T@raw_cov(config,model['items'],j-i)@T.T for j in range(N)] for i in range(N)])
    maxv=0.
    for ix in [0,len(model['selectors'])//2,len(model['selectors'])-1]:
        M=model['selectors'][ix][3];selector=np.kron(np.eye(N),M)/N
        direct=2*float(np.trace(selector@stack@selector@stack))
        maxv=max(maxv,abs(direct-variance_from_parts(model,model['selector_stats'][ix],N)))
    tailerr=0.
    for k in [model['base'],model['base']+1,model['base']+8]:
        direct=T@raw_cov(config,model['items'],k)@T.T
        fast=model['L']@np.linalg.matrix_power(model['A'].T,k-model['base'])@model['O']
        tailerr=max(tailerr,float(np.max(abs(direct-fast))))
    G0=core.population(config,model['p'],model['H'])['G']
    return dict(dense_stack_variance_error=maxv,lag_tail_identity_error=tailerr,
                population_G_error=float(np.max(abs(model['G']-G0))),
                stack_norm=float(np.linalg.norm(stack,2)),stack_norm_bound=model['K'])

def main():
    configs=core.plants();output=[]
    for c,p in [(c,4) for c in configs]+[(next(c for c in configs if c['name']=='coupled_a0.85_v10'),5)]:
        model=build(c,p)
        row=dict(plant=c['name'],p=p,H=10,dependence_bound=model['K'],validation=validate(model),
                 confidence=[confidence(model,N) for N in [64,256,1024,8192,65536,1048576]],
                 design_sample_requirements=[sample_size_for_radius(model,e) for e in [.1,.03,.01]])
        output.append(row)
        print(c['name'],p,model['K'],row['confidence'][3]['normalized_predictor_radius'],flush=True)
    (HERE/'gaussian_confidence_results.json').write_text(json.dumps(output,indent=2))

if __name__=='__main__':main()
