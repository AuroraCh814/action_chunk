"""Second-order full-predictor gap and a realized cubic remainder certificate.

All population quantities come from the unchanged Step 9B construction.
The polynomial is in centered normalized sample moments, not in a Gaussian
replacement for those moments. Its calibration is a separate operation.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as lyap
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mpc_step9b'))
from step9b_directional import *
HERE=Path(__file__).resolve().parent

def cost_hessian(mo,h):
    """Differentiate the covariance Lyapunov equation twice, in gain coordinates."""
    model=mo['models'][h-1];M,S,Q=model['M'],model['Sigma'],model['Q']
    _,_,_,_,D=gain_blocks(mo['A'],mo['B'],mo['W'],mo['V'],mo['Fa'],h)
    dDs=[]
    for ij in np.ndindex(mo['Fa'].shape):
        e=np.zeros_like(mo['Fa']);e[ij]=1
        dDs.append(gain_blocks(mo['A'],mo['B'],mo['W'],mo['V'],mo['Fa']+e,h)[4]-D)
    dMs=np.array(model['dMs']);dQs=np.array(model['dQ1s']);dDs=np.array(dDs)
    resolvent=np.linalg.inv(np.eye(M.size)-np.kron(M,M))
    def solve(rhs):return (resolvent@rhs.reshape(-1)).reshape(M.shape)
    dSs=[solve(E@S@M.T+M@S@E.T) for E in dMs]
    n=len(dMs);HH=np.zeros((n,n))
    for i in range(n):
      for j in range(n):
        Ei,Ej=dMs[i],dMs[j];Si,Sj=dSs[i],dSs[j]
        Sij=solve(Ei@Sj@M.T+M@Sj@Ei.T+Ej@Si@M.T+M@Si@Ej.T+Ei@S@Ej.T+Ej@S@Ei.T)
        Qij=dDs[i].T@dDs[j]+dDs[j].T@dDs[i]
        HH[i,j]=np.trace(Qij@S+dQs[i]@Sj+dQs[j]@Si+Q@Sij)
    assert np.max(abs(HH-HH.T))<1e-8
    model.update(dDs=dDs,D=D,second_covariance=dSs,covariance_resolvent=resolvent,Hessian=sym(HH))
    return sym(HH)

def build_second(case,q=1,H=10):
    mo=build(case,q,H);d,m=mo['d'],mo['m'];nc=m*d
    hess=cost_hessian(mo,2)-cost_hessian(mo,1)
    ij=list(zip(*np.triu_indices(d)));Ab=[]
    for i,j in ij:
        a=np.zeros((d,d));a[i,j]=1;a[j,i]=1;Ab.append(a)
    Ab=np.array(Ab);na=len(ij);dim=nc+na
    # Coordinates: row-major C entries, then upper-triangular A-I entries.
    coords=[(d+i,j) for i in range(m) for j in range(d)]+ij
    Bs=np.zeros((dim,d+m,d+m))
    for k,(i,j) in enumerate(coords):Bs[k,i,j]+=.5;Bs[k,j,i]+=.5
    U,Z=mo['G'][:,q:],mo['G'][:,:q];F=mo['F'];L=np.eye(H)+U.T@U
    E=[]
    for k in range(nc):
        x=np.zeros((m,d));x.flat[k]=1;E.append(mo['Rh']@x@mo['Vi'])
    E=np.array(E);EU=E[:,:,q:];ER=E[:,:,:q]+EU@F
    dL=np.einsum('ma,imb->iab',U,EU)+np.einsum('ima,mb->iab',EU,U)
    F1=mo['Jfull'].T.reshape(nc,H,q)
    gmat=np.zeros((H,q));gmat[:2]=mo['grad'].reshape(2,q)
    adj=np.linalg.solve(L.T,gmat)
    qb=-np.einsum('aq,iab,jbq->ij',adj,dL,F1)-np.einsum('aq,ima,jmq->ij',adj,EU,ER)
    Qplanner=sym(qb);Qcost=.5*mo['J'].T@hess@mo['J']
    QT=np.zeros((dim,dim));QT[:nc,:nc]=Qplanner+Qcost
    QT[:nc,nc:]=-.5*np.column_stack([(mo['direction']@a).reshape(-1) for a in Ab])
    QT[nc:,:nc]=QT[:nc,nc:].T
    lin=np.r_[mo['direction'].reshape(-1),np.zeros(na)]
    mo.update(gap_Hessian=hess,moment_B=Bs,moment_coords=np.array(coords),A_basis=Ab,A_indices=ij,
              nc=nc,moment_dim=dim,quadratic=QT,linear=lin,Qplanner=Qplanner,Qcost=Qcost)
    return mo

def moment_vector(mo,C,Aerr):
    ii=np.array(mo['A_indices']);return np.r_[C.reshape(-1),Aerr[ii[:,0],ii[:,1]]]

def split_moment(mo,w):
    C=w[:mo['nc']].reshape(mo['m'],mo['d'])
    A=np.einsum('i,ijk->jk',w[mo['nc']:],mo['A_basis'])
    return C,A

def gain_terms(mo,C,Aerr):
    """Homogeneous first and second gain terms; full F2 includes learned Gu."""
    q,H=mo['q'],mo['H'];U=mo['G'][:,q:];F=mo['F'];E=mo['Rh']@C@mo['Vi']
    EZ,EU=E[:,:q],E[:,q:];L=np.eye(H)+U.T@U
    F1=(mo['Jfull']@C.reshape(-1)).reshape(H,q)
    F2=-np.linalg.solve(L,(U.T@EU+EU.T@U)@F1+EU.T@(EZ+EU@F))
    g1=F1[:2].reshape(-1)
    g2=F2[:2].reshape(-1)-mo['J']@(C@Aerr).reshape(-1)
    return g1,g2

def moment_covariance(mo,N=None,independent=False):
    """Exact finite-N covariance; N=None gives long-run covariance.
    The state-space tail is summed algebraically, with no lag truncation.
    """
    idx=mo['moment_coords'];ii,jj=idx[:,0],idx[:,1]
    def lagcov(g):
        return g[np.ix_(ii,ii)]*g[np.ix_(jj,jj)]+g[np.ix_(ii,jj)]*g[np.ix_(jj,ii)]
    G0=lagcov(mo['gam'][0])
    if independent:return G0 if N is None else G0/N
    base=mo['lag_base'];out=G0.copy() if N is None else N*G0
    for k in range(1,base if N is None else min(base,N)):
        g=lagcov(mo['gam'][k]);out+=(g+g.T)*(1 if N is None else N-k)
    if N is None or N>base:
        L,O,A=mo['tail_L'],mo['tail_O'],mo['A'];Bs=mo['moment_B']
        X=np.array([L.T@b@L for b in Bs]).reshape(len(Bs),-1,order='C')
        Y=np.array([O@b@O.T for b in Bs]).reshape(len(Bs),-1,order='C')
        K=np.kron(A.T,A.T);I=np.eye(K.shape[0]);IK=np.linalg.inv(I-K)
        if N is None:weighted=IK
        else:
            n=N-base;weighted=(n*I-(n+1)*K+np.linalg.matrix_power(K,n+1))@IK@IK
        tail=2*X@weighted@Y.T
        out+=tail+tail.T
    return sym(out if N is None else out/(N*N))

def polynomial_statistics(mo,N,independent=False):
    cov=moment_covariance(mo,N,independent);T,l=mo['quadratic'],mo['linear']
    # Bias is exact for the polynomial. The quadratic variance below belongs
    # to a Gaussian replacement of the moment vector, not its exact finite-N law.
    mean=float(np.trace(T@cov));v1=float(l@cov@l)
    v2=float(2*np.trace((T@cov)@(T@cov)))
    return dict(polynomial_mean=mean,linear_variance=v1,gaussian_quadratic_variance=v2,
                gaussian_polynomial_variance=v1+v2)

def cost_cubic_bound(model,e):
    """Actual-direction cubic remainder, without evaluating perturbed cost."""
    M,S,T,Ti,V=model['M'],model['Sigma'],model['T'],model['Ti'],model['V']
    E=np.einsum('i,ijk->jk',e,np.array(model['dMs']))
    D1=np.einsum('i,ijk->jk',e,model['dDs']);D=model['D']
    H=D.T@D1+D1.T@D+E.T@V@M+M.T@V@E
    K=D1.T@D1+E.T@V@E
    S1=(model['covariance_resolvent']@(E@S@M.T+M@S@E.T).reshape(-1)).reshape(M.shape)
    Mh=M+E;rh=n2(T@Mh@Ti)
    if rh>=1:return float('inf'),rh
    force1=E@S@M.T+M@S@E.T+E@S@E.T
    force2=E@S@E.T+Mh@S1@Mh.T-M@S1@M.T
    ds=nf(T@force1@T.T)/(1-rh*rh);d2=nf(T@force2@T.T)/(1-rh*rh)
    return nf(Ti.T@H@Ti)*d2+nf(Ti.T@K@Ti)*ds,rh

def evaluate_expansion(mo,C,Aerr,Fhat):
    w=moment_vector(mo,C,Aerr);g1,g2=gain_terms(mo,C,Aerr)
    e=(Fhat[:2]-mo['Fa']).reshape(-1);er3=e-g1-g2
    linear=float(mo['linear']@w);quad=float(w@mo['quadratic']@w)
    quad_gram=-float(np.sum(mo['direction']*(C@Aerr)))
    c=C.reshape(-1);quad_planner=float(c@mo['Qplanner']@c);quad_cost=float(c@mo['Qcost']@c)
    bounds=[cost_cubic_bound(mm,e) for mm in mo['models']]
    composed=abs(float(mo['grad']@er3))+.5*abs(float((e-g1)@mo['gap_Hessian']@(e+g1)))
    bound=composed+sum(b[0] for b in bounds)
    return dict(linear=linear,quadratic=quad,quadratic_gram=quad_gram,quadratic_planner=quad_planner,
                quadratic_cost=quad_cost,polynomial=linear+quad,cubic_bound=float(bound),
                stability_metric_norms=[b[1] for b in bounds],gain_first_norm=float(np.linalg.norm(g1)),
                gain_second_norm=float(np.linalg.norm(g2)),gain_cubic_norm=float(np.linalg.norm(er3)))

def json_default(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x).__name__)
