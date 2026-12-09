"""Directional Gaussian score uncertainty and full-predictor planning sensitivity.
Every finite-N cost bound includes Gram, planner, and stationary-cost remainders.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as lyap
HERE=Path(__file__).resolve().parent
for folder in ['mpc_step7','mpc_step8','mpc_step9']:
    sys.path.insert(0,str(HERE.parent/folder))
from reproduce_step7 import CASES,full_blocks,cost
from step9_paired_gap import sensitivity,remainder,n2,nf

def sym(x):return (x+x.T)/2
def root(x,inverse=False):
    e,U=np.linalg.eigh(sym(x));assert min(e)>0
    return (U*(1/np.sqrt(e) if inverse else np.sqrt(e)))@U.T

def plants():
    out=[(name,np.array([[0.,np.sqrt(s)],[0.,a]]),np.array([0.,1.]),np.diag([.5,1.]),.5) for name,a,s in CASES]
    return out+[('original',np.array([[.5,1.],[0.,.75]]),np.array([.25,1.]),np.eye(2),1.)]

def raw_cov(A,B,W,V,items,lag=0):
    P=lyap(A,W+np.outer(B,B));C=np.array([1.,0.])
    def cov(x,y):
        sx,i=x;sy,j=y
        if sx=='u' and sy=='u':return float(i==j)
        if sx=='y' and sy=='y':return float(C@np.linalg.matrix_power(A,abs(i-j))@P@C)+(V if i==j else 0.)
        if sx=='u':return cov(y,x)
        return float(C@np.linalg.matrix_power(A,i-j-1)@B) if i>j else 0.
    return np.array([[cov(x,(s,t+lag)) for s,t in items] for x in items])

def planner(G,q):
    Z,U=G[:,:q],G[:,q:]
    return -np.linalg.solve(np.eye(len(U))+U.T@U,U.T@Z)

def gain_blocks(A,B,W,V,F,h):
    # Boundary state includes the current measurement and actual previous action.
    C=np.array([[1.,0.]]);AA=np.zeros((4,4));AA[:2,:2]=A;AA[2,:2]=C@A
    BB=np.r_[B,float(C@B),1.][:,None]
    NN=np.zeros((4,4));NN[:2,:2]=W;NN[:2,2]=(W@C.T)[:,0];NN[2,:2]=C@W;NN[2,2]=float(C@W@C.T)+V
    Sel=np.zeros((F.shape[1],4));Sel[0,2]=1
    if F.shape[1]==2:Sel[1,3]=1
    O=np.array([[0.,0.,1.,0.]]);M=np.eye(4);N=np.zeros((4,4));Ds=[];kap=0.
    for j in range(h):
        K=F[j:j+1]@Sel;Ds.extend([O@M,K]);kap+=float(O@N@O.T)
        M=AA@M+BB@K;N=AA@N@AA.T+NN
    D=np.vstack(Ds)/np.sqrt(h)
    return M,N,D.T@D,kap/h,D

def build(case,q=1,H=10):
    name,A,B,W,V=case;d=q+H;m=H
    items=[('y',0)]+([('u',-1)] if q==2 else [])+[('u',j) for j in range(H)]+[('y',j) for j in range(1,H+1)]
    K0=raw_cov(A,B,W,V,items);Vp=K0[:d,:d];Cp=K0[d:,:d]
    G=np.linalg.solve(Vp,Cp.T).T;R=sym(K0[d:,d:]-G@Vp@G.T)
    Vi=root(Vp,True);Rh=root(R);Ri=root(R,True)
    T=np.block([[Vi,np.zeros((d,m))],[-Ri@G,Ri]])
    assert np.allclose(T@K0@T.T,np.eye(d+m),atol=1e-10)
    F=planner(G,q);Fa=F[:2].copy();models=[]
    for h in [1,2]:
        M,N,Q,k,D=gain_blocks(A,B,W,V,Fa,h);dM=[];dD=[];dQ=[]
        for ix in np.ndindex(Fa.shape):
            E=np.zeros_like(Fa);E[ix]=1
            Me,Ne,Qe,ke,De=gain_blocks(A,B,W,V,Fa+E,h)
            dM.append(Me-M);dD.append(De-D);dQ.append((De-D).T@D+D.T@(De-D))
        models.append(sensitivity(M,N,Q,k,dM,dQ,dDs=dD,D=D))
    grad=models[1]['gradient']-models[0]['gradient'];gap=models[1]['J']-models[0]['J']
    U,Z=G[:,q:],G[:,:q];Lp=np.eye(H)+U.T@U;Lt=root(Lp,True)
    J=[];Jfull=[];Jpre=[];KL=[];resid=Z+U@F
    for ij in np.ndindex((m,d)):
        X=np.zeros((m,d));X[ij]=1;E=Rh@X@Vi;dZ,dU=E[:,:q],E[:,q:]
        rhs=dU.T@resid+U.T@(dZ+dU@F)
        DF=-np.linalg.solve(Lp,rhs)
        J.append(DF[:2].reshape(-1));Jfull.append(DF.reshape(-1));Jpre.append((-Lt@rhs).reshape(-1))
        KL.append((Lt@(U.T@dU+dU.T@U)@Lt).reshape(-1))
    J=np.array(J).T;Jfull=np.array(Jfull).T;Jpre=np.array(Jpre).T;KL=np.array(KL).T
    direction=(grad@J).reshape(m,d)
    Vu=Vi[:,q:];Kf=Vi@np.vstack([np.eye(q),F])
    c2=n2(Lt@Vu.T)*n2(R)*n2(Kf)
    k2=n2(Lt@Vu.T)**2*n2(R)
    # Exact covariance tail for any stationary window lag >= H+1.
    base=H+1;P=lyap(A,W+np.outer(B,B));C=np.array([[1.,0.]])
    L=[];O=[]
    for kind,j in items:
        L.append((C@P@np.linalg.matrix_power(A,base-j).T)[0] if kind=='y' else B@np.linalg.matrix_power(A,base-j-1).T)
        O.append((C@np.linalg.matrix_power(A,j))[0] if kind=='y' else np.zeros(2))
    L=T@np.array(L);O=np.array(O).T@T.T
    gam=[T@raw_cov(A,B,W,V,items,k)@T.T for k in range(base)]
    Ast=root(lyap(A.T,np.eye(2)));ar=n2(Ast@A@np.linalg.inv(Ast));cut=80
    partial=sum(n2(L@np.linalg.matrix_power(A,k-base).T@O) for k in range(base,cut))
    Lcut=L@np.linalg.matrix_power(A,cut-base).T
    tail=n2(Lcut@Ast.T)*n2(np.linalg.inv(Ast.T)@O)/(1-ar)
    Kbound=n2(gam[0])+2*(sum(n2(x) for x in gam[1:])+partial+tail)
    return dict(name=name,A=A,B=B,W=W,V=V,q=q,H=H,d=d,m=m,items=items,K0=K0,T=T,Vp=Vp,Vi=Vi,R=R,Rh=Rh,G=G,F=F,Fa=Fa,
        models=models,grad=grad,gap=gap,J=J,Jfull=Jfull,Jpre=Jpre,direction=direction,
        planner_k1=n2(KL),planner_k2=k2,planner_c2=c2,planner_jpre=n2(Jpre),planner_pa=n2(Lt[:2]),
        lag_base=base,gam=gam,tail_L=L,tail_O=O,dependence_bound=Kbound)

def score_matrix(direction):
    m,d=direction.shape;out=np.zeros((m+d,m+d));out[d:,:d]=direction/2;out[:d,d:]=direction.T/2
    return out

def directional_variance(model,B,N=None,independent=False):
    # Variance of N^-1 sum W_t' B W_t; N=None returns its long-run variance.
    g=model['gam'];t0=float(np.trace(B@g[0]@B@g[0]));base=model['lag_base']
    if independent:return 2*t0 if N is None else 2*t0/N
    L,O,A=model['tail_L'],model['tail_O'],model['A']
    X=L.T@B@L;Y=O@B@O.T;K=np.kron(A.T,A.T);I=np.eye(K.shape[0]);IK=np.linalg.inv(I-K)
    if N is None:
        v=t0+2*sum(float(np.trace(B@gg@B@gg.T)) for gg in g[1:])
        v+=2*float(X.reshape(-1,order='F')@IK@Y.reshape(-1,order='F'))
        return max(0.,2*v)
    val=N*t0+2*sum((N-k)*float(np.trace(B@g[k]@B@g[k].T)) for k in range(1,min(N,base)))
    D=N-base
    if D>0:
        weighted=(D*I-(D+1)*K+np.linalg.matrix_power(K,D+1))@IK@IK
        val+=2*float(X.reshape(-1,order='F')@weighted@Y.reshape(-1,order='F'))
    return max(0.,2*val/(N*N))

def quadratic_radius(model,B,N,t,independent=False):
    var=directional_variance(model,B,N,independent)
    K=1. if independent else model['dependence_bound']
    return np.sqrt(2*var*t)+2*K*n2(B)*t/N

def planner_remainder(model,e):
    k=model['planner_k1']*e+model['planner_k2']*e*e
    if k>=1:return float('inf')
    return model['planner_pa']/(1-k)*(k*model['planner_jpre']*e+model['planner_c2']*e*e)

def confidence(model,N,independent=False,delta=.05):
    d,m=model['d'],model['m'];dim=d+m;na=model['Fa'].size
    # One union bound over all symmetric Gram entries, score entries, active
    # linearized gain coordinates, and the single paired gap direction.
    count=d*(d+1)//2+m*d+na+1;t=np.log(2*count/delta)
    RG=np.zeros((d,d));RC=np.zeros((m,d))
    for i in range(d):
      for j in range(i,d):
        B=np.zeros((dim,dim));B[i,j]+=.5;B[j,i]+=.5
        RG[i,j]=RG[j,i]=quadratic_radius(model,B,N,t,independent)
    for i in range(m):
      for j in range(d):
        D=np.zeros((m,d));D[i,j]=1;RC[i,j]=quadratic_radius(model,score_matrix(D),N,t,independent)
    rho=n2(RG);beta=nf(RC);bg=quadratic_radius(model,score_matrix(model['direction']),N,t,independent)
    gain_radii=np.array([quadratic_radius(model,score_matrix(v.reshape(m,d)),N,t,independent) for v in model['J']])
    out=dict(N=N,delta=delta,union_count=count,gram_radius=rho,score_radius=beta,directional_linear_bound=bg,
             linearized_gain_radius=float(np.linalg.norm(gain_radii)),long_run_variance=directional_variance(model,score_matrix(model['direction']),None,independent),
             finite_N_linear_variance=directional_variance(model,score_matrix(model['direction']),N,independent))
    out.update(finite_gap_bound=None,stability_certified=False,ranking_certified=False,planner_remainder=None,gain_radius=None)
    if rho>=1:return out
    e=beta/(1-rho);pr=planner_remainder(model,e)
    if not np.isfinite(pr):return out
    gramrem=beta*rho/(1-rho)
    eta=min(n2(model['J'])*e,np.linalg.norm(gain_radii)+n2(model['J'])*gramrem)+pr
    Rs=[remainder(x,eta) for x in model['models']]
    bound=bg+nf(model['direction'])*gramrem+np.linalg.norm(model['grad'])*pr+sum(Rs)
    out.update(planner_remainder=pr,gain_radius=eta,stability_certified=bool(np.isfinite(bound)))
    if np.isfinite(bound):out.update(finite_gap_bound=float(bound),ranking_certified=bool(bound<abs(model['gap'])))
    return out

def population_report(model):
    return dict(case=model['name'],method='observation_only' if model['q']==1 else 'previous_input',H=model['H'],
        G=model['G'].tolist(),F=model['F'].tolist(),costs=[x['J'] for x in model['models']],gap=model['gap'],
        dependence_bound=model['dependence_bound'],gradient=model['grad'].tolist(),direction_norm=nf(model['direction']),
        gain_score_map_norm=n2(model['J']),planner_k1=model['planner_k1'],planner_k2=model['planner_k2'],planner_c2=model['planner_c2'])
