"""Second-order signed learned-cost expansion in centered raw OLS moments.

No learned stationary covariance or actual deployed cost is used to build the
center or finite certificate. Population quantities are an auditor benchmark.
"""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, block_diag


def sym(x):return (x+x.T)/2

def scalar(x):return float(np.asarray(x).item())

def op(x):return float(np.linalg.norm(x,2))


def geometry(pop):
    M,b,Z,c,Sigma=[np.asarray(pop[k],float) for k in ('M','b','Z','c','Sigma')]
    S=float(pop['S']);G0=np.asarray(pop['population']['G']);F0=np.asarray(pop['population']['F']);q=Z.shape[0]
    Phi=block_diag(np.asarray(pop['Gamma']),np.eye(G0.shape[1]-q));Phi_inv=np.linalg.inv(Phi)
    P=sym(solve_discrete_lyapunov(M.T,S*c.T@c));w=S*c+b.T@P@M
    metric=sym(solve_discrete_lyapunov(M.T,np.eye(len(M))))
    eig,V=np.linalg.eigh(metric);T=(V*np.sqrt(eig))@V.T;Ti=(V/np.sqrt(eig))@V.T
    U0=G0[:,q:];Z0=G0[:,:q];K0=np.eye(U0.shape[1])+U0.T@U0
    return dict(M=M,b=b,Z=Z,c=c,Sigma=Sigma,S=S,G0=G0,F0=F0,q=q,Phi=Phi,Phi_inv=Phi_inv,
                P=P,w=w,r=S+scalar(b.T@P@b),g=2*w@Sigma@Z.T,D0=S*scalar(c@Sigma@c.T),
                metric=metric,T=T,Ti=Ti,A=T@M@Ti,X=T@Sigma@T,bt=T@b,wt=w@Ti,
                U0=U0,Z0=Z0,K0=K0,K0_inv=np.linalg.inv(K0))


def planner_first(g,E):
    q=g['q'];Ez,Eu=E[:,:q],E[:,q:];U,Z,F=g['U0'],g['Z0'],g['F0']
    D=U.T@Eu+Eu.T@U
    return -g['K0_inv']@(U.T@Ez+Eu.T@Z+D@F)


def expand(g,dgram,dscore,details=True):
    """Homogeneous linear and quadratic terms.

    dgram = empirical E[phi phi'] - population Phi, shape dxd.
    dscore = empirical E[(target-G0 phi) phi'], shape Hxd.
    Both are centered; the raw target-feature cross perturbation is
    dcross=dscore+G0@dgram. There are no sample-size factors hidden here.
    """
    E1=dscore@g['Phi_inv'];E2=-E1@dgram@g['Phi_inv']
    F1=planner_first(g,E1);F2gram=planner_first(g,E2)
    Ez,Eu=E1[:,:g['q']],E1[:,g['q']:]
    D1=g['U0'].T@Eu+Eu.T@g['U0']
    R2=Eu.T@Ez+Eu.T@Eu@g['F0']
    F2planner=-g['K0_inv']@(R2+D1@F1)
    F2=F2gram+F2planner;f1=F1[:1];f2=F2[:1];L1=f1@g['Z'];H1=g['b']@L1
    Sigma1=sym(solve_discrete_lyapunov(g['M'],H1@g['Sigma']@g['M'].T+g['M']@g['Sigma']@H1.T))
    terms=dict(linear=scalar(g['g']@f1.T),gram=scalar(g['g']@F2gram[:1].T),
               planner=scalar(g['g']@F2planner[:1].T),covariance=2*scalar(g['w']@Sigma1@L1.T),
               energy=g['r']*scalar(L1@g['Sigma']@L1.T))
    terms['quadratic']=sum(terms[k] for k in ('gram','planner','covariance','energy'))
    terms['center']=g['D0']+terms['linear']+terms['quadratic']
    if details:terms.update(E1=E1,E2=E2,F1=F1,F2=F2,f1=f1,f2=f2,L1=L1,Sigma1=Sigma1)
    return terms


def expand_raw_cross(g,dgram,dcross,details=True):
    return expand(g,dgram,dcross-g['G0']@dgram,details)


def certificate(g,dgram,dscore):
    """Finite deterministic interval, conditional only on explicit gates.

    Full sample moments determine fitted G and the planner normal equation.
    The learned covariance and its exact cost are NEVER evaluated here.
    The interval is an auditor theorem, not a probability guarantee or a
    data-only selection rule. A failed gate is inconclusive.
    """
    z=expand(g,dgram,dscore,True)
    gram=sym(g['Phi']+dgram);ev=np.linalg.eigvalsh(gram)
    out={k:z[k] for k in ('linear','gram','planner','covariance','energy','quadratic','center')}
    out.update(gram_min_eigenvalue=float(ev[0]),gram_gate=bool(ev[0]>0),stability_gate=False,bound=None)
    if ev[0]<=0:return out
    Ghat=g['G0']+np.linalg.solve(gram,dscore.T).T
    Uh,Zh=Ghat[:,g['q']:],Ghat[:,:g['q']]
    Kh=np.eye(Uh.shape[1])+Uh.T@Uh
    Fapprox=g['F0']+z['F1']+z['F2']
    residual=Kh@Fapprox+Uh.T@Zh
    # Exact normal-equation residual identity, no cost evaluation.
    Rf=(-np.linalg.solve(Kh,residual))[:1]
    df=z['f1']+z['f2']+Rf
    L=df@g['Z'];l=L@g['Ti'];l1=z['L1']@g['Ti'];lr=Rf@g['Z']@g['Ti']
    ldelta=l-l1;E=g['bt']@l;Ah=g['A']+E
    contraction=op(Ah);out['metric_contraction']=contraction
    out['stability_gate']=bool(contraction<1)
    out['planner_residual_norm']=op(residual)
    out['first_action_remainder_norm']=op(Rf)
    if contraction>=1:return out
    # Learned Lyapunov resolvent is bounded by 1/(1-||Ah||^2).
    denom=1-contraction**2;X=g['X'];X1=g['T']@z['Sigma1']@g['T']
    forcing=E@X@g['A'].T+g['A']@X@E.T+E@X@E.T
    rem_forcing=forcing-X1+Ah@X1@Ah.T
    cov_change=op(forcing)/denom;cov_remainder=op(rem_forcing)/denom
    Rlinear=2*op(g['wt'])*op(X)*op(lr)
    Rcov=2*op(g['wt'])*(cov_remainder*op(l)+op(X1)*op(ldelta))
    Rquad=g['r']*(op(X)*op(ldelta)*(op(l)+op(l1))+cov_change*op(l)**2)
    bound=float(np.nextafter((Rlinear+Rcov+Rquad)*(1+1e-12)+1e-14,np.inf))
    out.update(bound=bound,lower=z['center']-bound,upper=z['center']+bound,
               remainder_linear=Rlinear,remainder_covariance=Rcov,remainder_quadratic=Rquad,
               covariance_change_bound=cov_change,covariance_secondorder_bound=cov_remainder,
               nominal_metric_contraction=op(g['A']))
    return out


def paired_certificate(low,high):
    out=dict(center=high['center']-low['center'],available=bool(low['bound'] is not None and high['bound'] is not None))
    if not out['available']:out.update(bound=None,lower=None,upper=None,sign='abstain');return out
    rad=low['bound']+high['bound'];lo=out['center']-rad;hi=out['center']+rad
    out.update(bound=rad,lower=lo,upper=hi,sign='higher_history_better' if hi<0 else ('lower_history_better' if lo>0 else 'abstain'))
    return out
