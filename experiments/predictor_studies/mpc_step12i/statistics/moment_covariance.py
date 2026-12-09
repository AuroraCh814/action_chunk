"""Population covariance of overlapping Gaussian raw-window moments.

Finite head lags are explicit. Remaining sums use the exact plant Kronecker
resolvent, retaining every time lag and natural unequal-history window count.
"""
from pathlib import Path
import importlib.util
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'baseline' if (ROOT/'baseline/mpc_step11').exists() else ROOT.parent
spec=importlib.util.spec_from_file_location('step12i_cov_law',BASE/'mpc_step12b/statistics/dependent_gaussian.py')
law=importlib.util.module_from_spec(spec);spec.loader.exec_module(law)
core=law.core

def sym(x): return (x+x.T)/2

def items_for(p,H=10):
    return [('y',j) for j in range(-p+1,1)]+[('u',j) for j in range(-p+1,0)]+[('u',j) for j in range(H)]+[('y',j) for j in range(1,H+1)]

def geometry(config,p,H=10):
    items=items_for(p,H);A,B,C,W,V=core.matrices(config)
    Gamma=law.raw_cov(config,items);n=len(items);ii,jj=np.triu_indices(n)
    shifted=[(s,j+p-1) for s,j in items];base=H+p
    P=solve_discrete_lyapunov(A,W+B@B.T)
    L=np.vstack([(C@P@np.linalg.matrix_power(A,base-j).T) if s=='y' else (B.T@np.linalg.matrix_power(A,base-j-1).T) for s,j in shifted])
    O=np.column_stack([(C@np.linalg.matrix_power(A,j)).T[:,0] if s=='y' else np.zeros(len(A)) for s,j in shifted])
    K=np.kron(A.T,A.T);I=np.eye(len(K));res=np.linalg.solve(I-K,I)
    # Cov(raw_i raw_j, future_k future_l) = Left K^lag Right.
    left=np.array([np.kron(L[i],L[j]) for i,j in zip(ii,jj)])
    right=np.column_stack([np.kron(O[:,i],O[:,j])+np.kron(O[:,j],O[:,i]) for i,j in zip(ii,jj)])
    gam=[law.raw_cov(config,items,k) for k in range(base)]
    head=[g[ii[:,None],ii[None,:]]*g[jj[:,None],jj[None,:]]+g[ii[:,None],jj[None,:]]*g[jj[:,None],ii[None,:]] for g in gam]
    return dict(config=config,p=p,H=H,items=items,Gamma=Gamma,n=n,ii=ii,jj=jj,base=base,A=A,L=L,O=O,K=K,res=res,left=left,right=right,gam=gam,head=head)

def weighted_power(g,D):
    """sum_{a=0}^{D-1} (D-a) K^a, exact finite geometric formula."""
    if D<=0:return np.zeros_like(g['K'])
    K=g['K'];I=np.eye(len(K));R=g['res']
    return (D*I-(D+1)*K+np.linalg.matrix_power(K,D+1))@R@R

def covariance(g,N,long_run=False):
    if N<1: raise ValueError('Positive window count required.')
    V=g['head'][0].copy() if long_run else N*g['head'][0]
    stop=g['base'] if long_run else min(N,g['base'])
    for k in range(1,stop):
        w=1 if long_run else N-k
        V+=w*(g['head'][k]+g['head'][k].T)
    if long_run:T=g['left']@g['res']@g['right']
    else:T=g['left']@weighted_power(g,N-g['base'])@g['right']
    V+=T+T.T
    return sym(V if long_run else V/(N*N))

def as_matrix(g,v):
    x=np.zeros((g['n'],g['n']));x[g['ii'],g['jj']]=v;x[g['jj'],g['ii']]=v
    return x

def factor(V):
    vals,vec=np.linalg.eigh(sym(V));scale=max(float(np.max(abs(vals))),1e-30)
    if vals[0] < -2e-11*scale:raise ValueError(f'Material covariance non-PSD: {vals[0]}, scale {scale}')
    clipped=np.maximum(vals,0.)
    return vec*np.sqrt(clipped),dict(min_eigenvalue=float(vals[0]),max_eigenvalue=float(vals[-1]),negative_eigenvalue_count=int(np.sum(vals<0)),clipped_negative_mass=float(-np.sum(vals[vals<0])),factor_residual=float(np.linalg.norm((vec*clipped)@vec.T-V,'fro')))

def selector_cov(g,M,Nmat,lag):
    if lag>=0:
        G=law.raw_cov(g['config'],g['items'],lag) if lag<g['base'] else g['L']@np.linalg.matrix_power(g['A'].T,lag-g['base'])@g['O']
    else:
        G=law.raw_cov(g['config'],g['items'],-lag).T if -lag<g['base'] else (g['L']@np.linalg.matrix_power(g['A'].T,-lag-g['base'])@g['O']).T
    return 2*float(np.trace(M@G@Nmat@G.T))

def _tail_scalar(g,M,Nmat,D):
    if D<=0:return 0.
    X=g['L'].T@M@g['L'];Y=g['O']@Nmat@g['O'].T
    # vec(F) convention matches K=A' kron A'.
    return 2*float(X.reshape(-1,order='F')@weighted_power(g,D)@Y.reshape(-1,order='F'))

def linear_average_cross(g,M,Nmat,B,p=6,q=8):
    """Covariance of selector averages on t=p-1..B+2 and q-1..B+2.

    g must represent a common raw anchor containing both windows. Selectors
    may differ. Retains two extra valid rows of p6, and all correlated lags.
    """
    if p>q: return linear_average_cross(g,Nmat,M,B,q,p)
    n1=B+4-p;n2=B+4-q;a0=p-1;b0=q-1;end=B+2
    def count(k):return max(0,min(end,end-k)-max(a0,b0-k)+1)
    val=0.
    for k in range(-(g['base']-1),g['base']):
        w=count(k)
        if w:val+=w*selector_cov(g,M,Nmat,k)
    # base >= q-p: positive weights n1-k, negative weights n2-k.
    if g['base']<q-p:raise ValueError('Tail starts before interval kink.')
    val+=_tail_scalar(g,M,Nmat,n1-g['base'])
    val+=_tail_scalar(g,Nmat,M,n2-g['base'])
    return val/(n1*n2)
