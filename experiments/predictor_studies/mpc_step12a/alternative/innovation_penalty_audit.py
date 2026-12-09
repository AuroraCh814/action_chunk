"""Numerical audit, not new experimental evidence: positive innovation energy.

The physical-state covariance evaluator can lose a tiny nonnegative penalty
when it subtracts almost equal control and Kalman-feedback signals.  This
realization instead forms their discrepancy before computing second moments.
The high-precision branch recomputes Riccati and planner quantities at 80 digits
and bounds the uncomputed impulse tail with a separately checked Lyapunov metric.
No raw physical-evaluator results are overwritten.  This is reproducible
high-precision numerical validation, not formal interval arithmetic.
"""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
# Support both the working research_step12a/baseline layout and a cumulative
# archive with sibling mpc_step11 and mpc_step12a directories.
for old_root in (ROOT/'baseline/mpc_step11', ROOT.parent/'mpc_step11'):
    for subdirectory in ('experiment','validation'):
        candidate=old_root/subdirectory
        if candidate.is_dir():sys.path.insert(0,str(candidate))
sys.path.insert(0, str(ROOT/'validation'))
import independent_step12a as hp


def innovation_penalty(cert):
    """Double-precision discrepancy realization for a certificate dictionary."""
    ma=cert['matrices']; p=cert['p']
    AH,B,L,KH,delta=[np.asarray(ma[k],float) for k in ('AH','B','L','KH','deltaK')]
    F=np.asarray(cert['window']['Fp'],float)
    terms=[np.asarray(x,float) for x in cert['window']['Ns']]
    n=AH.shape[0]; dim=n*p+p-1
    f=KH@F
    g=[float((KH@x).item()) for x in reversed(terms)]
    M=np.zeros((dim,dim)); G=np.zeros((dim,1)); c=np.zeros((1,dim))
    M[:n,:n]+=AH; M[:n,n*(p-1):n*p]-=B@f
    c[:,:n]+=delta; c[:,n*(p-1):n*p]-=f
    for k in range(1,p):
        M[:n,n*p+k-1:n*p+k]+=B*g[k]
        c[0,n*p+k-1]+=g[k]
    for k in range(1,p):M[n*k:n*(k+1),n*(k-1):n*k]=np.eye(n)
    if p>1:
        G[n*p,0]=1
        if p>2:M[n*p+1:,n*p:-1]=np.eye(p-2)
    G[:n]=AH@L+B*g[0]
    feed=float((delta@L).item())+g[0]
    Sy=float(np.asarray(ma['Sy']).item()); S=float(np.asarray(ma['S']).item())
    Q=G@G.T
    P=solve_discrete_lyapunov(M,Q)
    energy=float((c@P@c.T).item())+feed*feed
    return dict(D=S*Sy*energy, impulse_feedthrough=feed,
                realization_rho=float(max(abs(np.linalg.eigvals(M)))),
                realization_dimension=dim,
                covariance_residual=float(np.linalg.norm(P-M@P@M.T-Q,'fro')))


def high_precision_maps(config,p,mode):
    A,B,C,W,V=map(hp.mm,hp.core.matrices(config));n=A.rows
    P,_=hp.riccati(A,B,C.T*C,mp.eye(1));S=1+(B.T*P*B)[0];K=-(B.T*P*A)/S
    Pi,_=hp.riccati(A.T,C.T,W,V);Sy=(C*Pi*C.T+V)[0];L=Pi*C.T/Sy
    O=mp.matrix([[(C*A**(i+1))[j] for j in range(n)] for i in range(10)])
    T=mp.matrix([[(C*A**(i-j)*B)[0] if j<=i else 0 for j in range(10)] for i in range(10)])
    KH=(-(mp.eye(10)+T.T*T)**-1*T.T*O)[0:1,:] if mode=='standard_H10_primary' else K.copy()
    AH=A+B*KH; delta=KH-K
    E=hp.lyap(A,W+B*B.T);F=None;terms=[]
    for j in range(p):
        Li=E*C.T/(C*E*C.T+V)[0];J=mp.eye(n)-Li*C
        if j==0:F=J
        else:F=J*A*F;terms=[J*A*x for x in terms]
        terms.append(Li-L)
        E=J*E*J.T+Li*V*Li.T;E=A*E*A.T+W
    Sigma=hp.lyap(AH,L*L.T*Sy)
    Dref=S*(delta*Sigma*delta.T)[0]
    eta,_,_,_=hp.extrema(AH,B,KH*F,False)
    kappa,_,_,_=hp.extrema(AH,B,delta,True)
    E2=S*(KH*F*AH*Sigma*AH.T*F.T*KH.T)[0]+S*Sy*sum((KH*x)[0]**2 for x in terms)
    U=(mp.sqrt(Dref)+kappa*mp.sqrt(E2)/(1-eta))**2 if eta<1 else mp.inf
    return dict(AH=AH,B=B,L=L,KH=KH,delta=delta,F=F,terms=terms,S=S,Sy=Sy,Dref=Dref,U=U)


def mp_realization(z,p):
    AH,B,L,KH,delta=[z[k] for k in ('AH','B','L','KH','delta')]
    n=AH.rows;dim=n*p+p-1;f=KH*z['F'];g=[(KH*x)[0] for x in reversed(z['terms'])]
    M=mp.zeros(dim);G=mp.zeros(dim,1);c=mp.zeros(1,dim)
    for i in range(n):
        for j in range(n):
            M[i,j]+=AH[i,j];M[i,n*(p-1)+j]-=B[i]*f[j]
        G[i]=(AH*L)[i]+B[i]*g[0]
    for j in range(n):c[j]+=delta[j];c[n*(p-1)+j]-=f[j]
    for k in range(1,p):
        for i in range(n):M[i,n*p+k-1]+=B[i]*g[k]
        c[n*p+k-1]+=g[k]
        for i in range(n):M[n*k+i,n*(k-1)+i]=1
    if p>1:
        G[n*p]=1
        for k in range(1,p-1):M[n*p+k,n*p+k-1]=1
    feed=(delta*L)[0]+g[0]
    return M,G,c,feed


def impulse_energy(config,p,mode,terms=512):
    z=high_precision_maps(config,p,mode);M,G,c,feed=mp_realization(z,p)
    dim=M.rows
    sparse=[[(j,M[i,j]) for j in range(dim) if M[i,j]!=0] for i in range(dim)]
    crow=[(j,c[j]) for j in range(dim) if c[j]!=0]
    state=list(G);energy=feed*feed
    for t in range(1,terms):
        out=mp.fsum(value*state[j] for j,value in crow)
        energy+=out*out
        state=[mp.fsum(value*state[j] for j,value in row) for row in sparse]
    # At this point state=z_terms; all earlier impulse outputs were included.
    # A floating metric is valid after its residual is rechecked at 80 digits.
    Mn=np.asarray(M.tolist(),float)
    metric=hp.mm(solve_discrete_lyapunov(Mn.T,np.eye(dim)))
    metric=(metric+metric.T)/2
    residual=metric-M.T*metric*M
    residual_lower=min(residual[i,i]-sum(abs(residual[i,j]) for j in range(dim) if j!=i) for i in range(dim))
    # Positive residual plus Schur M implies positive metric. Verify positivity
    # independently by Cholesky rather than relying on that implication alone.
    mp.cholesky(metric)
    if residual_lower<=0:raise ArithmeticError('Lyapunov tail check failed')
    state=mp.matrix(state)
    tail=sum(c[j]**2 for j in range(dim))*(state.T*metric*state)[0]/residual_lower
    scale=z['S']*z['Sy']
    return dict(plant=config['name'],p=p,mode=mode,digits=mp.mp.dps,
                D_prefix=mp.nstr(scale*energy,72),D_tail_upper=mp.nstr(scale*tail,72),
                D_upper=mp.nstr(scale*(energy+tail),72),D=float(scale*energy),
                U_80digit=mp.nstr(z['U'],72),
                U_minus_D_upper=mp.nstr(z['U']-scale*(energy+tail),72),
                upper_bound_check=bool(z['U']>=scale*(energy+tail)),
                Dref=mp.nstr(z['Dref'],72),impulse_terms=terms,
                metric_residual_gershgorin_lower=mp.nstr(residual_lower,30),
                method='positive innovation impulse energy with Lyapunov tail audit',
                exact_input_interpretation='decimal representation of frozen float plant entries')


def main():
    mp.mp.dps=80
    primary=json.loads((ROOT/'experiment/population_results.json').read_text())
    rows=primary['rows'] if isinstance(primary,dict) else primary
    double=[]
    for cert in rows:
        v=innovation_penalty(cert)
        v.update(plant=cert['plant'],p=cert['p'],mode=cert['mode'])
        double.append(v)
    # Existing cases only: three delay families at maximum prescribed p, plus
    # representative coupled finite-H floor and tight-margin cases at that p.
    names=['delay_beneficial','delay_harmful','delay_near_tie','coupled_a0.85_v1','coupled_a0.85_v10']
    selected=[x for x in hp.core.plants() if x['name'] in names]
    high=[]
    for config in selected:
        for mode in ['standard_H10_primary','riccati_corrected_secondary']:
            r=impulse_energy(config,12,mode)
            high.append(r)
            print(r['plant'],mode,'D=',r['D_prefix'],'tail=',r['D_tail_upper'],flush=True)
    out=dict(description=__doc__,double_precision_rows=double,high_precision_rows=high)
    (Path(__file__).parent/'innovation_penalty_audit.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()
