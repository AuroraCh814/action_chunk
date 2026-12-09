"""Independent population validation for Step 12A.

The certificate is rebuilt at 80 decimal digits, without importing the new
implementation. Riccati solutions use fixed-point iteration, the finite-window
map is independently checked by joint Gaussian conditioning, and physical cost
uses the pre-existing newest-first evaluator. Floating validation, not interval
certification; exact inputs are decimal representations of frozen float plants.
"""
from pathlib import Path
import json, sys, hashlib
import numpy as np
import mpmath as mp
from scipy.linalg import solve_discrete_lyapunov

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'baseline/mpc_step11'
if not BASE.exists(): BASE=ROOT.parent/'mpc_step11'
sys.path.insert(0, str(BASE/'experiment'))
sys.path.insert(0, str(BASE/'validation'))
import step11_core as core
import independent_cost as old_ind
mp.mp.dps = 80

def mm(x):
    a=np.asarray(x,dtype=float)
    return mp.matrix([[mp.mpf(repr(float(z))) for z in row] for row in a])

def norm(M): return max(abs(v) for v in M)

def lyap(A,Q):
    n=A.rows; M=mp.zeros(n*n);b=mp.zeros(n*n,1)
    for i in range(n):
        for j in range(n):
            b[i*n+j]=Q[i,j]
            for k in range(n):
                for l in range(n):
                    M[i*n+j,k*n+l]=(1 if (i==k and j==l) else 0)-A[i,k]*A[j,l]
    x=mp.lu_solve(M,b)
    return mp.matrix([[x[i*n+j] for j in range(n)] for i in range(n)])

def riccati(A,B,Q,R):
    P=Q.copy()
    for it in range(20000):
        PN=Q+A.T*P*A-A.T*P*B*(R+B.T*P*B)**-1*B.T*P*A
        if norm(PN-P)<mp.mpf('1e-72'):
            return PN,it+1
        P=PN
    raise RuntimeError('Riccati iteration failed')

def quadroots(a,b,c):
    tol=mp.mpf('1e-65')
    if abs(a)<tol:
        return [] if abs(b)<tol else [-c/b]
    disc=b*b-4*a*c
    if disc<0:return []
    return [(-b-mp.sqrt(disc))/(2*a),(-b+mp.sqrt(disc))/(2*a)]

def extrema(A,B,row,feedthrough):
    # Direct adjugate numerator; no implementation helper imported.
    t=A[0,0]+A[1,1];d=mp.det(A)
    c1=(row*B)[0];c0=(row*(A-t*mp.eye(2))*B)[0]
    den=[(1-d)**2+t*t,-2*t*(1+d),4*d]
    if feedthrough:
        b0=d+c0;b1=c1-t
        num=[(1-b0)**2+b1*b1,2*b1*(1+b0),4*b0]
    else:num=[c1*c1+c0*c0,2*c1*c0,mp.mpf(0)]
    a0,a1,a2=num;b0,b1,b2=den
    roots=quadroots(a2*b1-a1*b2,2*(a2*b0-a0*b2),a1*b0-a0*b1)
    xs=[mp.mpf(-1),mp.mpf(1)]+[x for x in roots if -1<x<1]
    vals=[(a0+a1*x+a2*x*x)/(b0+b1*x+b2*x*x) for x in xs]
    k=max(range(len(vals)),key=lambda j:vals[j])
    return mp.sqrt(max(mp.mpf(0),vals[k])),xs[k],num,den

def batch_estimator(config,p):
    A,B,C,W,V=core.matrices(config);n=len(A)
    # Independent Gaussian drivers [x0, u0..u(p-2), w0..w(p-2), v0..v(p-1)].
    off_u=n;off_w=n+p-1;off_v=off_w+n*(p-1);d=off_v+p
    Q=np.zeros((d,d));Q[:n,:n]=solve_discrete_lyapunov(A,W+B@B.T)
    Q[off_u:off_w,off_u:off_w]=np.eye(p-1)
    for i in range(p-1):Q[off_w+n*i:off_w+n*(i+1),off_w+n*i:off_w+n*(i+1)]=W
    Q[off_v:,off_v:]=np.eye(p)*V.item()
    X=np.zeros((n,d));X[:,:n]=np.eye(n);Z=np.zeros((2*p-1,d))
    for i in range(p):
        Z[i]=C@X;Z[i,off_v+i]+=1
        if i<p-1:
            U=np.zeros((1,d));U[0,off_u+i]=1;Z[p+i]=U
            X=A@X+B@U;X[:,off_w+n*i:off_w+n*(i+1)]+=np.eye(n)
    cov=Z@Q@Z.T
    return np.linalg.solve(cov,(X@Q@Z.T).T).T

def discrepancy_check(config,p,Lp,F,terms,L):
    A,B,C,_,_=core.matrices(config);n=len(A);d=n+p+p-1
    q=np.zeros((n,d));q[:,:n]=np.eye(n);Z=np.zeros((2*p-1,d))
    for i in range(p):
        inn=np.zeros((1,d));inn[0,n+i]=1
        Z[i]=C@q+inn;m=q+L@inn
        if i<p-1:
            u=np.zeros((1,d));u[0,n+p+i]=1;Z[p+i]=u
            q=A@m+B@u
    predicted=np.zeros((n,d));predicted[:,:n]=-F
    for i,T in enumerate(terms):predicted[:,n+i:n+i+1]=T
    return np.max(np.abs(Lp@Z-m-predicted))

def main():
    records=[];refrecords=[];max_batch=0.;max_identity=0.
    for config in core.plants():
        A,B,C,W,V=map(mm,core.matrices(config));n=A.rows
        P,npit=riccati(A,B,C.T*C,mp.eye(1));S=1+(B.T*P*B)[0];K=-(B.T*P*A)/S
        Pi,nfit=riccati(A.T,C.T,W,V);Sy=(C*Pi*C.T+V)[0];L=Pi*C.T/Sy;D=L*L.T*Sy
        Ptrain=lyap(A,W+B*B.T)
        O=mp.matrix([[(C*A**(i+1))[j] for j in range(n)] for i in range(10)])
        T=mp.matrix([[(C*A**(i-j)*B)[0] if j<=i else 0 for j in range(10)] for i in range(10)])
        KH=(-(mp.eye(10)+T.T*T)**-1*T.T*O)[0:1,:]
        B2=S*(K*D*K.T)[0]/2
        for mode,Km in [('standard_H10_primary',KH),('riccati_corrected_secondary',K)]:
            AH=A+B*Km;Sig=lyap(AH,D);Q0=AH*Sig*AH.T;dk=Km-K
            dref=S*(dk*Sig*dk.T)[0];kap,kx,_,_=extrema(AH,B,dk,True)
            E=Ptrain.copy();F=None;terms=[]
            for p in range(1,13):
                Li=E*C.T/(C*E*C.T+V)[0];J=mp.eye(n)-Li*C
                if p==1:F=J
                else:
                    F=J*A*F;terms=[J*A*z for z in terms]
                terms.append(Li-L)
                Ep_prior=S*(Km*F*Q0*F.T*Km.T)[0]
                Ep_gains=S*sum((Km*z*z.T*Km.T)[0]*Sy for z in terms)
                Ep2=Ep_prior+Ep_gains
                eta,ex,_,_=extrema(AH,B,Km*F,False)
                U=(mp.sqrt(max(0,dref))+kap*mp.sqrt(max(0,Ep2))/(1-eta))**2 if eta<1 else mp.inf
                E=J*E*J.T+Li*V*Li.T;E=A*E*A.T+W
                pop=core.population(config,p)
                Fcontroller=pop['F'] if mode=='standard_H10_primary' else pop['Fcorrected']
                physical=old_ind.cost(*core.matrices(config),Fcontroller,p,1)
                penalty=old_ind.direct_penalty(*core.matrices(config),Fcontroller,p,1)
                Lpf=batch_estimator(config,p)
                batcherr=float(np.max(np.abs(Lpf-pop['Lp'])))
                ident=discrepancy_check(config,p,pop['Lp'],np.array(F.tolist(),dtype=float),[np.array(z.tolist(),dtype=float) for z in terms],np.array(L.tolist(),dtype=float))
                max_batch=max(max_batch,batcherr);max_identity=max(max_identity,ident)
                rec=dict(plant=config['name'],mode=mode,p=p,B2=float(B2),Dref=float(dref),eta=float(eta),kappa=float(kap),
                         Eprior=float(Ep_prior),Egain=float(Ep_gains),Etotal=float(Ep2),U=float(U) if mp.isfinite(U) else None,U_over_B2=float(U/B2) if mp.isfinite(U) else None,
                         eta_maximizer=float(ex),kappa_maximizer=float(kx),batch_estimator_error=batcherr,discrepancy_identity_error=float(ident),
                         physical=physical,penalty=penalty,exact_input_interpretation='decimal representation of frozen float plant entries')
                records.append(rec)
            refrecords.append(dict(plant=config['name'],mode=mode,riccati_iterations=[npit,nfit],Dref=mp.nstr(dref,65),B2=mp.nstr(B2,65)))
        print(config['name'],'complete',flush=True)
    out=dict(description=__doc__,digits=80,rows=records,references=refrecords,
             max_batch_estimator_error=max_batch,max_discrepancy_identity_error=max_identity,
             min_U_minus_actual_D=min(r['U']-r['penalty']['D'] for r in records if r['U'] is not None),
             all_certified_controllers_stable=all(r['physical']['stable'] for r in records if r['eta']<1),
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (Path(__file__).parent/'independent_results.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k not in ['rows','references','description']})

if __name__=='__main__':main()
