"""80-decimal cross-check using Riccati iteration and Lyapunov doubling.

Independent of SciPy's Riccati and Lyapunov solvers. Numerical, not an
outward-rounded interval certificate. Run after step5_mechanism.py.
"""
import json
from pathlib import Path
import mpmath as mp

HERE=Path(__file__).resolve().parent
mp.mp.dps=80
TOL=mp.mpf('1e-68')


def mx(a):return max(abs(x) for x in a)


def tr(a):return sum(a[i,i] for i in range(a.rows))


def matrix(a):return mp.matrix([[mp.mpf(str(x)) for x in row] for row in a])


def lyap(A,Q):
    P=Q.copy(); M=A.copy()
    for _ in range(100):
        add=M*P*M.T; P=P+add; M=M*M
        if mx(add)<TOL*max(1,mx(P)):
            assert mx(P-A*P*A.T-Q)<mp.mpf('1e-60')*max(1,mx(P))
            return P
    raise RuntimeError('Lyapunov doubling did not converge')


def dare(A,B,Q,R):
    P=mp.zeros(A.rows)
    for _ in range(2000):
        K=-(R+B.T*P*B)**-1*B.T*P*A
        nxt=Q+A.T*P*A+A.T*P*B*K
        if mx(nxt-P)<TOL*max(1,mx(nxt)):return nxt
        P=nxt
    raise RuntimeError('Riccati iteration did not converge')


def stack(rows):
    out=mp.zeros(sum(x.rows for x in rows),rows[0].cols);i=0
    for x in rows:out[i:i+x.rows,:]=x;i+=x.rows
    return out


def plans(A,B,C,H,P,corrected):
    Q=C.T*C; value=P.copy() if corrected else Q.copy(); local=[]
    for _ in range(H):
        K=-(mp.eye(B.cols)+B.T*value*B)**-1*B.T*value*A
        local.append(K);value=Q+A.T*value*A+A.T*value*B*K
    Phi=mp.eye(A.rows); gains=[]
    for K in local[::-1]:gains.append(K*Phi);Phi=(A+B*K)*Phi
    return gains


def finite_estimator(A,B,C,W,V,p):
    n,m,d=A.rows,B.cols,C.rows;q=p*d+(p-1)*m
    E=lyap(A,B*B.T+W);L=mp.zeros(n,q)
    for i in range(p):
        gain=E*C.T*(C*E*C.T+V)**-1;J=mp.eye(n)-gain*C
        L=J*L;L[:,i*d:(i+1)*d]=L[:,i*d:(i+1)*d]+gain
        E=J*E*J.T+gain*V*gain.T
        if i<p-1:
            L=A*L;L[:,p*d+i*m:p*d+(i+1)*m]=L[:,p*d+i*m:p*d+(i+1)*m]+B
            E=A*E*A.T+W
    return L


def cost(A,B,C,W,V,gains,h,L,p=None,kf_gain=None):
    n,m,d=A.rows,B.cols,C.rows
    if p is None:
        size=2*n;aa=mp.zeros(size);bb=mp.zeros(size,m)
        gw=mp.zeros(size,n);gv=mp.zeros(size,d);Z=mp.zeros(n,size)
        aa[:n,:n]=A;aa[n:,:n]=kf_gain*C*A;aa[n:,n:]=(mp.eye(n)-kf_gain*C)*A
        bb[:n,:]=B;bb[n:,:]=B;gw[:n,:]=mp.eye(n);gw[n:,:]=kf_gain*C;gv[n:,:]=kf_gain
        Z[:,n:]=mp.eye(n)
    else:
        size=n+p*d+(p-1)*m;aa=mp.zeros(size);bb=mp.zeros(size,m)
        gw=mp.zeros(size,n);gv=mp.zeros(size,d);Z=mp.zeros(n,size)
        aa[:n,:n]=A;bb[:n,:]=B;gw[:n,:]=mp.eye(n)
        for i in range(p-1):aa[n+i*d:n+(i+1)*d,n+(i+1)*d:n+(i+2)*d]=mp.eye(d)
        last=n+(p-1)*d
        aa[last:last+d,:n]=C*A;bb[last:last+d,:]=C*B;gw[last:last+d,:]=C;gv[last:last+d,:]=mp.eye(d)
        ustart=n+p*d
        for i in range(p-2):aa[ustart+i*m:ustart+(i+1)*m,ustart+(i+1)*m:ustart+(i+2)*m]=mp.eye(m)
        if p>1:bb[size-m:size,:]=mp.eye(m)
        Z[:,n:]=L
    X=mp.zeros(n,size);X[:,:n]=mp.eye(n)
    Xi=gw*W*gw.T+gv*V*gv.T;M=mp.eye(size);Omega=mp.zeros(size);phases=[]
    for j in range(h):
        U=gains[j]*Z;phases.append((M.copy(),Omega.copy(),U))
        M,Omega=aa*M+bb*U,aa*Omega*aa.T+Xi
    Sigma=lyap(M,Omega);total=mp.mpf(0)
    for Mj,Oj,U in phases:
        total+=tr(C*X*(Mj*Sigma*Mj.T+Oj)*X.T*C.T)+tr(U*Sigma*U.T)+tr(V)
    return total/h


def main():
    data=json.loads((HERE/'step5_results.json').read_text());rows=[];maxdiff=0.
    for config in data['config']:
        A,B,C,W,V=[matrix(config[k]) for k in ['A','B','C','W','V']];H=config['H']
        P=dare(A,B,C.T*C,mp.eye(B.cols));prior=dare(A.T,C.T,W,V)
        Kgain=prior*C.T*(C*prior*C.T+V)**-1
        for planner in ['finite','riccati']:
            gains=plans(A,B,C,H,P,planner=='riccati')
            for p in [1,2,4,None]:
                L=None if p is None else finite_estimator(A,B,C,W,V,p)
                for h in range(1,H+1):
                    J=cost(A,B,C,W,V,gains,h,L,p,Kgain)
                    ref=next(r for r in data['rows'] if r['case']==config['case'] and r['planner']==planner and r['p']==p and r['h']==h)
                    diff=abs(float(J)-ref['J'])/max(1.,abs(float(J)));maxdiff=max(maxdiff,diff)
                    rows.append(dict(case=config['case'],planner=planner,p=p,h=h,J_80digit=mp.nstr(J,70),relative_float_difference=diff))
    assert maxdiff<1e-9,maxdiff
    report=dict(decimal_precision=80,iteration_relative_tolerance=str(TOL),controllers=len(rows),
                max_relative_float_difference=maxdiff,interval_certificate=False,
                method='Riccati fixed-point iteration; backward dynamic programming; Lyapunov doubling.',rows=rows)
    (HERE/'step5_high_precision.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))


if __name__=='__main__':main()
