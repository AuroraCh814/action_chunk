"""Frozen Step17B.1 population study. No Monte Carlo or finite-data fitting."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parent
B = np.array([[0.0], [1.0]])
C = np.array([[1.0, 0.0]])
W = np.eye(2)
V = 1.0
RU = 1.0
H = 10


def scalar(x):
    return float(np.asarray(x).reshape(-1)[0])


def radius(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def stationary(M, Q):
    rho = radius(M)
    if rho >= 1.0:
        return None, rho, None
    S = solve_discrete_lyapunov(M, Q)
    S = (S + S.T) / 2
    residual = np.linalg.norm(S-M@S@M.T-Q)/max(1.0,np.linalg.norm(S))
    if np.min(np.linalg.eigvalsh(S)) < -1e-8 * max(1,np.linalg.norm(S)):
        raise ValueError('nonpositive covariance')
    return S, rho, float(residual)


def predictors(A):
    Sigma = solve_discrete_lyapunov(A,W+B@B.T*RU)
    sy = scalar(C@Sigma@C.T)+V
    XZ = np.column_stack((Sigma@C.T, A@Sigma@C.T, B*RU))
    lag = scalar(C@A@Sigma@C.T)
    yu = scalar(C@B)*RU
    ZZ = np.array([[sy,lag,yu],[lag,sy,0.0],[yu,0.0,RU]])
    L1 = Sigma@C.T/sy
    L3 = np.linalg.solve(ZZ,XZ.T).T
    Obs = np.vstack([C@np.linalg.matrix_power(A,i+1) for i in range(H)])
    Gu = np.zeros((H,H))
    for i in range(H):
        for j in range(i+1):
            Gu[i,j] = scalar(C@np.linalg.matrix_power(A,i-j)@B)
    Gz1, Gz3 = Obs@L1, Obs@L3
    normal = np.eye(H)+Gu.T@Gu
    F1 = -np.linalg.solve(normal,Gu.T@Gz1)
    F3 = -np.linalg.solve(normal,Gu.T@Gz3)
    return F1[:,0], F3, dict(exploration_covariance=Sigma,history_covariance=ZZ,
            state_history_cross_covariance=XZ,Gu=Gu,Gz_current=Gz1,Gz_memory=Gz3,
            F_current=F1,F_memory=F3)


def static_cost(A,k):
    M = A+B*k@C
    Q = W+(B*k)@(B*k).T*V
    S,rho,res = stationary(M,Q)
    j = float('inf') if S is None else (1+k*k)*(scalar(C@S@C.T)+V)
    return j,rho,res,dict(M=M,Q=Q,Sigma=S,k=k)


def chunk_cost(A,f0,f1):
    L1 = A+B*f0@C
    L2 = A@L1+B*f1@C
    sensor_response = A@B*f0+B*f1
    Q2 = W+A@W@A.T+sensor_response@sensor_response.T*V
    S,rho,res = stationary(L2,Q2)
    if S is None:
        return float('inf'),rho,res,dict(L1=L1,L2=L2,Q2=Q2,Sigma=None)
    S1 = L1@S@L1.T+(B*f0)@(B*f0).T*V+W
    start_y = scalar(C@S@C.T)+V
    j0 = (1+f0*f0)*start_y
    j1 = scalar(C@S1@C.T)+V+f1*f1*start_y
    return (j0+j1)/2,rho,res,dict(L1=L1,L2=L2,Q2=Q2,Sigma=S,Sigma_phase1=S1,
                                phase_costs=[j0,j1],f0=f0,f1=f1)


def memory_cost(A,f):
    f = np.asarray(f).reshape(3)
    K = np.array([[f[0],0.0,f[1],f[2]]])
    Cq = np.array([[1.0,0.0,0.0,0.0]])
    M = np.zeros((4,4))
    M[:2,:2] = A
    M[:2,:] += B@K
    M[2,:] = Cq
    M[3,:] = K
    G = np.zeros((4,3))
    G[:2,:2] = np.eye(2)
    G[:2,2:3] = B*f[0]
    G[2,2] = 1
    G[3,2] = f[0]
    Q = G@np.diag([1.,1.,V])@G.T
    S,rho,res = stationary(M,Q)
    j = float('inf') if S is None else scalar(Cq@S@Cq.T+K@S@K.T)+V*(1+f[0]**2)
    return j,rho,res,dict(M=M,Q=Q,G=G,Sigma=S,f=f,K=K)


def finite_static_witness(A,a,e,c,extra):
    T,P = a+e,a*e
    # Entire stable determinant interval is (T-1,1). Optimization is only a
    # search for a feasible witness, never asserted to be the global minimum.
    lo,hi = T-1+1e-10,1-1e-10
    def obj(D):
        return static_cost(A,(P-D)/c)[0]
    opt = minimize_scalar(obj,bounds=(lo,hi),method='bounded',options={'xatol':1e-13})
    candidates = [0.0,(P-float(opt.x))/c,*extra]
    values = [(static_cost(A,k)[0],k) for k in candidates]
    j,k = min(values)
    _,rho,res,info = static_cost(A,k)
    return j,k,rho,res,info,{'success':bool(opt.success),'searched_D':float(opt.x)}


def case(a,e,c,label,index):
    A = np.array([[e,c],[0,a]],dtype=float)
    f,F3,pred = predictors(A)
    jo,ro,reso,do = static_cost(A,float(f[0]))
    jh,rh,resh,dh = static_cost(A,float(f[0]/2))
    jc,rc,resc,dc = chunk_cost(A,float(f[0]),float(f[1]))
    jm,rm,resm,dm = memory_cost(A,F3[0])
    js,ks,rs,ress,ds,opt = finite_static_witness(A,a,e,c,[float(f[0]),float(f[0]/2)])
    T = a+e
    Dstar = brentq(lambda d:d*(1+d)**2-T*T,0.0,1.0,xtol=5e-15)
    floor = c*c/((1-Dstar)**2*(1+Dstar))
    tol = 1e-9*max([1,*[x for x in [jo,jh,jc,jm,js] if np.isfinite(x)]])
    delta,lower,upper = jo-jc,floor-jc,js-jc
    assert floor <= js+tol, 'witness below uniform floor'
    assert rs < 1
    static_sign = ('resistant_by_class_bound' if lower>tol else
                   'removable_by_static_witness' if upper < -tol else 'unresolved')
    row = dict(case=label,index=index,a=a,e=e,c=c,H=H,J_original=jo,J_half=jh,
        J_chunk=jc,J_memory=jm,J_static_witness=js,static_witness_gain=ks,
        static_lower_bound=floor,Delta=delta,Gamma_lower=lower,Gamma_upper=upper,
        Delta_over_c2=delta/c**2,Gamma_lower_over_c2=lower/c**2,Gamma_upper_over_c2=upper/c**2,
        rho_original=ro,rho_half=rh,rho_chunk_block=rc,rho_memory=rm,rho_static_witness=rs,
        original_stable=ro<1,half_stable=rh<1,chunk_stable=rc<1,memory_stable=rm<1,
        static_sign=static_sign,chunk_beats_original=bool(delta>tol),
        fixed_half_removes_preference=bool(delta>tol and jc-jh>tol),
        memory_beats_chunk=bool(jc-jm>tol),tolerance=tol,
        max_lyapunov_residual=max(x for x in [reso,resh,resc,resm,ress] if x is not None))
    matrices=dict(case=label,index=index,A=A,B=B,C=C,W=W,V=V,regression=pred,
                  original=do,half=dh,chunk=dc,memory=dm,static_witness=ds,
                  witness_search=opt,Dstar=Dstar)
    return row,matrices


def jsonable(obj):
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    if isinstance(obj,dict):return {k:jsonable(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [jsonable(x) for x in obj]
    return obj


def main():
    protocol = ROOT/'protocol.json'
    sha=hashlib.sha256(protocol.read_bytes()).hexdigest()
    assert sha=='4c8779ecd72df50ea848bcd87afe26f0d4954654be0c31a8da80b0e776d736de'
    rows,matrices=[],[]
    for c in [3,10,30]:
        for i in range(61):
            row,mat=case(2/3,i/180,c,'primary',i)
            rows.append(row);matrices.append(mat)
    row,mat=case(.5,.5,10,'reference',0)
    rows.append(row);matrices.append(mat)
    expected=[394.277411506,244.500210049,234.522567883,203.724152405]
    actual=[row[k] for k in ['J_original','J_half','J_chunk','J_memory']]
    assert np.allclose(expected,actual,rtol=2e-10,atol=1e-8),(expected,actual)
    with (ROOT/'population_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (ROOT/'population_results.json').write_text(json.dumps(jsonable(rows),indent=2)+'\n')
    (ROOT/'controller_matrices.json').write_text(json.dumps(jsonable(matrices),indent=2)+'\n')
    summaries=[]
    for c in [3,10,30]:
        rr=[r for r in rows if r['case']=='primary' and r['c']==c]
        counts={name:sum(r['static_sign']==name for r in rr) for name in ['resistant_by_class_bound','removable_by_static_witness','unresolved']}
        ranges={name:([min(r['e'] for r in rr if r['static_sign']==name),max(r['e'] for r in rr if r['static_sign']==name)] if counts[name] else None) for name in counts}
        summaries.append(dict(c=c,counts=counts,observed_e_ranges=ranges,
            chunk_beats_original=sum(r['chunk_beats_original'] for r in rr),
            fixed_half_removes_preference=sum(r['fixed_half_removes_preference'] for r in rr),
            memory_beats_chunk=sum(r['memory_beats_chunk'] for r in rr),
            endpoints=[rr[0],rr[-1]]))
    summary=dict(protocol_sha256=sha,n_primary=183,n_reference=1,n_controller_outcomes=736,
        reference=row,by_c=summaries,max_lyapunov_residual=max(r['max_lyapunov_residual'] for r in rows),
        all_four_stable=all(r['original_stable'] and r['half_stable'] and r['chunk_stable'] and r['memory_stable'] for r in rows),
        note='Population numerical evaluation only. Static optimum not claimed: Gamma enclosed by analytic floor and feasible witness. No new training or structural perturbation.')
    (ROOT/'population_summary.json').write_text(json.dumps(jsonable(summary),indent=2)+'\n')
    print(json.dumps(jsonable(summary),indent=2))


if __name__=='__main__':main()
