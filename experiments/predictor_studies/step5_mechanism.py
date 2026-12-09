"""Step 5: estimation/planning interventions and an LQG cost decomposition.

Run python step5_mechanism.py. All experiments are population experiments.
The observer runs at every physical step, even while actions are held.
The original Step 1--4B files are imported without modification.
"""
from pathlib import Path
import sys
import json
import csv
import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

HERE = Path(__file__).resolve().parent
for folder in ['mpc_step4b', 'mpc_step4a', 'mpc_step3', 'mpc_step2']:
    if (HERE.parent / folder).exists():
        sys.path.insert(0, str(HERE.parent / folder))
from population_history import population_predictor, prediction_maps
from history_cost import augment, stationary_cost


def sym(X):
    return (X + X.T) / 2


def rho(X):
    return float(max(abs(np.linalg.eigvals(X))))


def oracle(A, B, C, W, V):
    n, m = B.shape
    Q = C.T @ C
    P = solve_discrete_are(A, B, Q, np.eye(m))
    S = np.eye(m) + B.T @ P @ B
    K = -np.linalg.solve(S, B.T @ P @ A)
    Z = solve_discrete_are(A.T, C.T, W, V)
    Sy = C @ Z @ C.T + V
    L = np.linalg.solve(Sy, C @ Z).T
    E = sym((np.eye(n) - L @ C) @ Z)
    D = sym(L @ Sy @ L.T)
    J = float(np.trace(P @ W) + np.trace(K.T @ S @ K @ E) + np.trace(V))
    return dict(P=P, S=S, K=K, Z=Z, L=L, E=E, D=D, J=J,
                control_rho=rho(A+B@K), filter_rho=rho((np.eye(n)-L@C)@A))


def plan_gain(A, B, C, H, o, planner):
    if planner == 'finite':
        return prediction_maps(A, B, C, H)[2]
    if planner != 'riccati':
        raise ValueError(planner)
    Ac = A + B @ o['K']
    return np.vstack([o['K'] @ np.linalg.matrix_power(Ac, j) for j in range(H)])


def tracking_model(A, B, C, o, p=None, Lp=None):
    """Post-observation state: [x; optional history; full-history KF estimate]."""
    n, m, d = A.shape[0], B.shape[1], C.shape[0]
    if p is None:
        aa, bb, gw, gv = A, B, np.eye(n), np.zeros((n,d))
        base_size = n
    else:
        base = augment(A, B, C, p)
        aa, bb, gw, gv = [base[k] for k in ['A','B','Gw','Gv']]
        base_size = base['size']
    size = base_size+n
    M = np.zeros((size,size)); U = np.zeros((size,m))
    Gw = np.zeros((size,n)); Gv = np.zeros((size,d))
    M[:base_size,:base_size] = aa
    M[base_size:,:n] = o['L'] @ C @ A
    M[base_size:,base_size:] = (np.eye(n)-o['L']@C) @ A
    U[:base_size] = bb; U[base_size:] = B
    Gw[:base_size] = gw; Gw[base_size:] = o['L'] @ C
    Gv[:base_size] = gv; Gv[base_size:] = o['L']
    X = np.zeros((n,size)); X[:,:n] = np.eye(n)
    T = np.zeros((n,size)); T[:,base_size:] = np.eye(n)
    Z = T.copy()
    if p is not None:
        Z = np.zeros((n,size)); Z[:,n:base_size] = Lp
    return dict(A=M, B=U, Gw=Gw, Gv=Gv, X=X, T=T, Z=Z)


def evaluate(A, B, C, W, V, plan, o, h, p=None, Lp=None):
    model = tracking_model(A, B, C, o, p, Lp)
    M0, U, X, T, Z = [model[k] for k in ['A','B','X','T','Z']]
    Xi = model['Gw']@W@model['Gw'].T + model['Gv']@V@model['Gv'].T
    m, n = B.shape[1], A.shape[0]
    M = np.eye(M0.shape[0]); Om = np.zeros_like(M); phases=[]
    for j in range(h):
        Kj = plan[j*m:(j+1)*m]
        Fj = Kj @ Z
        phases.append((M.copy(), Om.copy(), Fj))
        M, Om = M0@M+U@Fj, M0@Om@M0.T+Xi
    rr = rho(M)
    if rr >= 1:
        return dict(stable=False, rho=rr, J=None, Jstar=o['J'])
    Sigma = sym(solve_discrete_lyapunov(M, Om))
    costs=[]; regrets=[]; phase_error=[]
    decision=planning=estimation=cross=missed=0.
    Ap=np.eye(n); Phi=np.eye(n); G=np.zeros((n,n))
    for j,(Mj,Oj,Fj) in enumerate(phases):
        Sj = Mj@Sigma@Mj.T + Oj
        cost = np.trace(C@X@Sj@X.T@C.T) + np.trace(Fj@Sigma@Fj.T) + np.trace(V)
        costs.append(float(cost))
        Dj = Fj-o['K']@T@Mj
        regrets.append(float(np.trace(o['S']@(Dj@Sigma@Dj.T+o['K']@T@Oj@T.T@o['K'].T))))
        Kj = plan[j*m:(j+1)*m]
        Pj = (Kj-o['K']@Phi)@Z
        Ej = o['K']@Ap@(Z-T)
        decision += np.trace(o['S']@(Pj+Ej)@Sigma@(Pj+Ej).T)/h
        planning += np.trace(o['S']@Pj@Sigma@Pj.T)/h
        estimation += np.trace(o['S']@Ej@Sigma@Ej.T)/h
        cross += 2*np.trace(o['S']@Pj@Sigma@Ej.T)/h
        missed += np.trace(o['S']@o['K']@G@o['K'].T)/h
        phase_error.append(float(np.trace((X-T)@Sj@(X-T).T)))
        Phi=A@Phi+B@Kj; Ap=A@Ap; G=A@G@A.T+o['D']
    cost=float(np.mean(costs))
    Err=X-T
    return dict(stable=True,rho=rr,J=cost,Jstar=o['J'],gap=cost-o['J'],
                decision=float(decision),missed=float(missed),planning=float(planning),
                estimation=float(estimation),cross=float(cross),
                performance_identity_error=abs(cost-o['J']-np.mean(regrets)),
                decomposition_error=abs(cost-o['J']-decision-missed),
                lyapunov_relative_residual=float(np.linalg.norm(Sigma-M@Sigma@M.T-Om)/max(1.,np.linalg.norm(Sigma))),
                kf_error_relative_residual=float(np.linalg.norm(Err@Sigma@Err.T-o['E'])/max(1.,np.linalg.norm(o['E']))),
                orthogonality_residual=float(np.linalg.norm(Err@Sigma@Z.T)/max(1.,np.linalg.norm(Sigma))),
                deployed_estimation_mse=float(np.trace((X-Z)@Sigma@(X-Z).T)),
                estimator_mismatch_mse=float(np.trace((Z-T)@Sigma@(Z-T).T)),
                state_error_cross_norm=float(np.linalg.norm(X@Sigma@(X-Z).T)),
                phase_costs=costs, phase_kf_error_mse=phase_error,
                _Sigma=Sigma,_model=model,_M=M,_Om=Om)


def public(row):
    return {k:v for k,v in row.items() if not k.startswith('_')}


def run_case(A,B,C,W,V,H=10,ps=(1,2,4),case='certified'):
    o=oracle(A,B,C,W,V); rows=[]
    for planner in ['finite','riccati']:
        plan=plan_gain(A,B,C,H,o,planner)
        for p in [*ps,None]:
            g=None if p is None else population_predictor(A,B,C,np.eye(B.shape[1]),W,V,p,H)
            for h in range(1,H+1):
                row=evaluate(A,B,C,W,V,plan,o,h,p,None if g is None else g['L'])
                row.update(case=case,planner=planner,estimator='kf' if p is None else 'finite',p=p,h=h,H=H)
                if g is not None: row['training_estimation_mse']=float(np.trace(g['E']))
                rows.append(public(row))
    return rows,o


def summarize(rows):
    output=[]
    keys=sorted(set((r['case'],r['planner'],r['estimator'],str(r['p'])) for r in rows))
    for case,planner,estimator,pstr in keys:
        group=[r for r in rows if (r['case'],r['planner'],r['estimator'],str(r['p']))==(case,planner,estimator,pstr)]
        stable=[r for r in group if r['stable']]
        best=min(stable,key=lambda r:r['J']) if stable else None
        row=dict(case=case,planner=planner,estimator=estimator,p=group[0]['p'],
                 stable_count=len(stable),best_h=None if best is None else best['h'])
        for h in [1,2,3]:
            a=next(r for r in group if r['h']==h)
            row[f'J{h}']=a['J']; row[f'rho{h}']=a['rho']
        row['delta2']=None if row['J1'] is None or row['J2'] is None else row['J2']-row['J1']
        output.append(row)
    return output


def main():
    C=np.array([[1.,0.]])
    configs=[('certified',np.array([[.5,1.],[0.,.75]]),np.array([[.25],[1.]])),
             ('pilot_population',np.array([[.75,1.],[0.,.75]]),np.array([[0.],[1.]]))]
    rows=[]; configs_out=[]
    for name,A,B in configs:
        rr,o=run_case(A,B,C,np.eye(2),np.eye(1),case=name)
        rows+=rr
        configs_out.append(dict(case=name,A=A.tolist(),B=B.tolist(),C=C.tolist(),H=10,W=np.eye(2).tolist(),V=[[1.]],
                                oracle={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in o.items()}))
    # Fixed in advance: this is a matched-noise, retrained-population family,
    # not a sweep with a frozen predictor and not a finite-data experiment.
    grid=[]
    for a in [.3,.5,.75,.9]:
        for v in [.1,.3,1.,3.,10.]:
            A=np.array([[.5,1.],[0.,a]]); B=np.array([[.25],[1.]])
            rr,_=run_case(A,B,C,np.eye(2),np.array([[v]]),case=f'grid_a{a}_v{v}')
            for r in rr: r.update(hidden_persistence=a,measurement_variance=v)
            grid+=rr
    allrows=rows+grid
    stable=[r for r in allrows if r['stable']]
    errors={k:max(r[k]/max(1.,r['J']) for r in stable) for k in ['decomposition_error','performance_identity_error']}
    errors.update({k:max(r[k] for r in stable) for k in ['lyapunov_relative_residual','kf_error_relative_residual','orthogonality_residual']})
    assert max(errors.values())<1e-9,errors
    assert all(r['gap']>-1e-8 for r in stable)
    for r in stable:
        if r['planner']=='riccati' and r['estimator']=='kf':
            assert r['decision']<1e-20
    report=dict(scope='Population diagnosis; no finite-data rerun or universal family theorem.',
                config=configs_out,grid_config=dict(hidden_persistence=[.3,.5,.75,.9],measurement_variance=[.1,.3,1.,3.,10.],
                    H=10,p=[1,2,4],h=list(range(1,11)),training_inputs='iid covariance I',training_and_evaluation_noises='matched; refit each grid point'),
                rows=rows,grid=grid,summary=summarize(rows),grid_summary=summarize(grid),
                validation=dict(total_controllers=len(allrows),stable=len(stable),unstable=len(allrows)-len(stable),max_errors=errors))
    (HERE/'step5_results.json').write_text(json.dumps(report,indent=2))
    fields=['case','planner','estimator','p','h','stable','rho','J','Jstar','decision','missed','planning','estimation','cross','deployed_estimation_mse','estimator_mismatch_mse']
    with (HERE/'step5_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(allrows)
    print(json.dumps(dict(summary=report['summary'],validation=report['validation']),indent=2))


if __name__=='__main__':
    main()
