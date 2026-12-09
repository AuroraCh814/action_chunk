"""Independent audit of frozen data/results; generates no new training trials.

Uses Kronecker covariance solves, explicit current measurement noise states,
phase-dependent chunk transitions, and SVD least squares from raw prefix rows.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.stats import beta

BASE = Path(__file__).resolve().parent
P = json.loads((BASE/'protocol.json').read_text())
D = np.load(BASE/'outputs/results/fits_and_costs.npz')
U = np.load(BASE/'outputs/data/training_inputs.npy', mmap_mode='r')
Y = np.load(BASE/'outputs/data/training_outputs.npy', mmap_mode='r')
A = np.array([[.5, 10.], [0., .5]])
B = np.array([0., 1.])
C = np.array([1., 0.])
H = P['prediction_horizon']


def cov_kron(M, Q):
    rho = float(np.max(np.abs(np.linalg.eigvals(M))))
    if rho >= 1:
        return None, rho
    n = len(M)
    S = np.linalg.solve(np.eye(n*n)-np.kron(M,M), Q.reshape(-1)).reshape(n,n)
    return (S+S.T)/2, rho


def current_cost(f, h):
    f0 = float(f[0])
    y = np.array([1., 0., 1.])
    noise = np.diag([1., 1., 1.])
    if h == 1:
        M = np.zeros((3,3))
        M[:2,:2] = A + np.outer(B*f0, C)
        M[:2,2] = B*f0
        S, rho = cov_kron(M, noise)
        return np.inf if S is None else float((1+f0*f0)*(y@S@y)), rho
    f1 = float(f[1])
    # At even phases the last state is current sensor noise; at odd phases
    # it is the held block-start measured observation.
    T0 = np.zeros((3,3))
    T0[:2,:2] = A + np.outer(B*f0,C)
    T0[:2,2] = B*f0
    T0[2,:] = y
    Q0 = np.diag([1., 1., 0.])
    T1 = np.zeros((3,3))
    T1[:2,:2] = A
    T1[:2,2] = B*f1
    S0, rho = cov_kron(T1@T0, T1@Q0@T1.T+noise)
    if S0 is None:
        return np.inf, rho
    S1 = T0@S0@T0.T + Q0
    j0 = (1+f0*f0)*(y@S0@y)
    j1 = S1[0,0] + 1. + f1*f1*S1[2,2]
    return float((j0+j1)/2), rho


def memory_cost(f):
    f0, f1, f2 = map(float, f)
    # q = [x, previous measured observation, previous applied input,
    #      current independent measurement noise].
    action = np.array([f0, 0., f1, f2, f0])
    output = np.array([1., 0., 0., 0., 1.])
    M = np.zeros((5,5))
    M[:2,:2] = A
    M[:2,:] += B[:,None]*action
    M[2,:] = output
    M[3,:] = action
    S, rho = cov_kron(M, np.diag([1.,1.,0.,0.,1.]))
    if S is None:
        return np.inf, rho
    return float(output@S@output + action@S@action), rho


def summary_max(errors):
    a = np.array(errors)
    return {'max_absolute':float(a[:,0].max()), 'max_relative':float(a[:,1].max())}


def discrepancy(x, y):
    return [float(np.max(np.abs(x-y))),
            float(np.linalg.norm(x-y)/max(1.,np.linalg.norm(y)))]


def main():
    out = {'protocol_sha256':hashlib.sha256((BASE/'protocol.json').read_bytes()).hexdigest()}
    out['protocol_hash_matches_freeze'] = out['protocol_sha256'] == (BASE/'protocol.sha256').read_text().split()[0]
    out['shapes'] = {'inputs':list(U.shape),'outputs':list(Y.shape),
                     **{k:list(D[k].shape) for k in ['costs','G_current','G_memory','F_current','F_memory']}}
    reps = U.shape[0]
    budgets = D['budgets'].tolist()
    assert reps == 200 and budgets == [256,1024,8192,65536]
    assert U.shape == (200,65536) and Y.shape == (200,65537)
    # Recompute every controller and cost, using least squares on the planner
    # objective directly rather than normal equations.
    new_cost = np.empty_like(D['costs'])
    new_rho = np.empty_like(D['rhos'])
    planner_errors = []
    for r in range(reps):
        for bi, N in enumerate(budgets):
            for key, p in [('current',1),('memory',3)]:
                G = D['G_'+key][r,bi]
                Z = np.vstack([G[:,p:],np.eye(H)])
                target = np.vstack([-G[:,:p],np.zeros((H,p))])
                F = np.linalg.lstsq(Z,target,rcond=None)[0]
                planner_errors.append(discrepancy(F,D['F_'+key][r,bi]))
            f = D['F_current'][r,bi,:,0]
            vals = [current_cost(f,1),current_cost(f,2),current_cost(f*.5,1),
                    memory_cost(D['F_memory'][r,bi,0,:])]
            new_cost[r,bi,:] = [x[0] for x in vals]
            new_rho[r,bi,:] = [x[1] for x in vals]
    stable = np.isfinite(new_cost)
    out['cost_evaluations'] = int(new_cost.size)
    out['planner_recomputations'] = len(planner_errors)
    out['planner_errors'] = summary_max(planner_errors)
    out['stability_disagreements'] = int(np.count_nonzero(stable != (D['statuses']=='stable')))
    cdiff = np.abs(new_cost[stable]-D['costs'][stable])
    out['cost_errors'] = {'max_absolute':float(cdiff.max()),
                         'max_relative':float(np.max(cdiff/np.maximum(1.,np.abs(D['costs'][stable]))))}
    out['rho_max_absolute_error'] = float(np.max(np.abs(new_rho-D['rhos'])))
    out['minimum_distance_to_unit_radius'] = float(np.min(np.abs(new_rho-1)))
    out['unstable_counts_by_budget_arm'] = np.sum(~stable,axis=0).tolist()

    # Explicit t indexing, raw data, and SVD solve. These cases were selected
    # deterministically for auditing, without looking at outcome quality.
    selected = [0,1,17,73,199]
    ols_errors = []; ranks = []; index_cases = 0
    for r in selected:
        for bi, N in enumerate(budgets):
            times = np.arange(1,N-H+1)
            targets = Y[r,times[:,None]+np.arange(1,H+1)[None,:]]
            futures = U[r,times[:,None]+np.arange(H)[None,:]]
            for key,p in [('current',1),('memory',3)]:
                history = Y[r,times,None] if p==1 else np.column_stack([Y[r,times],Y[r,times-1],U[r,times-1]])
                X = np.column_stack([history,futures])
                fit,_,rank,_ = np.linalg.lstsq(X,targets,rcond=None)
                ranks.append([r,N,key,int(rank)])
                ols_errors.append(discrepancy(fit.T,D['G_'+key][r,bi]))
                assert X.shape == (N-H,H+p)
                assert np.array_equal(targets[0],Y[r,2:H+2])
                assert np.array_equal(targets[-1],Y[r,N-H+1:N+1])
                assert np.array_equal(futures[-1],U[r,N-H:N])
                index_cases += 1
    out['raw_svd_fit_count'] = len(ols_errors)
    out['audited_replication_indices'] = selected
    out['raw_svd_fit_errors'] = summary_max(ols_errors)
    out['raw_svd_fit_ranks'] = ranks
    out['index_validation_cases'] = index_cases
    out['all_stored_predictor_coefficients_finite'] = bool(np.isfinite(D['G_current']).all() and np.isfinite(D['G_memory']).all())
    # This verifies regeneration of existing trials only, not new trials.
    S,_ = cov_kron(A,np.eye(2)+np.outer(B,B))
    max_u = 0.; max_y = 0.; regeneration_count = 0
    for r in range(reps):
        rng = np.random.default_rng(np.random.SeedSequence([P['training']['master_seed'],r]))
        initial = rng.multivariate_normal(np.zeros(2),S)
        u = rng.standard_normal(65536)
        max_u = max(max_u,float(np.max(np.abs(u-U[r]))))
        if r not in selected:
            continue
        w0 = rng.standard_normal(65536); w1 = rng.standard_normal(65536)
        v = rng.standard_normal(65537)
        x = initial.copy()
        max_y = max(max_y,abs(x[0]+v[0]-Y[r,0]))
        for t in range(65536):
            # Scalar physical recurrences, independent of scipy.signal.lfilter.
            x = np.array([.5*x[0]+10*x[1]+w0[t], .5*x[1]+u[t]+w1[t]])
            max_y = max(max_y,abs(x[0]+v[t+1]-Y[r,t+1]))
        regeneration_count += 1
    out['all_input_trajectories_regenerated'] = reps
    out['input_regeneration_max_absolute_error'] = max_u
    out['full_output_trajectories_regenerated'] = regeneration_count
    out['output_regeneration_max_absolute_error'] = float(max_y)
    out['raw_data_all_finite'] = bool(np.isfinite(U).all() and np.isfinite(Y).all())
    # Recompute primary counts and adjusted intervals from independently
    # evaluated costs, retaining all original datasets in the denominator.
    e1 = stable[:,:,1] & (new_cost[:,:,1]<237.5)
    e2 = stable[:,:,1] & stable[:,:,3] & (new_cost[:,:,3]<new_cost[:,:,1])
    tail = .05/16
    out['primary_events'] = []
    for bi,N in enumerate(budgets):
        row = {'N':N}
        for name,events in [('separation',e1),('repair',e2)]:
            k = int(events[:,bi].sum())
            lo = 0. if k==0 else float(beta.ppf(tail,k,reps-k+1))
            hi = 1. if k==reps else float(beta.ppf(1-tail,k+1,reps-k))
            row[name] = {'successes':k,'total':reps,'simultaneous_interval':[lo,hi]}
        out['primary_events'].append(row)
    # Stronger static floor should apply to every stable current h1/half fit.
    out['stable_static_below_floor_count'] = sum(int(np.count_nonzero(stable[:,:,j] & (new_cost[:,:,j]<237.5))) for j in [0,2])
    out['passed'] = bool(out['protocol_hash_matches_freeze'] and out['stability_disagreements']==0
                         and out['cost_errors']['max_relative']<1e-9
                         and out['planner_errors']['max_relative']<1e-9
                         and out['raw_svd_fit_errors']['max_relative']<1e-9
                         and max_u==0 and max_y<1e-10
                         and out['stable_static_below_floor_count']==0)
    (BASE/'outputs/results/independent_run_audit.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k!='raw_svd_fit_ranks'},indent=2))


if __name__=='__main__':
    main()
