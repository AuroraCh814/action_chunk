"""Evaluate every execution length h=1,...,10 for the same fitted H=10 predictors.

Exact stationary phase averages and fresh matched physical rollouts.
True system quantities are evaluation/oracle information, never refitting.
"""
from pathlib import Path
import csv
import hashlib
import json
import platform
import time
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parent/'inputs'
OUTPUT = ROOT/'generated'
NAMES = [f'h{h}' for h in range(1, 11)]+['half', 'oracle', 'history']


def interval(values):
    values = np.asarray(values)
    m = values.mean(axis=0)
    h = student_t.ppf(.975, len(values)-1)*values.std(axis=0, ddof=1)/np.sqrt(len(values))
    return m, m-h, m+h


def stats(v, stable=None):
    v = np.asarray(v)
    valid = np.isfinite(v) if stable is None else np.asarray(stable) & np.isfinite(v)
    out = {'n': len(v), 'stable_count': int(valid.sum()), 'all_stable': bool(valid.all())}
    if valid.all():
        m, lo, hi = interval(v)
        out.update(mean=float(m), ci_low=float(lo), ci_high=float(hi), ci_halfwidth=float((hi-lo)/2))
    else:
        out.update(mean=None, ci_low=None, ci_high=None, ci_halfwidth=None)
    return out


def evaluate_prefix(A, B, F, h, T):
    """Two dimensional block dynamics with common planning measurement noise."""
    n = len(F)
    L = np.tile(np.eye(2), (n, 1, 1))
    D = np.zeros((n, 2))
    N = np.zeros((2, 2))
    weights = []
    constants = []
    C = np.array([1., 0.])
    for j in range(h):
        f = F[:, j]
        row = L[:, 0, :]
        weights.append(row[:, :, None]*row[:, None, :]+f[:, None, None]**2*np.outer(C, C))
        constants.append(N[0, 0]+D[:, 0]**2+1.+f*f)
        L = A[None]@L+B[None, :, None]*f[:, None, None]*C[None, None, :]
        D = (A[None]@D[:, :, None]).squeeze(-1)+B[None]*f[:, None]
        N = A@N@A.T+np.eye(2)
    Q = N[None]+D[:, :, None]*D[:, None, :]
    rho = np.max(np.abs(np.linalg.eigvals(L)), axis=1)
    stable = (rho < 1.) & (np.abs(rho-1.) > 1e-10)
    S = np.full((n, 2, 2), np.nan)
    J = np.full(n, np.inf)
    phases = np.full((n, h), np.nan)
    res = np.full(n, np.nan)
    for i in np.flatnonzero(stable):
        S[i] = solve_discrete_lyapunov(L[i], Q[i])
        S[i] = (S[i]+S[i].T)/2
        res[i] = np.linalg.norm(S[i]-L[i]@S[i]@L[i].T-Q[i])/max(1., np.linalg.norm(S[i]))
        assert np.linalg.eigvalsh(S[i]).min() > -1e-9
    w = np.stack(weights, axis=1)
    k = np.stack(constants, axis=1)
    phases[stable] = np.einsum('nhij,nji->nh', w[stable], S[stable])+k[stable]
    J[stable] = phases[stable].mean(axis=1)
    # Exact finite-time expectation for zero initialization, complete cycles.
    assert T % h == 0
    Sf = np.zeros((n, 2, 2))
    tot = np.zeros(n)
    ws = w.sum(axis=1)
    ks = k.sum(axis=1)
    with np.errstate(over='ignore', invalid='ignore'):
        for cycle in range(T//h):
            tot += np.einsum('nij,nji->n', ws, Sf)+ks
            Sf = L@Sf@L.swapaxes(-1, -2)+Q
    return dict(J=J, rho=rho, stable=stable, phase_costs=phases, finite_mean=tot/T,
                cycle_matrix=L, cycle_noise=Q, stationary_covariance=S, residual=res)


def evaluate_history(A, B, f, T):
    n = len(f)
    K = np.column_stack([f[:, 0], np.zeros(n), f[:, 1], f[:, 2]])
    M = np.zeros((n, 4, 4))
    M[:, :2, :2] = A
    M[:, :2, :] += B[None, :, None]*K[:, None, :]
    M[:, 2, 0] = 1
    M[:, 3] = K
    G = np.zeros((n, 4, 3))
    G[:, :2, :2] = np.eye(2)
    G[:, :2, 2] = B[None]*f[:, 0, None]
    G[:, 2, 2] = 1
    G[:, 3, 2] = f[:, 0]
    Q = G@G.swapaxes(-1, -2)
    rho = np.max(np.abs(np.linalg.eigvals(M)), axis=1)
    stable = (rho < 1) & (abs(rho-1) > 1e-10)
    R = K[:, :, None]*K[:, None, :]
    R[:, 0, 0] += 1
    d = 1+f[:, 0]**2
    J = np.full(n, np.inf)
    for i in np.flatnonzero(stable):
        S = solve_discrete_lyapunov(M[i], Q[i])
        J[i] = np.trace(R[i]@S)+d[i]
    S = np.zeros((n, 4, 4))
    tot = np.zeros(n)
    for t in range(T):
        tot += np.einsum('nij,nji->n', R, S)+d
        S = M@S@M.swapaxes(-1, -2)+Q
    return J, rho, stable, tot/T


def fresh_rollouts(case, e, F, Fm, kstar, P):
    n = len(F)
    r = P['fresh_rollouts']['rollouts_per_fit']
    T = P['fresh_rollouts']['physical_steps']
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([P['fresh_rollouts']['seed_base'], case])))
    x = np.zeros((n, r, 13, 2))
    held = np.zeros((n, r, 10))
    yp = np.zeros((n, r))
    up = np.zeros((n, r))
    tot = np.zeros((n, r, 13))
    example = np.empty((T, 13, 4))
    snap = []
    max_stage = np.zeros(13)
    for t in range(T):
        noise = rng.standard_normal((n, r, 3))
        y = x[:, :, :, 0]+noise[:, :, 2, None]
        u = np.empty_like(y)
        for col, h in enumerate(range(1, 11)):
            phase = t % h
            if phase == 0:
                held[:, :, col] = y[:, :, col]
            u[:, :, col] = F[:, phase, None]*held[:, :, col]
        u[:, :, 10] = .5*F[:, 0, None]*y[:, :, 10]
        u[:, :, 11] = kstar*y[:, :, 11]
        u[:, :, 12] = Fm[:, 0, None]*y[:, :, 12]+Fm[:, 1, None]*yp+Fm[:, 2, None]*up
        cost = y*y+u*u
        tot += cost
        max_stage = np.maximum(max_stage, np.nanmax(cost, axis=(0, 1)))
        example[t, :, :2] = x[0, 0]
        example[t, :, 2] = y[0, 0]
        example[t, :, 3] = u[0, 0]
        yp = y[:, :, 12].copy()
        up = u[:, :, 12].copy()
        old0 = x[:, :, :, 0].copy()
        old1 = x[:, :, :, 1].copy()
        x[:, :, :, 0] = e*old0+10*old1+u+noise[:, :, 0, None]
        x[:, :, :, 1] = (2/3)*old1+u+noise[:, :, 1, None]
        if (t+1) % 60 == 0:
            snap.append(tot.mean(axis=1)/(t+1))
        if (t+1) % 630 == 0:
            print(f'case {case}, physicalstep {t+1}/{T}', flush=True)
    return tot/T, example, np.stack(snap, axis=-1), max_stage


def main():
    (OUTPUT/'data').mkdir(parents=True, exist_ok=True)
    start = time.time()
    P = json.loads((ROOT/'protocol.json').read_text())
    T = P['fresh_rollouts']['physical_steps']
    fits = np.load(INPUT/'selected_fits.npz')
    pop = json.loads((INPUT/'population_results.json').read_text())
    archived = json.loads((INPUT/'archived_controller_results.json').read_text())
    assert hashlib.sha256((INPUT/'selected_fits.npz').read_bytes()
                          ).hexdigest() == P['input_hashes']['selected_fits.npz']
    cases = []
    csvrows = []
    h1h2error = 0.
    for ci, case in enumerate(P['cases']):
        e = case['e']
        pi = case['plant_index']
        idx = fits['plant_index'] == pi
        assert np.array_equal(fits['replicate_index'][idx], np.arange(200))
        F = fits['F_current'][idx, :, 0]
        Fm = fits['F_memory'][idx, 0, :]
        for kind, d in [('current', 1), ('memory', 3)]:
            for G, expected in zip(fits['G_'+kind][idx], fits['F_'+kind][idx]):
                actual = -np.linalg.solve(np.eye(10)+G[:, d:].T@G[:, d:], G[:, d:].T@G[:, :d])
                assert np.max(abs(actual-expected)) < 1e-12
        A = np.array([[e, 10.], [0, 2/3]])
        B = np.ones(2)
        prow = next(x for x in pop if x['e'] == e and x['beta'] == 1.)
        oracle = prow['static_witness_gain']
        exact = [evaluate_prefix(A, B, F, h, T) for h in range(1, 11)]
        half = evaluate_prefix(A, B, (F[:, 0]/2)[:, None], 1, T)
        static = evaluate_prefix(A, B, np.full((200, 1), oracle), 1, T)
        hj, hr, hs, hfinite = evaluate_history(A, B, Fm, T)
        J = np.column_stack([z['J'] for z in exact]+[half['J'], static['J'], hj])
        rho = np.column_stack([z['rho'] for z in exact]+[half['rho'], static['rho'], hr])
        stable = np.column_stack([z['stable'] for z in exact]+[half['stable'], static['stable'], hs])
        finite = np.column_stack([z['finite_mean'] for z in exact] +
                                 [half['finite_mean'], static['finite_mean'], hfinite])
        rows = sorted([x for x in archived if x['plant_index'] ==
                      pi and x['N'] == 65536], key=lambda r: r['replicate'])
        ref = np.array([[r['J_original'], r['J_chunk'], r['J_half'], r['J_memory']] for r in rows])
        h1h2error = max(h1h2error, float(np.max(abs(J[:, [0, 1, 10, 12]]-ref))))
        assert h1h2error < 1e-8
        assert np.max(abs(J[:, 11]-prow['J_static_upper'])) < 1e-8
        print(f'case {ci}, exact stationary costs done, stable {stable.sum()}/{stable.size}', flush=True)
        trial, example, snap, maxstage = fresh_rollouts(ci, e, F, Fm, oracle, P)
        cluster = trial.mean(axis=1)
        phase = np.full((200, 10, 10), np.nan)
        for j, z in enumerate(exact):
            phase[:, j, :j+1] = z['phase_costs']
        np.savez_compressed(OUTPUT/'data'/f'case{ci}.npz', stationary_cost=J, stable=stable, cycle_rho=rho,
                            finite_expected_cost=finite, rollout_cluster_mean=cluster, rollout_final_trial_cost=trial,
                            example_state_output_action=example, rollout_running_samples=snap, running_sample_times=np.arange(
                                60, T+1, 60),
                            phase_costs=phase, cycle_matrices=np.stack(
                                [z['cycle_matrix'] for z in exact], axis=1),
                            cycle_noises=np.stack([z['cycle_noise'] for z in exact], axis=1),
                            names=np.array(NAMES), fit_replicate=fits['replicate_index'][idx], oracle_gain=oracle)
        out = {'case': ci, 'e': e, 'plant_index': pi, 'n': 200, 'oracle_gain': oracle, 'horizons': [],
               'benchmarks': {}, 'calibration_table': [], 'monte_carlo_validation': []}
        for j, name in enumerate(NAMES):
            v = stats(J[:, j], stable[:, j])
            v.update(name=name)
            gap = stats(J[:, j]-J[:, 1], stable[:, j] & stable[:, 1])
            v['difference_from_chunk'] = gap
            v['rollout_cost'] = stats(cluster[:, j])
            v['exact_finite_mean'] = float(finite[:, j].mean())
            er = cluster[:, j]-finite[:, j]
            m, lo, hi = interval(er)
            se = er.std(ddof=1)/np.sqrt(200)
            zscore = float(m/se) if se > 0 else 0.
            out['monte_carlo_validation'].append({'name': name, 'error_mean': float(
                m), 'ci_low': float(lo), 'ci_high': float(hi), 'z_score': zscore})
            if j < 10:
                v.update(h=j+1, original_minus_h=stats(J[:, 0]-J[:, j], stable[:, 0] & stable[:, j]),
                         oracle_minus_h=stats(J[:, 11]-J[:, j], stable[:, 11] & stable[:, j]),
                         sample_count_below_original=int(
                             np.sum(stable[:, j] & stable[:, 0] & (J[:, j] < J[:, 0]))),
                         sample_count_below_oracle=int(np.sum(stable[:, j] & (J[:, j] < prow['J_static_lower']))))
                out['horizons'].append(v)
            else:
                out['benchmarks'][name] = v
            if j in [0, 1, 10, 11, 12]:
                out['calibration_table'].append(v)
            for rep in range(200):
                csvrows.append({'case': ci, 'e': e, 'replicate': rep, 'controller': name, 'stable': bool(
                    stable[rep, j]), 'cycle_rho': rho[rep, j], 'stationary_cost': J[rep, j], 'finite_expected_cost': finite[rep, j], 'rollout_mean': cluster[rep, j], 'difference_from_chunk': J[rep, j]-J[rep, 1]})
        out['best_sample_mean_h'] = int(1+np.argmin(J[:, :10].mean(axis=0))
                                        ) if stable[:, :10].all() else None
        out['best_h_counts'] = np.bincount(np.argmin(J[:, :10], axis=1)+1, minlength=11)[1:].tolist()
        cases.append(out)
    with (OUTPUT/'data/controller_costs.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(csvrows[0]))
        w.writeheader()
        w.writerows(csvrows)
    summary = {'step': '18A.4', 'cases': cases, 'h1_h2_and_baseline_reproduction_max_error': h1h2error,
               'protocol_sha256': hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),
               'run_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'elapsed_seconds': time.time()-start, 'python': platform.python_version(), 'numpy': np.__version__}
    (OUTPUT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print('Completed, elapsed', time.time()-start, flush=True)


if __name__ == '__main__':
    main()
