"""Compare the block evaluator and Monte Carlo rollouts to an independent physical-time realization."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t as student_t
from independent_periodic import phase_models

ROOT = Path(__file__).resolve().parent
TARGET = ROOT.parent
FIT = np.load(TARGET.parent/'inputs/selected_fits.npz')
PROTOCOL = json.loads((TARGET/'protocol.json').read_text())
INDEPENDENT = np.load(TARGET/'generated/independent_stationary.npz')


def finite_periodic(e, gains, T):
    n, h = gains.shape
    systems = [phase_models(e, g) for g in gains]
    M = np.array([[x[0] for x in ss] for ss in systems])
    Q = np.array([[x[1] for x in ss] for ss in systems])
    K = np.array([[x[2] for x in ss] for ss in systems])
    D = np.array([[x[3] for x in ss] for ss in systems])
    S = np.zeros((n, 3, 3))
    total = np.zeros(n)
    for t in range(T):
        j = t % h
        k = K[:, j]
        m = M[:, j]
        total += S[:, 0, 0]+np.einsum('ni,nij,nj->n', k, S, k)+D[:, j]
        S = m@S@m.swapaxes(-1, -2)+Q[:, j]
    return total/T


def memory_matrices(e, f):
    A = np.array([[e, 10.], [0., 2/3]])
    K = np.array([f[0], 0., f[1], f[2]])
    M = np.zeros((4, 4))
    M[:2, :2] = A
    M[:2] += np.ones((2, 1))*K
    M[2, 0] = 1.
    M[3] = K
    G = np.zeros((4, 3))
    G[:2, :2] = np.eye(2)
    G[:2, 2] = f[0]
    G[2, 2] = 1.
    G[3, 2] = f[0]
    return M, G, K


def finite_memory(e, gains, T):
    mats = [memory_matrices(e, f) for f in gains]
    M = np.array([a[0] for a in mats])
    G = np.array([a[1] for a in mats])
    K = np.array([a[2] for a in mats])
    Q = G@G.swapaxes(-1, -2)
    S = np.zeros_like(M)
    total = np.zeros(len(gains))
    for t in range(T):
        total += S[:, 0, 0]+np.einsum('ni,nij,nj->n', K, S, K)+1+gains[:, 0]**2
        S = M@S@M.swapaxes(-1, -2)+Q
    return total/T


def pathwise(e, F, Fm, oracle, T, case):
    gains = [F[:h] for h in range(1, 11)]+[np.array([F[0]/2]), np.array([oracle])]
    systems = [phase_models(e, g) for g in gains]
    # Reconstruct process/noise factors from M and policy at each physical phase.
    zs = [np.zeros(3) for _ in gains]+[np.zeros(4)]
    records = np.empty((T, 13, 4))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [PROTOCOL['fresh_rollouts']['seed_base'], case])))
    Mm, Gm, Km = memory_matrices(e, Fm)
    for t in range(T):
        noise = rng.standard_normal((200, 64, 3))[0, 0]
        v = noise[2]
        for i, g in enumerate(gains):
            j = t % len(g)
            M, Q, K, d = systems[i][j]
            z = zs[i]
            direct = g[0] if j == 0 else 0.
            y = z[0]+v
            u = K@z+direct*v
            records[t, i] = [z[0], z[1], y, u]
            G = np.zeros((3, 3))
            G[:2, :2] = np.eye(2)
            if j == 0:
                G[:2, 2] = g[0]
                G[2, 2] = 1.
            zs[i] = M@z+G@noise
        z = zs[-1]
        y = z[0]+v
        u = Km@z+Fm[0]*v
        records[t, 12] = [z[0], z[1], y, u]
        zs[-1] = Mm@z+Gm@noise
    return records


def main():
    reports = []
    T = PROTOCOL['fresh_rollouts']['physical_steps']
    for case, e in enumerate([0., 1/3]):
        ix = FIT['plant_index'] == [1, 3][case]
        z = np.load(TARGET/'generated/data'/f'case{case}.npz')
        F = FIT['F_current'][ix, :, 0]
        Fm = FIT['F_memory'][ix, 0]
        cost = np.column_stack([INDEPENDENT['cost'][ix], INDEPENDENT['baseline_cost'][ix]])
        rho = np.column_stack([INDEPENDENT['rho_block'][ix], INDEPENDENT['baseline_rho'][ix]])
        costerr = float(np.max(abs(cost-z['stationary_cost'])))
        rhoerr = float(np.max(abs(rho-z['cycle_rho'])))
        pherr = float(np.nanmax(abs(INDEPENDENT['phase_costs'][ix]-z['phase_costs'])))
        assert costerr < 1e-8 and rhoerr < 1e-10 and pherr < 1e-8
        assert np.array_equal(rho < 1, z['stable'])
        oracle = float(z['oracle_gain'])
        finite = np.column_stack([finite_periodic(e, F[:, :h], T) for h in range(1, 11)]+[finite_periodic(
            e, F[:, :1]/2, T), finite_periodic(e, np.full((200, 1), oracle), T), finite_memory(e, Fm, T)])
        finiteerr = float(np.max(abs(finite-z['finite_expected_cost'])))
        assert finiteerr < 1e-8
        path = pathwise(e, F[0], Fm[0], oracle, T, case)
        patherr = float(np.max(abs(path-z['example_state_output_action'])))
        assert patherr < 1e-8
        clustererr = float(
            np.max(abs(z['rollout_final_trial_cost'].mean(axis=1)-z['rollout_cluster_mean'])))
        assert clustererr < 1e-9
        err = z['rollout_cluster_mean']-finite
        se = err.std(axis=0, ddof=1)/np.sqrt(200)
        zz = err.mean(axis=0)/se
        reports.append({'case': case, 'e': e, 'checked_stationary_costs': 2600, 'stationary_cost_max_abs_error': costerr,
                        'cycle_rho_max_abs_error': rhoerr, 'phase_cost_max_abs_error': pherr, 'all_stability_labels_match': True,
                        'finite_expected_cost_max_abs_error': finiteerr, 'pathwise_first_fit_and_evaluation_max_abs_error': patherr,
                        'all_trial_cluster_mean_max_abs_error': clustererr, 'mc_error_z_by_controller': zz.tolist(),
                        'all_mc_error_pointwise_95_intervals_contain_zero': bool(np.all(abs(zz) < student_t.ppf(.975, 199))),
                        'status': 'PASS'})
        print(f'Endpoint {case} independent stationary, finite-time and pathwise checks PASS', flush=True)
    (TARGET/'generated/main_comparison_audit.json').write_text(json.dumps(
        {'step': '18A.4', 'scope': 'All5200 stationary controller evaluations and finite expectations, all4000 phase cost vectors, both saved2520step thirteen-controller example trajectories, all5200 training-cluster cost aggregations from64 evaluation paths each. No claim of raw predictor refitting or simultaneous statistical coverage.', 'cases': reports}, indent=2)+'\n')
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == '__main__':
    main()
