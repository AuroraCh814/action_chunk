"""Independent physical-time 3D periodic realization for Step18A.4.

State = [physical x0, physical x1, retained planning observation].
This deliberately does not use the main evaluator's 2D block-noise formula.
"""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parent/'generated'


def phase_models(e, gains):
    A = np.array([[e, 10.], [0., 2/3]])
    B = np.ones((2, 1))
    C = np.array([[1., 0.]])
    models = []
    for j, f in enumerate(gains):
        M = np.zeros((3, 3))
        M[:2, :2] = A
        G = np.zeros((3, 3))
        G[:2, :2] = np.eye(2)
        K = np.zeros(3)
        if j == 0:
            M[:2, :2] += B*f@C
            M[2, :2] = C
            G[:2, 2] = B.ravel()*f
            G[2, 2] = 1.
            K[:2] = f*C.ravel()
            direct = f
        else:
            M[:2, 2] = B.ravel()*f
            M[2, 2] = 1.
            K[2] = f
            direct = 0.
        models.append((M, G@G.T, K, 1.+direct*direct))
    return models


def periodic_cost(e, gains, initial_covariance=None, steps=None):
    models = phase_models(e, gains)
    h = len(models)
    cycle = np.eye(3)
    noise = np.zeros((3, 3))
    for M, Q, K, d in models:
        cycle = M@cycle
        noise = M@noise@M.T+Q
    rho = float(np.max(np.abs(np.linalg.eigvals(cycle))))
    if rho >= 1. or abs(rho-1.) <= 1e-10:
        return {'rho_block': rho, 'stable': rho < 1., 'unresolved': abs(rho-1.) <= 1e-10,
                'cost': float('inf'), 'phase_costs': np.full(h, np.inf), 'residual': None}
    S = solve_discrete_lyapunov(cycle, noise)
    S = (S+S.T)/2
    residual = np.linalg.norm(S-cycle@S@cycle.T-noise)/max(1., np.linalg.norm(S))
    phase = []
    for M, Q, K, d in models:
        phase.append(float(S[0, 0]+K@S@K+d))
        S = M@S@M.T+Q
    out = {'rho_block': rho, 'stable': True, 'unresolved': False, 'cost': float(np.mean(phase)),
           'phase_costs': np.array(phase), 'residual': float(residual)}
    if steps is not None:
        S = np.zeros((3, 3)) if initial_covariance is None else initial_covariance.copy()
        transient = []
        for t in range(steps):
            M, Q, K, d = models[t % h]
            transient.append(float(S[0, 0]+K@S@K+d))
            S = M@S@M.T+Q
        out['transient_costs'] = np.array(transient)
    return out


def history_cost(e, f):
    f = np.asarray(f)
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
    rho = float(np.max(np.abs(np.linalg.eigvals(M))))
    S = solve_discrete_lyapunov(M, G@G.T)
    return float(S[0, 0]+K@S@K+1+f[0]**2), rho


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inputs = ROOT.parents[1] / 'inputs'
    fit_path = inputs / 'selected_fits.npz'
    archived_path = inputs / 'archived_controller_results.json'
    static_path = inputs / 'static_certificates.json'
    fit = np.load(fit_path)
    archived = json.loads(archived_path.read_text())
    rr = {(r['plant_index'], r['replicate'], r['N']): r for r in archived}
    static = json.loads(static_path.read_text())['cases']
    costs = np.zeros((400, 10))
    rhos = np.zeros_like(costs)
    phase = np.full((400, 10, 10), np.nan)
    baselines = np.empty((400, 3))
    baseline_rhos = np.empty((400, 3))
    maxold = 0.
    maxplanner = 0.
    maxres = 0.
    for i in range(400):
        pi = int(fit['plant_index'][i])
        rep = int(fit['replicate_index'][i])
        e = 0. if pi == 1 else 1/3
        assert pi in (1, 3) and int(fit['N'][i]) == 65536
        gain = fit['F_current'][i, :, 0]
        for typ, d in [('current', 1), ('memory', 3)]:
            G = fit['G_'+typ][i]
            F = -np.linalg.solve(np.eye(10)+G[:, d:].T@G[:, d:], G[:, d:].T@G[:, :d])
            maxplanner = max(maxplanner, float(np.max(abs(F-fit['F_'+typ][i]))))
        for h in range(1, 11):
            out = periodic_cost(e, gain[:h])
            costs[i, h-1] = out['cost']
            rhos[i, h-1] = out['rho_block']
            phase[i, h-1, :h] = out['phase_costs']
            maxres = max(maxres, out['residual'] or 0.)
        sc = next(s for s in static if s['e_exact'] == (
            '0' if e == 0 else '1/3') and s['beta_exact'] == '1')
        half = periodic_cost(e, [gain[0]/2])
        oracle = periodic_cost(e, [sc['feasible_gain']])
        mem, mrho = history_cost(e, fit['F_memory'][i, 0])
        baselines[i] = [half['cost'], oracle['cost'], mem]
        baseline_rhos[i] = [half['rho_block'], oracle['rho_block'], mrho]
        a = rr[(pi, rep, 65536)]
        maxold = max(maxold, abs(costs[i, 0]-a['J_original']), abs(costs[i, 1]-a['J_chunk']),
                     abs(baselines[i, 0]-a['J_half']), abs(baselines[i, 2]-a['J_memory']))
        assert sc['J_static_lower']-1e-9 <= oracle['cost'] <= sc['J_static_upper']+1e-9
    assert maxold < 1e-9 and maxplanner < 1e-12
    np.savez_compressed(OUTPUT/'independent_stationary.npz', cost=costs, rho_block=rhos, phase_costs=phase,
                        baseline_cost=baselines, baseline_rho=baseline_rhos, plant_index=fit['plant_index'], replicate_index=fit['replicate_index'])
    out = {'checked_horizon_controllers': 4000, 'checked_planner_maps': 800, 'reproduced_prior_controller_costs': 1600,
           'max_prior_cost_abs_error': maxold, 'max_planner_abs_error': maxplanner, 'max_lyapunov_relative_residual': maxres,
           'stable_horizon_counts_by_endpoint': [[int(np.sum(rhos[fit['plant_index'] == pi, j] < 1)) for j in range(10)] for pi in (1, 3)],
           'mean_cost_by_endpoint': [[float(x) for x in costs[fit['plant_index'] == pi].mean(axis=0)] for pi in (1, 3)],
           'mean_baselines_by_endpoint': [[float(x) for x in baselines[fit['plant_index'] == pi].mean(axis=0)] for pi in (1, 3)],
           'status': 'PASS'}
    (OUTPUT/'independent_stationary_audit.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
