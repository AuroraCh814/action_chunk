"""Replay the matched rollout protocol and record costs at each physical step."""
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
FITS = ROOT.parent/'inputs'/'selected_fits.npz'
OUTPUT = ROOT/'generated'


def interval(a):
    m = a.mean(axis=0)
    h = student_t.ppf(.975, len(a)-1)*a.std(axis=0, ddof=1)/np.sqrt(len(a))
    return m, m-h, m+h


def run_case(case, e, fit, protocol):
    chosen = fit['plant_index'] == [1, 3][case]
    F = fit['F_current'][chosen]
    n = protocol['n_fits_per_case']
    r = protocol['evaluation_rollouts_per_fit']
    T = protocol['physical_steps']
    assert np.array_equal(fit['replicate_index'][chosen], np.arange(n))
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([protocol['evaluation_rng']['base'], case])))
    x = np.zeros((n, r, 2, 2))
    planned = np.zeros((n, r))
    stage = np.empty((n, 2, T))
    wins = np.empty((n, T))
    ties = np.empty((n, T))
    blockwins = np.empty((n, T//2))
    examples = np.empty((T, 2))
    total = np.zeros((n, r, 2))
    block = np.zeros_like(total)
    # Explicit covariance states are physical state and retained planning observation.
    S = np.zeros((n, 2, 3, 3))
    exact = np.empty((n, 2, T))
    A = np.array([[e, 10.], [0., 2/3]])
    B = np.ones((2, 1))
    for t in range(T):
        noise = rng.standard_normal((n, r, 3))
        y = x[:, :, :, 0]+noise[:, :, 2, None]
        u = np.empty_like(y)
        u[:, :, 0] = F[:, 0, 0, None]*y[:, :, 0]
        if t % 2 == 0:
            planned = y[:, :, 1].copy()
        u[:, :, 1] = F[:, t % 2, 0, None]*planned
        cost = y*y+u*u
        total += cost
        block += cost
        stage[:, :, t] = cost.mean(axis=1)
        wins[:, t] = (cost[:, :, 1] < cost[:, :, 0]).mean(axis=1)
        ties[:, t] = (cost[:, :, 1] == cost[:, :, 0]).mean(axis=1)
        examples[t] = cost[0, 0]
        if t % 2:
            blockwins[:, t//2] = (block[:, :, 1] < block[:, :, 0]).mean(axis=1)
            block.fill(0.)
        old0 = x[:, :, :, 0].copy()
        old1 = x[:, :, :, 1].copy()
        x[:, :, :, 0] = e*old0+10*old1+u+noise[:, :, 0, None]
        x[:, :, :, 1] = (2/3)*old1+u+noise[:, :, 1, None]
        for method in range(2):
            k = F[:, 0, 0] if method == 0 or t % 2 == 0 else F[:, 1, 0]
            K = np.zeros((n, 3))
            K[:, 0 if method == 0 or t % 2 == 0 else 2] = k
            g = K[:, 0]
            exact[:, method, t] = S[:, method, 0, 0]+np.einsum('ni,nij,nj->n', K, S[:, method], K)+1+g*g
            M = np.zeros((n, 3, 3))
            M[:, :2, :2] = A
            M[:, :2, :] += B[None]*K[:, None, :]
            G = np.zeros((n, 3, 3))
            G[:, :2, :2] = np.eye(2)
            G[:, :2, 2] = g[:, None]
            if t % 2 == 0:
                M[:, 2, 0] = 1
                G[:, 2, 2] = 1
            else:
                M[:, 2, 2] = 1
            S[:, method] = M@S[:, method]@M.swapaxes(-1, -2)+G@G.swapaxes(-1, -2)
    reconstructed = np.cumsum(stage, axis=-1)[:, :, 1::2]/np.arange(2, T+1, 2)
    exact_cumulative = np.cumsum(exact, axis=-1)[:, :, 1::2]/np.arange(2, T+1, 2)
    # Use the full rollout results if generated, or the published reference slice.
    full_rollout = ROOT.parent / 'rollout' / 'data' / f'rollout_case{case}.npz'
    if full_rollout.is_file():
        reference = np.load(full_rollout)
        fit_ids, checkpoints = slice(None), slice(None)
        reference_scope = 'all 200 fits and all 1,000 recorded checkpoints'
    else:
        reference = np.load(ROOT / 'data' / f'validation_case{case}.npz')
        fit_ids, checkpoints = reference['replicates'], reference['checkpoints']
        reference_scope = 'archived checkpoints, three fits and the complete first path'
    errors = {
        'running_average': np.max(abs(reconstructed[fit_ids][:, :, checkpoints] - reference['cluster_mean_cost'][:, :2])),
        'exact_covariance': np.max(abs(exact_cumulative[fit_ids][:, :, checkpoints] - reference['exact_finite_mean_cost'][:, :2])),
        'final_trial_cost': np.max(abs(total[fit_ids] / T - reference['final_trial_cost'][:, :, :2])),
    }
    path = reference['example_state_output_action'][:, :2]
    errors['example_stage_cost'] = np.max(abs(examples - (path[:, :, 2]**2 + path[:, :, 3]**2)))
    reference.close()
    assert max(errors.values()) < 1e-8, errors
    # A fixed late window diagnoses phase behavior. Full-record counts also retained.
    summary = {'case': case, 'e': e, 'stage_win_fraction': {},
               'block_win_fraction': {}, 'late_phase_costs': {}, 'validation': {}}
    for name, start in [('all_steps', 0), ('steps_1000_to_1999', 1000)]:
        m, lo, hi = interval(wins[:, start:].mean(axis=1))
        summary['stage_win_fraction'][name] = {'mean': float(m), 'approximate_95_interval': [
            float(lo), float(hi)], 'tie_fraction': float(ties[:, start:].mean())}
        m, lo, hi = interval(blockwins[:, start//2:].mean(axis=1))
        summary['block_win_fraction'][name] = {'mean': float(
            m), 'approximate_95_interval': [float(lo), float(hi)]}
    for method, name in enumerate(['original', 'chunk']):
        summary['late_phase_costs'][name] = []
        for phase in [0, 1]:
            v = stage[:, method, 1000+phase::2].mean(axis=1)
            m, lo, hi = interval(v)
            summary['late_phase_costs'][name].append({'phase': phase, 'mean': float(m), 'approximate_95_interval': [
                                                     float(lo), float(hi)], 'exact_mean': float(exact[:, method, 1000+phase::2].mean())})
    diff = (exact[:, 0]-exact[:, 1]).mean(axis=0)
    summary['negative_expected_gap_times'] = np.flatnonzero(diff < -1e-8).tolist()
    summary['negative_expected_gap_values'] = diff[diff < -1e-8].tolist()
    summary['validation'] = {'scope': reference_scope,
                             'max_abs_errors': {k: float(v) for k, v in errors.items()}}
    np.savez_compressed(OUTPUT/f'steps_case{case}.npz', time=np.arange(T), stage_cluster_mean=stage, stage_cluster_win_fraction=wins,
                        stage_cluster_tie_fraction=ties, block_cluster_win_fraction=blockwins, example_stage_cost=examples, exact_expected_stage_cost=exact)
    return summary


def main():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    protocol = json.loads((ROOT/'protocol.json').read_text())
    fit = np.load(FITS)
    assert hashlib.sha256(FITS.read_bytes()).hexdigest() == protocol['selected_fits_sha256']
    result = {'type': 'Matched deployment rollout replay', 'cases': [
        run_case(i, e, fit, protocol) for i, e in enumerate([0., 1/3])]}
    (OUTPUT/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
