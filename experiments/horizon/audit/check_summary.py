"""Independently recompute plotted statistics and paired summary intervals."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
TARGET = ROOT.parent/'generated'
summary = json.loads((TARGET/'summary.json').read_text())
maxerr = 0.
checked = 0


def check(values, row):
    global maxerr, checked
    m = values.mean()
    h = t.ppf(.975, len(values)-1)*values.std(ddof=1)/np.sqrt(len(values))
    err = max(abs(m-row['mean']), abs(m-h-row['ci_low']),
              abs(m+h-row['ci_high']), abs(h-row['ci_halfwidth']))
    assert row['n'] == len(values) and row['stable_count'] == len(values)
    assert err < 1e-9
    maxerr = max(maxerr, float(err))
    checked += 1


for case, s in enumerate(summary['cases']):
    z = np.load(TARGET/'data'/f'case{case}.npz')
    J = z['stationary_cost']
    MC = z['rollout_final_trial_cost'].mean(axis=1)
    allrows = s['horizons']+[s['benchmarks'][name] for name in ['half', 'oracle', 'history']]
    for j, row in enumerate(allrows):
        check(J[:, j], row)
        check(J[:, j]-J[:, 1], row['difference_from_chunk'])
        check(MC[:, j], row['rollout_cost'])
        assert abs(z['finite_expected_cost'][:, j].mean()-row['exact_finite_mean']) < 1e-9
        if j < 10:
            check(J[:, 0]-J[:, j], row['original_minus_h'])
            check(J[:, 11]-J[:, j], row['oracle_minus_h'])
            assert int(np.sum(J[:, j] < J[:, 0])) == row['sample_count_below_original']
            assert int(np.sum(J[:, j] < J[:, 11])) == row['sample_count_below_oracle']
    assert int(np.argmin(J[:, :10].mean(axis=0))+1) == s['best_sample_mean_h']
out = {'step': '18A.4', 'mean_and_pointwise_interval_summaries_checked': checked, 'max_summary_abs_error': maxerr,
       'all_horizon_win_counts_match': True, 'sample_mean_minimizers_match': True, 'status': 'PASS'}
(TARGET/'summary_audit.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out, indent=2))
