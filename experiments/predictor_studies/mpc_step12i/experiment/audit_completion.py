"""Production completeness and numerical checks after the frozen experiment."""
from pathlib import Path
import json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
rows=[json.loads(s) for s in (HERE/'learned_performance.jsonl').read_text().splitlines()]
meta=json.loads((HERE/'trajectory_records.json').read_text())
release=json.loads((ROOT/'experiment_release.json').read_text())
release_hash=hashlib.sha256((ROOT/'experiment_release.json').read_bytes()).hexdigest()
names=('coupled_a0.85_v1','coupled_a0.85_v10')
budgets=(4096,16384,32768,65536,131072)
expected={(name,B,rep) for name in names for B in budgets for rep in range(200)}
actual={(r['plant'],r['B'],r['rep']) for r in rows}
failures=[]
if actual!=expected or len(rows)!=2000:failures.append(dict(kind='row_completeness'))
if len(meta)!=400:failures.append(dict(kind='trajectory_completeness'))
evaluations=[];fitrows=[]
for r in rows:
    for p in (1,6,8):
        c=r['controllers'][f'p{p}'];fitrows.append(c)
        if c['n_windows']!=r['B']+4-p:failures.append(dict(kind='window_count',plant=r['plant'],B=r['B'],p=p,rep=r['rep']))
        for h in (range(1,11) if p==1 else (1,)):
            v=c[f'h{h}'];evaluations.append(v)
            if v['status']=='stable' and not np.isfinite(v['J']):failures.append(dict(kind='nonfinite_cost'))
            if v['status']=='stable' and v['rho']>=1:failures.append(dict(kind='stability_flag'))
for m in meta:
    mm=m['metadata']
    if mm['release_sha256']!=release_hash:failures.append(dict(kind='release_hash',plant=m['plant'],rep=m['rep']))
    if mm['population_prediction_sha256']!=release['population_prediction_sha256']:
        failures.append(dict(kind='prediction_hash',plant=m['plant'],rep=m['rep']))
stable=[v for v in evaluations if v['status']=='stable']
def maxfield(key):return max([abs(v[key]) for v in stable if v.get(key) is not None],default=None)
result=dict(trajectory_count=len(meta),budget_rows=len(rows),fit_count=len(fitrows),controller_count=len(evaluations),
    cell_counts={f'{name}_B{B}':sum(r['plant']==name and r['B']==B for r in rows) for name in names for B in budgets},
    stable_count=len(stable),unstable_count=sum(v['status']=='unstable' for v in evaluations),
    fitting_failures=sum(c['status']=='fit_failed' for c in fitrows),
    evaluation_failures=sum(v['status']=='evaluation_failed' for v in evaluations),
    max_lyapunov_residual=maxfield('lyapunov_residual'),
    max_oracle_decomposition_error=maxfield('decomposition_error'),
    max_regret_identity_error=maxfield('regret_identity_error'),
    min_covariance_eigenvalue=min([v['covariance_min_eigenvalue'] for v in stable],default=None),
    max_observed_spectral_radius=max([v['rho'] for v in evaluations if v['rho'] is not None],default=None),
    unique_full_input_hashes=len({m['metadata']['input_sha256'] for m in meta}),
    unique_full_output_hashes=len({m['metadata']['output_sha256'] for m in meta}),
    release_sha256=release_hash,population_prediction_sha256=release['population_prediction_sha256'],failures=failures)
(HERE/'completion_checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
if failures:raise AssertionError(failures)
