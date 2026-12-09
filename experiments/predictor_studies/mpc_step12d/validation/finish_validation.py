"""Summarize preserved validation outputs and hash the audited inputs."""
from pathlib import Path
import hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=ROOT/'baseline'
if not BASE.exists():BASE=ROOT.parent

def main():
    rows=json.loads((HERE/'learned_response_checks.json').read_text())
    baseline=[json.loads(x) for x in (BASE/'mpc_step12b/experiment/fitting_diagnostics.jsonl').read_text().splitlines()]
    pops=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
    prev=json.loads((BASE/'mpc_step12c/validation/realized_certificate_counts.json').read_text())['groups']
    assert len(rows)==len(baseline)==11200
    for r,b in zip(rows,baseline):
        assert (r['plant'],r['p'],r['N'],r['rep'],r['scope'],r['source_index'])==(b['plant'],b['p'],b['N'],b['rep'],b['scope'],b['source_index'])
        assert r['actual']==b['actual'] and r['n_windows']==b['n_windows']
    groups=[];diagnosis=[]
    for target in prev:
        scope='primary_saved_p4' if target['p']==4 else 'supplement_matched_p5'
        ix=[i for i,r in enumerate(rows) if r['plant']==target['plant'] and r['p']==target['p'] and r['N']==target['N'] and r['scope']==scope]
        selected=[rows[i] for i in ix];old=[baseline[i] for i in ix];pop=pops[f"{target['plant']}_p{target['p']}"]
        group={**target,'budget_label':target['N'],'fitted_window_counts':sorted({r['n_windows'] for r in selected}),
          'new_projected_response_certificate':sum(r['certificate'] for r in selected),
          'exact_response_certificate':sum(r['directional_certificate'] for r in old),
          'actual_stable':sum(r['actual_stable'] for r in selected),
          'actual_penalty_below_threshold':sum(r['actual_stable'] and r['actual']['D']<pop['B2'] for r in selected)}
        groups.append(group)
        if target['N']==8192:
            factor=pop['kappa']/pop['gap_sqrt']
            exactforce=np.array([factor*r['forcing_exact'] for r in selected]);boundforce=np.array([factor*r['forcing_bound'] for r in selected])
            exactloop=np.array([r['loop_exact_l1_bound'] for r in selected]);boundloop=np.array([r['loop_bound'] for r in selected])
            arrays=dict(exact_forcing_term=exactforce,projected_forcing_term=boundforce,exact_loop_upper=exactloop,projected_loop_upper=boundloop,
                exact_response_ratio=exactforce+exactloop,projected_response_ratio=boundforce+boundloop)
            diagnosis.append(dict(plant=target['plant'],p=target['p'],budget_label=8192,fitted_window_counts=group['fitted_window_counts'],
                quantile_levels=[.1,.5,.9],quantiles={k:np.quantile(v,[.1,.5,.9]).tolist() for k,v in arrays.items()},
                median_excess_forcing=float(np.median(boundforce-exactforce)),median_excess_loop=float(np.median(boundloop-exactloop))))
    (HERE/'realized_certificate_counts.json').write_text(json.dumps(dict(groups=groups,
       interpretation='Deterministic known-population fitting diagnostics on the same saved full predictors. Not probability coverage, not new training and not a data-only selection rule.'),indent=2))
    (HERE/'remaining_loss_diagnosis.json').write_text(json.dumps(dict(records=diagnosis,
       interpretation='Each forcing term is multiplied by kappa/gamma; loop terms are the retained l1 response upper bounds. Quantiles of paired terms do not add in general. This diagnostic uses saved predictors only.'),indent=2))
    for name in ['planner_checks.json','statistics_checks.json','variance_guard_checks.json']:
        assert not json.loads((HERE/name).read_text())['failures'],name
    inputs=[ROOT/'planner/response_geometry.py',ROOT/'statistics/response_confidence.py',ROOT/'statistics/response_confidence_results.json',
       BASE/'mpc_step12c/planner/row_geometry.py',BASE/'mpc_step12c/statistics/projected_confidence.py',
       BASE/'mpc_step12c/validation/audit_statistics.py',BASE/'mpc_step12b/statistics/dependent_gaussian.py',
       BASE/'mpc_step12b/experiment/population_constants.json',BASE/'mpc_step12b/experiment/fitting_diagnostics.jsonl',
       BASE/'mpc_step12b/experiment/supplemental_fits.npz',BASE/'mpc_step11/experiment/step11_fits_statistics.npz']
    files=inputs+[p for p in HERE.iterdir() if p.is_file() and p.name!='audit_manifest.json' and not p.name.endswith('.log')]
    manifest=dict(status='completed',saved_predictors=len(rows),unstable_predictors_retained=sum(not r['actual_stable'] for r in rows),
      original_metadata_preserved=True,new_training=False,formal_interval_verification=False,
      files=[dict(path=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in sorted(files)])
    (HERE/'audit_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(saved_predictors=len(rows),groups=len(groups),failures=0,manifest_files=len(files))))
if __name__=='__main__':main()
