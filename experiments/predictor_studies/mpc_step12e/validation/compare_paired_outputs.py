"""Cross-check production paired audit against independent covariance results."""
from pathlib import Path
import importlib.util
import json
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('audit_reference',HERE/'audit_paired.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)

def main():
    source={ref.key(r):r for r in ref.source_records()}
    production=[json.loads(s) for s in (ROOT/'diagnostics/paired_cost_rows.jsonl').read_text().splitlines()]
    out={ref.key(r):r for r in production}
    independent=json.loads((HERE/'independent_paired_rows.json').read_text())
    failures=[];maximum={}
    def checkdiff(label,a,b,tol=1e-8):
        err=abs(a-b);maximum[label]=max(maximum.get(label,0.),err)
        if err>tol*max(1.,abs(a),abs(b)): failures.append(dict(kind=label,error=err))
    if len(production)!=1600 or set(source)!=set(out):failures.append(dict(kind='selected_set'))
    for k,r in source.items():
        d=out[k]
        if d['actual']!=r['actual'] or d['n_windows']!=r['n_windows'] or d['stable']!=r['actual']['stable']:
            failures.append(dict(kind='metadata',key=k))
        if not d['stable']:
            if d['paired'] is not None or d['chain'] is not None or d['first_blocker']!='unstable':failures.append(dict(kind='unstable_cost_assignment',key=k))
            continue
        chain=d['chain'];names=['actual','cross_triangle','transfer_norm','small_gain','population_bound','projected_planner']
        for i,n in enumerate(names[1:]):
            prev=chain[names[i]]
            loss=d['losses'][n]
            if prev is None or chain[n] is None:
                if loss is not None:failures.append(dict(kind='finite_loss_on_invalid_gate',key=k))
            else:
                checkdiff('loss_reconstruction',loss,chain[n]-prev)
                if loss < -1e-8:failures.append(dict(kind='negative_loss',key=k,stage=n,value=loss))
        for n in names:
            cert=chain[n] is not None and chain[n]<d['B2']
            if cert!=d['certificate_stages'][n]:failures.append(dict(kind='certificate_reconstruction',key=k,stage=n))
        if chain['actual']>=d['B2']:block='actual_cost_above_threshold'
        else:
            block='none'
            for n in names[1:]:
                if chain[n] is None:block=n+'_gate';break
                if chain[n]>=d['B2']:block=n;break
        if block!=d['first_blocker']:failures.append(dict(kind='first_blocker',key=k))
    for r in independent:
        d=out[ref.key(r)]
        if not r['stable']:continue
        paired=d['paired']
        for a,b in [('D','Dhat'),('cross','cross'),('energy','increment_energy'),('dvariance','action_error_energy'),('paired_gap','exact_cost_change'),('advantage_gap','signed_advantage_gap')]:
            checkdiff(a,r[a],paired[b])
        checkdiff('D0',r['D0'],d['D0'])
        checkdiff('forcing',r['force'],d['forcing'])
        checkdiff('gradient',r['gradient_term'],d['linear_action_cost_change'])
        checkdiff('cross_loss',r['response_cross_loss'],d['losses']['cross_triangle'])
        checkdiff('transfer_loss',r['response_transfer_loss'],d['losses']['transfer_norm'])
    summary=json.loads((ROOT/'diagnostics/paired_cost_summary.json').read_text())
    groups=[]
    for g in summary['groups']:
        rr=[r for r in production if r['scope']==g['scope'] and r['N']==g['budget_label']]
        finite=[r for r in rr if r['stable'] and all(v is not None for v in r['chain'].values())]
        if len(finite)!=g['full_chain_finite_count']:failures.append(dict(kind='common_subset_count'))
        for n in g['stage_certificates']:
            if sum(r['certificate_stages'][n] for r in rr)!=g['stage_certificates'][n]:failures.append(dict(kind='group_certificate_count'))
        if finite:
            totals=[r['chain']['projected_planner']-r['chain']['actual'] for r in finite]
            losses={n:float(np.mean([r['losses'][n] for r in finite])) for n in g['full_chain_finite_subset_mean_losses']}
            checkdiff('telescoping_mean',sum(losses.values()),float(np.mean(totals)))
            for n,v in losses.items():checkdiff('group_mean_'+n,v,g['full_chain_finite_subset_mean_losses'][n])
        groups.append(dict(plant=g['plant'],p=g['p'],N=g['budget_label'],count=len(rr),unstable=sum(not r['stable'] for r in rr),finite_chain=len(finite)))
    result=dict(metadata_records=len(production),unstable_retained=sum(not r['stable'] for r in production),
                independent_covariance_comparisons=len(independent),maximum_absolute_differences=maximum,
                groups=groups,failures=failures)
    (HERE/'production_comparison_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
