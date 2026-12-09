"""Held-out paired history analysis with a frozen population prediction.

Actual learned costs enter only the audit, never the expansion or certificate.
Means and standard errors are descriptive; exact binomial intervals concern
unconditional paired wins with every training replicate retained.
"""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import json,sys,hashlib
import numpy as np
from scipy.stats import beta

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=ROOT/'baseline' if (ROOT/'baseline/mpc_step12g').exists() else ROOT.parent
sys.path.insert(0,str(ROOT/'theory'));import paired_expansion as pe
NAMES=('coupled_a0.85_v1','coupled_a0.85_v10')
BUDGETS=(4096,16384,32768,65536,131072)
PS=(6,8)
FIELDS=('linear','gram','planner','covariance','energy','quadratic')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
    if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serial(v) for v in x]
    return x

def dump(name,x):
    (HERE/name).write_text(json.dumps(serial(x),indent=2,allow_nan=False)+'\n')

def stats(x):
    a=np.asarray(x,float)
    if not len(a):return dict(n=0,mean=None,se=None,median=None,minimum=None,maximum=None,q05=None,q95=None,variance=None)
    v=float(np.var(a,ddof=1)) if len(a)>1 else None
    return dict(n=len(a),mean=float(np.mean(a)),se=float(np.sqrt(v/len(a))) if v is not None else None,
        median=float(np.median(a)),minimum=float(np.min(a)),maximum=float(np.max(a)),
        q05=float(np.quantile(a,.05)),q95=float(np.quantile(a,.95)),variance=v)

def compare(a,b,alpha=None):
    out=dict(n=len(a),wins=0,losses=0,ties=0,both_unstable=0,unknown=0,
        a_only_stable=0,b_only_stable=0,both_stable=0)
    gaps=[]
    for x,y in zip(a,b):
        if x.get('status') in ('fit_failed','evaluation_failed') or y.get('status') in ('fit_failed','evaluation_failed'):
            out['unknown']+=1;continue
        sx,sy=bool(x.get('stable')),bool(y.get('stable'))
        if sx and sy:
            out['both_stable']+=1;d=x['J']-y['J'];gaps.append(d)
            tol=1e-10*max(1.,abs(x['J']),abs(y['J']))
            if d < -tol:out['wins']+=1
            elif d > tol:out['losses']+=1
            else:out['ties']+=1
        elif sx:out['wins']+=1;out['a_only_stable']+=1
        elif sy:out['losses']+=1;out['b_only_stable']+=1
        else:out['both_unstable']+=1
    out['win_fraction']=out['wins']/out['n']
    out['jointly_stable_gap_descriptive']=stats(gaps)
    if alpha is not None:
        k,n=out['wins'],out['n']
        out['win_probability_CP']=[0. if k==0 else float(beta.ppf(alpha/2,k,n-k+1)),
            1. if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))]
        out['interval_alpha']=alpha
    return out

def resolve_prediction_path(recorded):
    pred=Path(recorded)
    if not pred.is_absolute():return ROOT/pred
    if not pred.exists():return ROOT/'statistics/population_pair_predictions.json'
    return pred

def main():
    release=json.loads((ROOT/'experiment_release.json').read_text())
    predpath=resolve_prediction_path(release['population_prediction_file'])
    if sha(predpath)!=release['population_prediction_sha256']:raise RuntimeError('Prediction changed after release.')
    if sha(ROOT/'protocol.json')!=release['protocol_sha256']:raise RuntimeError('Protocol changed after release.')
    predictions={(r['plant'],r['B']):r for r in json.loads(predpath.read_text())}
    pmeans={(r['plant'],r['B'],r['p']):r for r in json.loads((ROOT/'statistics/population_means.json').read_text())}
    pop=json.loads((BASE/'mpc_step12g/population/population_constants.json').read_text())
    geom={(name,p):pe.geometry(pop[f'{name}_p{p}']) for name in NAMES for p in PS}
    rows=[json.loads(l) for l in (ROOT/'experiment/learned_performance.jsonl').open()]
    expected={(name,B,rep) for name in NAMES for B in BUDGETS for rep in range(200)}
    actual={(r['plant'],r['B'],r['rep']) for r in rows}
    if actual!=expected or len(rows)!=2000:raise ValueError('Missing/duplicate experiment rows.')
    rec={(r['plant'],r['B'],r['rep']):r for r in rows}
    fits=[];paired=[];failures=[];maxcontain=0.;maxmoment=0.;maxdf=0.
    for ci,name in enumerate(NAMES):
        for rep in range(200):
            z=np.load(ROOT/'experiment/replicates'/f'c{ci}_r{rep:03d}.npz')
            meta=json.loads((ROOT/'experiment/replicates'/f'c{ci}_r{rep:03d}.json').read_text())['metadata']
            if meta['population_prediction_sha256']!=release['population_prediction_sha256']:
                raise ValueError('A replicate has a different prediction freeze.')
            for bi,B in enumerate(BUDGETS):
                rr=rec[name,B,rep];both={}
                for p in PS:
                    c=rr['controllers'][f'p{p}'];ev=c['h1'];g=geom[name,p]
                    item=dict(plant=name,B=B,p=p,rep=rep,n_windows=B+4-p,actual=ev)
                    if c['status']!='ok':
                        item.update(available=False,bound=None,reason='fit_failed');fits.append(item);both[p]=item;continue
                    scatter=z[f'scatter_p{p}'][bi];d=g['G0'].shape[1];N=B+4-p
                    gram=scatter[:d,:d]/N;cross=scatter[d:,:d]/N
                    dgram=gram-g['Phi'];dscore=cross-g['G0']@gram
                    cert=pe.certificate(g,dgram,dscore)
                    item.update(cert,available=cert['bound'] is not None,reason=None)
                    reconstructed=g['G0']+np.linalg.solve(gram,dscore.T).T
                    merr=float(np.max(abs(reconstructed-z[f'G_p{p}'][bi])));maxmoment=max(maxmoment,merr)
                    if merr>1e-9:failures.append(dict(plant=name,B=B,p=p,rep=rep,kind='moment_identity',error=merr))
                    if cert['stability_gate'] and not ev['stable']:
                        failures.append(dict(plant=name,B=B,p=p,rep=rep,kind='false_stability_certificate'))
                    if ev['stable']:
                        err=ev['D']-cert['center'];item.update(actual_D=ev['D'],signed_center_error=err,
                            absolute_center_error=abs(err),actual_learning_excess=ev['D']-g['D0'])
                        if cert['bound'] is not None:
                            excess=abs(err)-cert['bound'];maxcontain=max(maxcontain,excess)
                            item['containment_slack']=cert['bound']-abs(err)
                            if excess>1e-9:failures.append(dict(plant=name,B=B,p=p,rep=rep,kind='finite_remainder',excess=excess))
                    fits.append(item);both[p]=item
                if all('center' in both[p] for p in PS):
                    pc=pe.paired_certificate(both[6],both[8])
                    pr=dict(plant=name,B=B,rep=rep,**pc,
                        nominal_gap=geom[name,8]['D0']-geom[name,6]['D0'],
                        component_gaps={k:both[8][k]-both[6][k] for k in FIELDS})
                    a,b=rr['controllers']['p8']['h1'],rr['controllers']['p6']['h1']
                    pr['both_actual_stable']=bool(a['stable'] and b['stable'])
                    if pr['both_actual_stable']:
                        gap=a['J']-b['J'];error=gap-pr['center']
                        pr.update(actual_gap=gap,signed_center_error=error,absolute_center_error=abs(error),
                            actual_learning_effect_gap=(a['D']-geom[name,8]['D0'])-(b['D']-geom[name,6]['D0']))
                        if pc['available']:
                            pr['containment_slack']=pc['bound']-abs(error)
                            if abs(error)>pc['bound']+1e-9:failures.append(dict(plant=name,B=B,rep=rep,kind='paired_remainder'))
                            if pc['sign']=='higher_history_better' and gap>=0:failures.append(dict(plant=name,B=B,rep=rep,kind='wrong_higher_history_certificate'))
                            if pc['sign']=='lower_history_better' and gap<=0:failures.append(dict(plant=name,B=B,rep=rep,kind='wrong_lower_history_certificate'))
                    paired.append(pr)
                else:paired.append(dict(plant=name,B=B,rep=rep,available=False,sign='abstain',reason='fit_failed',both_actual_stable=False))
            if rep%50==0:print('ANALYSIS',name,rep,flush=True)
    for fn,rr in [('fit_diagnostics.jsonl',fits),('paired_diagnostics.jsonl',paired)]:
        with (HERE/fn).open('w') as f:
            for row in rr:f.write(json.dumps(serial(row),separators=(',',':'),allow_nan=False)+'\n')
    fs={(r['plant'],r['B'],r['p'],r['rep']):r for r in fits}
    pp={(r['plant'],r['B'],r['rep']):r for r in paired}
    groups=[];performance=[];baseline=[]
    for name in NAMES:
        for B in BUDGETS:
            rr=[rec[name,B,rep] for rep in range(200)];ps=[pp[name,B,rep] for rep in range(200)]
            a=[r['controllers']['p8']['h1'] for r in rr];b=[r['controllers']['p6']['h1'] for r in rr]
            prediction=predictions[name,B]
            finite=[x for x in ps if x.get('both_actual_stable') and 'actual_gap' in x]
            centers=[x for x in ps if 'center' in x]
            avail=[x for x in ps if x['available']]
            group=dict(plant=name,B=B,low_history=6,high_history=8,population_prediction=prediction,
                **compare(a,b,.005),
                center_gap=stats([x['center'] for x in centers]),
                center_error=stats([x['signed_center_error'] for x in finite]),
                absolute_center_error=stats([x['absolute_center_error'] for x in finite]),
                actual_learning_effect_gap=stats([x['actual_learning_effect_gap'] for x in finite]),
                components={k:stats([x['component_gaps'][k] for x in centers]) for k in FIELDS},
                certificate_available=len(avail),certificate_higher_history=sum(x['sign']=='higher_history_better' for x in ps),
                certificate_lower_history=sum(x['sign']=='lower_history_better' for x in ps),certificate_abstain=sum(x['sign']=='abstain' for x in ps),
                certificate_radius=stats([x['bound'] for x in avail]),
                minimum_containment_slack=min([x['containment_slack'] for x in finite if x['available']],default=None),
                interpretation='Frozen surrogate means and exact paired linear variances are population benchmarks; actual finite sample means are descriptive and are not unconditional expected stationary costs.')
            mu=group['jointly_stable_gap_descriptive']['mean'];pred=prediction['predicted_surrogate_mean_gap']
            group['predicted_minus_observed_mean']=None if mu is None else pred-mu
            group['mean_sign_agreement']=None if mu is None else bool(np.sign(mu)==np.sign(pred))
            group['predicted_mean_error_in_descriptive_SE']=None if mu is None or not group['jointly_stable_gap_descriptive']['se'] else (pred-mu)/group['jointly_stable_gap_descriptive']['se']
            group['sample_center_minus_frozen_mean']=group['center_gap']['mean']-pred if centers else None
            lv=group['components']['linear']['variance']
            group['empirical_to_exact_paired_linear_variance']=lv/prediction['paired_linear_variance'] if lv is not None and prediction['paired_linear_variance']>0 else None
            group['decomposition_of_mean_prediction_error']=dict(
                empirical_actual_minus_frozen=mu-pred if mu is not None else None,
                empirical_center_minus_frozen=group['sample_center_minus_frozen_mean'],
                empirical_actual_minus_center=group['center_error']['mean'])
            groups.append(group)
            for p in (1,6,8):
                for h in (range(1,11) if p==1 else (1,)):
                    aa=[r['controllers'][f'p{p}'][f'h{h}'] for r in rr];st=[x for x in aa if x['stable']]
                    row=dict(plant=name,B=B,p=p,h=h,n=200,stable=len(st),unstable=sum(x.get('status')=='unstable' for x in aa),
                        failures=sum(x.get('status') in ('fit_failed','evaluation_failed') for x in aa),J=stats([x['J'] for x in st]),D=stats([x['D'] for x in st]),
                        rho=stats([x['rho'] for x in aa if x.get('rho') is not None]))
                    if p in PS:
                        diag=[fs[name,B,p,rep] for rep in range(200)]
                        ce=[x for x in diag if 'center' in x];valid=[x for x in diag if x['available']]
                        row.update(population=pmeans[name,B,p],center=stats([x['center'] for x in ce]),
                            component_means={k:stats([x[k] for x in ce]) for k in FIELDS},
                            gram_pass=sum(x.get('gram_gate',False) for x in diag),stability_gate_pass=sum(x.get('stability_gate',False) for x in diag),
                            radius=stats([x['bound'] for x in valid]),center_error=stats([x['signed_center_error'] for x in diag if 'signed_center_error' in x]),
                            remainder_parts={k:stats([x[k] for x in valid]) for k in ('remainder_linear','remainder_covariance','remainder_quadratic')})
                    performance.append(row)
            for p in PS:
                aa=[r['controllers'][f'p{p}']['h1'] for r in rr]
                for h in range(1,11):baseline.append(dict(plant=name,B=B,repair_p=p,comparator_h=h,kind='fixed_execution',**compare(aa,[r['controllers']['p1'][f'h{h}'] for r in rr])))
                bb=[]
                for r in rr:
                    cand=[r['controllers']['p1'][f'h{h}'] for h in range(1,11)];st=[x for x in cand if x['stable']]
                    bb.append(min(st,key=lambda x:x['J']) if st else dict(stable=False,status='unstable'))
                baseline.append(dict(plant=name,B=B,repair_p=p,comparator_h=None,kind='auditor_best_execution',**compare(aa,bb)))
    checks=dict(experimental_rows=len(rows),fit_diagnostics=len(fits),paired_diagnostics=len(paired),cells=len(groups),
        max_moment_reconstruction_error=maxmoment,maximum_remainder_violation=maxcontain,
        prediction_hash_unchanged=sha(predpath)==release['population_prediction_sha256'],
        release_hash=sha(ROOT/'experiment_release.json'),failures=failures)
    dump('paired_summary.json',groups);dump('performance_summary.json',performance);dump('baseline_comparisons.json',baseline);dump('analysis_checks.json',checks)
    note=['# Step 12I: frozen paired predictions versus held-out learned controllers','',
        'The project goal remains execution versus learned history repair. This is a bounded predictive test of the history-fitting cost, not a new optimal-history problem. All population predictions were fixed before held-out training. There are200 independent trajectories per plant at five unused prefix budgets; p6 and p8 share data, with p1h1..10 retained as execution comparators.','',
        '## Primary paired results','',
        '| Plant | B | Frozen surrogate mean gap | Observed mean gap | Descriptive SE | p8 wins | Finite sign certificates p8 / p6 |','|---|---:|---:|---:|---:|---:|---:|']
    for x in groups:
        s=x['jointly_stable_gap_descriptive'];note.append(f"| {x['plant']} | {x['B']} | {x['population_prediction']['predicted_surrogate_mean_gap']:.10g} | {s['mean']:.10g} | {s['se']:.4g} | {x['wins']}/200 | {x['certificate_higher_history']} / {x['certificate_lower_history']} |")
    note+=['','Positive gaps favor p6; negative gaps favor p8. Exact binomial intervals allocate alpha=.005 percell, covering allten win probabilities jointly at least95%. These intervals are not intervals for mean cost. All descriptive means are over explicitly finite evaluated cases; zero observed instability is not proof of finite unconditional expected stationary cost.','',
        'The quadratic surrogate mean retains inverse-Gram, planner, covariance and energy effects. Its expectation is exact for that polynomial in sample moments, not for the nonlinear fitted controller. Finite per-fit intervals separately use the explicit stability gate and remainder. They may abstain; retrospective exact costs are used only to check their validity.','',
        '## Shared data and uncertainty','']
    for name in NAMES:
        gg=[x for x in groups if x['plant']==name]
        note.append(f"* {name}: paired linear variance / independent-variance sum ranges {min(x['population_prediction']['variance_ratio_to_independent'] for x in gg):.6g} to {max(x['population_prediction']['variance_ratio_to_independent'] for x in gg):.6g}. This affects uncertainty, not the difference of marginal surrogate means.")
    note+=['','## Scope','',
        'Baseline comparisons are descriptive. An auditor-selected minimum over p1h1..10 uses true cost and is not a data-only selector. No coefficient was fitted to these held-out cost curves, no extra budget sweep was added, and no failed gate or unstable fit was discarded. Successful mean prediction and a useful finite sign certificate are distinct achievements. Generic curvature-weighted learning risk is already established in related literature.']
    (HERE/'results_note.md').write_text('\n'.join(note)+'\n')
    sources=[Path(__file__),ROOT/'protocol.json',ROOT/'experiment_release.json',predpath,ROOT/'statistics/population_means.json',
        ROOT/'theory/paired_expansion.py',ROOT/'experiment/learned_performance.jsonl',BASE/'mpc_step12g/population/population_constants.json']
    dump('source_manifest.json',{str(p.relative_to(ROOT.parent)):sha(p) for p in sources})
    print(json.dumps(checks),flush=True)
    if failures:raise AssertionError(failures)

if __name__=='__main__':main()
