"""Prespecified matched performance and retrospective signed cost attribution.

All controller fitting is separate. This module uses the plant only for audit.
Exact primary Clopper--Pearson intervals cover unconditional per-seed win
probabilities, with Bonferroni allocation over the two primary contrasts.
"""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,sys,hashlib
import numpy as np
from scipy.linalg import block_diag,solve_discrete_lyapunov
from scipy.stats import beta
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
OLD=next(p for p in (ROOT.parent/'research_step12g',ROOT.parent/'mpc_step12g') if p.exists())
BASE=OLD/'baseline' if (OLD/'baseline/mpc_step11').exists() else ROOT.parent
sys.path.insert(0,str(ROOT/'theory'));import signed_diagnostics as sd
sys.path.insert(0,str(BASE/'mpc_step11/experiment'));import step11_core as core
BUDGETS=(8192,380000,1620000)
NAMES=('coupled_a0.85_v1','coupled_a0.85_v10')
FIELDS=('score','gram_signed','planner_signed','linear_action','covariance_signed','quadratic','change')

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
    var=float(np.var(a,ddof=1)) if len(a)>1 else None
    return dict(n=len(a),mean=float(np.mean(a)),se=float(np.sqrt(var/len(a))) if var is not None else None,median=float(np.median(a)),minimum=float(min(a)),maximum=float(max(a)),q05=float(np.quantile(a,.05)),q95=float(np.quantile(a,.95)),variance=var)

def paired(a,b,alpha=None):
    # a-b; smaller a is win. Every seed remains in win denominator.
    tally=dict(n=len(a),wins=0,losses=0,ties=0,both_unstable=0,a_only_stable=0,b_only_stable=0,both_stable=0)
    gaps=[];successes=[]
    for x,y in zip(a,b):
        sx,sy=bool(x.get('stable',False)),bool(y.get('stable',False));win=False
        if sx and sy:
            tally['both_stable']+=1;gap=x['J']-y['J'];gaps.append(gap)
            tol=1e-10*max(1.,abs(x['J']),abs(y['J']))
            if gap < -tol:tally['wins']+=1;win=True
            elif gap > tol:tally['losses']+=1
            else:tally['ties']+=1
        elif sx:tally['a_only_stable']+=1;tally['wins']+=1;win=True
        elif sy:tally['b_only_stable']+=1;tally['losses']+=1
        else:tally['both_unstable']+=1
        successes.append(win)
    tally['win_fraction']=tally['wins']/tally['n'] if tally['n'] else None
    tally['jointly_stable_gap_descriptive']=stats(gaps)
    if alpha is not None:
        k,n=tally['wins'],tally['n']
        tally['unconditional_win_probability_CP']=[0. if k==0 else float(beta.ppf(alpha/2,k,n-k+1)),1. if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))]
        tally['interval_alpha']=alpha
    return tally

def planner_derivative(G0,F0,E,q):
    Z,U=G0[:,:q],G0[:,q:];dZ,dU=E[:,:q],E[:,q:]
    return -np.linalg.solve(np.eye(U.shape[1])+U.T@U,(dU.T@U+U.T@dU)@F0+dU.T@Z+U.T@dZ)

def main():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    rows=[json.loads(x) for x in (ROOT/'experiment/learned_performance.jsonl').read_text().splitlines()]
    expected={(name,B,r) for name in NAMES for B in BUDGETS for r in range(200)}
    actual={(r['plant'],r['B'],r['rep']) for r in rows}
    if actual!=expected or len(rows)!=1200:raise ValueError('Incomplete or duplicate experimental rows.')
    records={(r['plant'],r['B'],r['rep']):r for r in rows}
    pop=json.loads((OLD/'population/population_constants.json').read_text())
    anatomy={(r['plant'],r['p']):r for r in json.loads((OLD/'population/history_anatomy.json').read_text())}
    bounds={(r['plant'],r['raw_budget_label'],r['p']):r for r in json.loads((OLD/'statistics/history_confidence_results.json').read_text())}
    configs={c['name']:c for c in core.plants()}
    geom={k:sd.geometry(v) for k,v in pop.items()}
    Xis={(name,p):core.augmented(configs[name],p,include_oracle=True)['Xi'] for name in NAMES for p in range(1,9)}
    diagnostics=[];failures=[];maxscoremap=0.;maxd=0.;maxdec=0.;maxnom=0.;maxnorm=0.
    for ci,name in enumerate(NAMES):
        for rep in range(200):
            z=np.load(ROOT/'experiment/replicates'/f'c{ci}_r{rep:03d}.npz')
            for bi,B in enumerate(BUDGETS):
                row=records[name,B,rep]
                for p in range(1,9):
                    key=f'{name}_p{p}';c=pop[key];g=geom[key]
                    actualc=row['controllers'][f'p{p}']['h1']
                    base=dict(plant=name,rep=rep,B=B,p=p,n_windows=B+4-p)
                    if not actualc['stable']:
                        diagnostics.append(dict(**base,stable=False,unavailable_reason='unstable_fit'));continue
                    G=np.asarray(z[f'G_p{p}'][bi]);F=np.asarray(z[f'F_p{p}'][bi]);scatter=np.asarray(z[f'scatter_p{p}'][bi])
                    G0=np.asarray(c['population']['G']);F0=np.asarray(c['population']['F']);q=2*p-1;d=q+10;N=B+4-p
                    df=F[:1]-F0[:1]
                    dec=sd.decompose(c,df,Xis[name,p],prepared=g)
                    if not dec['stable']:failures.append(dict(**base,kind='augmented_stability_mismatch'));continue
                    gram=scatter[:d,:d];cross=scatter[d:,:d]
                    Sig=block_diag(np.asarray(c['Gamma']),np.eye(10))
                    scoreE=np.linalg.solve(Sig,((cross-G0@gram)/N).T).T
                    # Raw coordinates give exactly the normalized j vec(C_N).
                    fitlin=float((g['gradient']@planner_derivative(G0,F0,G-G0,q)[:1].T).item())
                    score=float((g['gradient']@planner_derivative(G0,F0,scoreE,q)[:1].T).item())
                    dec.update(score=score,gram_signed=fitlin-score,planner_signed=dec['linear_action']-fitlin)
                    dec['five_term_error']=abs(dec['change']-sum(dec[k] for k in ('score','gram_signed','planner_signed','covariance_signed','quadratic')))
                    dec['physical_cost_identity_error']=abs(dec['Dhat']-actualc['D'])
                    dec['nominal_cost_identity_error']=abs(dec['D0']-anatomy[name,p]['D0'])
                    dec['empirical_score_identity_error']=float(np.max(abs(scoreE-(G-G0)@(gram/N)@np.linalg.inv(Sig))))
                    dec.update(actual_J=actualc['J'],actual_D=actualc['D'])
                    maxd=max(maxd,dec['physical_cost_identity_error']);maxdec=max(maxdec,dec['five_term_error']);maxnom=max(maxnom,dec['nominal_cost_identity_error']);maxnorm=max(maxnorm,dec['empirical_score_identity_error'])
                    for f in ('physical_cost_identity_error','five_term_error','nominal_cost_identity_error','empirical_score_identity_error'):
                        if dec[f]>1e-9:failures.append(dict(**base,kind=f,error=dec[f]))
                    if dec['quadratic'] < -1e-12:failures.append(dict(**base,kind='negative_quadratic',value=dec['quadratic']))
                    diagnostics.append(dict(**base,**dec))
            if rep%50==0:print('ATTRIBUTION',name,rep,flush=True)
    with (HERE/'signed_diagnostics.jsonl').open('w') as f:
        for r in diagnostics:f.write(json.dumps(serial(r),separators=(',',':'),allow_nan=False)+'\n')
    diag={(r['plant'],r['B'],r['p'],r['rep']):r for r in diagnostics}
    performance=[];components=[];comparisons=[];primary=[];coverage=[]
    for name in NAMES:
        for B in BUDGETS:
            rr=[records[name,B,r] for r in range(200)]
            for p in range(1,9):
                aa=[r['controllers'][f'p{p}']['h1'] for r in rr];stable=[x for x in aa if x['stable']]
                dd=[diag[name,B,p,r] for r in range(200) if diag[name,B,p,r]['stable']]
                bd=bounds[name,B,p]
                perf=dict(plant=name,B=B,p=p,h=1,n=200,stable=len(stable),unstable=200-len(stable),J=stats([x['J'] for x in stable]),D=stats([x['D'] for x in stable]),rho=stats([x['rho'] for x in aa]),D0=anatomy[name,p]['D0'],U=bd['U'],B2=bd['B2'],bound_allowance=bd['total_allowance'],bound_upper=bd['decision_penalty_upper'],bound_available=bd['decision_penalty_upper'] is not None,population_upper_slack=bd['U']-anatomy[name,p]['D0'] if bd['U'] is not None else None,empirically_below_B2=sum(x['D']<bd['B2'] for x in stable))
                performance.append(perf)
                comp=dict(plant=name,B=B,p=p,n_stable=len(dd),fields={k:stats([x[k] for x in dd]) for k in FIELDS},score_variance_theory=bd['exact_scalar_score_variance'],bound_allowance=bd['total_allowance'],bound_components={k:bd[k] for k in ('scalar_score_bound','scalar_gram_correction','planner_remainder','cost_cross_remainder','cost_energy_remainder')})
                comp['score_empirical_variance_over_exact']=comp['fields']['score']['variance']/bd['exact_scalar_score_variance'] if len(dd)>1 and bd['exact_scalar_score_variance']>0 else None
                comp['abs_learning_excess']=stats([abs(x['change']) for x in dd]);comp['abs_nonlinear_cost_remainder']=stats([abs(x['covariance_signed']+x['quadratic']) for x in dd]);comp['abs_score']=stats([abs(x['score']) for x in dd])
                comp['bound_allowance_over_abs_excess_q95']=bd['total_allowance']/comp['abs_learning_excess']['q95'] if bd['total_allowance'] is not None and comp['abs_learning_excess']['q95'] else None
                comp['sum_empirical_signed_means']=sum(comp['fields'][k]['mean'] for k in ('score','gram_signed','planner_signed','covariance_signed','quadratic')) if dd else None
                components.append(comp)
                for h in range(1,11):
                    bb=[r['controllers']['p1'][f'h{h}'] for r in rr]
                    comparisons.append(dict(plant=name,B=B,kind='repair_vs_unchanged_or_execution',p_a=p,h_a=1,p_b=1,h_b=h,**paired(aa,bb)))
                best=[]
                for r in rr:
                    options=[r['controllers']['p1'][f'h{h}'] for h in range(1,11)]
                    st=[x for x in options if x['stable']]
                    best.append(min(st,key=lambda x:x['J']) if st else dict(stable=False,J=None))
                comparisons.append(dict(plant=name,B=B,kind='repair_vs_auditor_best_p1_h1_to10',p_a=p,h_a=1,**paired(aa,best)))
            for h in range(2,11):
                aa=[r['controllers']['p1'][f'h{h}'] for r in rr];stable=[x for x in aa if x['stable']]
                performance.append(dict(plant=name,B=B,p=1,h=h,n=200,stable=len(stable),unstable=200-len(stable),J=stats([x['J'] for x in stable]),D=stats([x['D'] for x in stable]),rho=stats([x['rho'] for x in aa])))
            contrasts=[(p+1,p) for p in range(1,8)]
            if name==NAMES[0]:contrasts.append((8,6))
            for pa,pb in contrasts:
                aa=[r['controllers'][f'p{pa}']['h1'] for r in rr];bb=[r['controllers'][f'p{pb}']['h1'] for r in rr]
                isprimary=B==1620000 and pa==8 and pb==(6 if name==NAMES[0] else 7)
                out=dict(plant=name,B=B,kind='paired_history',p_a=pa,p_b=pb,h=1,primary=isprimary,nominal_gap=anatomy[name,pa]['D0']-anatomy[name,pb]['D0'],**paired(aa,bb,.025 if isprimary else None))
                jointly=[r for r in range(200) if diag[name,B,pa,r]['stable'] and diag[name,B,pb,r]['stable']]
                out['learning_excess_gap']=stats([diag[name,B,pa,r]['change']-diag[name,B,pb,r]['change'] for r in jointly])
                out['component_gaps']={k:stats([diag[name,B,pa,r][k]-diag[name,B,pb,r][k] for r in jointly]) for k in FIELDS}
                out['bound_gap']=bounds[name,B,pa]['decision_penalty_upper']-bounds[name,B,pb]['decision_penalty_upper'] if bounds[name,B,pa]['decision_penalty_upper'] is not None and bounds[name,B,pb]['decision_penalty_upper'] is not None else None
                comparisons.append(out)
                if isprimary:primary.append(out)
            avail=[p for p in range(1,9) if bounds[name,B,p]['decision_penalty_upper'] is not None]
            coverage.append(dict(plant=name,B=B,available_histories=avail,n=200,any_bound_violation=sum(any(not records[name,B,r]['controllers'][f'p{p}']['h1']['stable'] or records[name,B,r]['controllers'][f'p{p}']['h1']['D']>bounds[name,B,p]['decision_penalty_upper']+1e-10 for p in avail) for r in range(200)),meaning='Empirical audit only; empty set means no finite bound, not successful coverage.'))
    empirical_minima=[]
    for name in NAMES:
        for B in BUDGETS:
            pp=[x for x in performance if x['plant']==name and x['B']==B and x['h']==1]
            stableall=[x for x in pp if x['stable']==200]
            bp=[x for x in pp if x.get('bound_upper') is not None]
            empirical_minima.append(dict(plant=name,B=B,descriptive_smallest_mean_history=min(stableall,key=lambda x:x['D']['mean'])['p'] if stableall else None,smallest_mean_D=min(x['D']['mean'] for x in stableall) if stableall else None,bound_minimum_history=min(bp,key=lambda x:x['bound_upper'])['p'] if bp else None,interpretation='Descriptive comparison of eight trained histories, not selected-history generalization or population-optimality claim.'))
    checks=dict(expected_rows=1200,actual_rows=len(rows),expected_repair_fits=9600,diagnosed_repair_fits=len(diagnostics),primary_comparison_count=len(primary),max_physical_cost_identity_error=maxd,max_five_term_error=maxdec,max_nominal_identity_error=maxnom,max_raw_score_identity_error=maxnorm,failures=failures)
    dump('primary_comparisons.json',primary);dump('performance_summary.json',performance);dump('component_summary.json',components);dump('paired_comparisons.json',comparisons);dump('bound_audit.json',coverage);dump('empirical_minima.json',empirical_minima);dump('analysis_checks.json',checks)
    note=['# Step12H empirical matched history comparison','', 'The experiment tests the Step12G upper-bound turn with newly trained full multistep predictors. Every comparison shares its exploration trajectory, raw prefix and horizon H=10. There are 200 independent training trajectories per plant and three prefix budgets. Exact stationary costs remove rollout noise; the remaining randomness is training.','', '## Prespecified primary results','']
    for x in primary:
        s=x['jointly_stable_gap_descriptive'];note.append(f"* {x['plant']}, B={x['B']}, p{x['p_a']} minus p{x['p_b']}: mean cost difference {s['mean']:.12g} (descriptive standard error {s['se']:.5g}); median {s['median']:.12g}; {x['wins']}/{x['n']} longer-history wins; familywise95% CP interval {x['unconditional_win_probability_CP']}. Population gap {x['nominal_gap']:.12g}; mean learning-excess gap {x['learning_excess_gap']['mean']:.12g}; proof upper-bound gap {x['bound_gap']:.12g}.")
    note+=['','## Descriptive history minima','', '| Plant | Raw budget label | Smallest observed mean history | Mean decision penalty | History minimizing sufficient upper bound |','|---|---:|---:|---:|---:|']
    for x in empirical_minima:note.append(f"| {x['plant']} | {x['B']} | {x['descriptive_smallest_mean_history']} | {x['smallest_mean_D']:.10g} | {x['bound_minimum_history']} |")
    note+=['','These empirical minima are descriptive across eight histories. They do not provide a data-only selection rule or a guarantee that a selected history will generalize. Secondary adjacent-history and execution comparisons remain descriptive.','', '## Exact retrospective attribution','', 'For a stable learned repair, actual cost excess over its own population controller is exactly the sum of a regression score, a signed inverse-Gram correction, a signed nonlinear planner correction, a signed stationary-covariance correction, and a nonnegative quadratic action term. The raw-coordinate planner derivative used here is algebraically equivalent to the normalized score in Step12F. All identity checks and component distributions are saved. The covariance and quadratic pieces cannot separately be equated to the two response-bound pieces.','', 'The sufficient confidence bound remains unchanged. Observed sample extrema and quantiles do not prove its coverage or a sharper guarantee. No novel-contribution claim follows from these two systems alone.']
    (HERE/'results_note.md').write_text('\n'.join(note)+'\n')
    manifests=[Path(__file__),ROOT/'protocol.json',ROOT/'theory/signed_diagnostics.py',OLD/'population/population_constants.json',OLD/'population/history_anatomy.json',OLD/'statistics/history_confidence_results.json',ROOT/'experiment/learned_performance.jsonl']
    dump('source_manifest.json',{str(x.relative_to(ROOT.parent)):hashlib.sha256(x.read_bytes()).hexdigest() for x in manifests})
    print(json.dumps(checks),flush=True)
    if failures:raise AssertionError(failures)
if __name__=='__main__':main()
