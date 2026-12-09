"""Paired intervention summaries; no controller fitting or selection occurs here.

Run after experiment/run_step11.py. Independent training replicates are the
sampling units. Confidence intervals concern training-law event frequencies,
not the correctness of a deployment-time data-only certificate.
"""
from pathlib import Path
import csv
import json
import hashlib
from collections import Counter
import numpy as np
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / 'experiment'


def ci(k, n, alpha=.05):
    return [0. if k == 0 else float(beta.ppf(alpha/2, k, n-k+1)),
            1. if k == n else float(beta.ppf(1-alpha/2, k+1, n-k))]


def describe(x):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return None
    q = np.quantile(x, [.05, .25, .5, .75, .95])
    return dict(n=len(x), mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x)>1 else None,
                q05=float(q[0]), q25=float(q[1]), median=float(q[2]), q75=float(q[3]), q95=float(q[4]),
                min=float(x.min()), max=float(x.max()))


def summarize_cell(rows, multiplicity):
    n = len(rows)
    counts = {s:0 for s in ['chunk_wins','repair_wins','numerical_tie','repair_unstable','chunk_unstable','both_unstable']}
    counts.update(Counter(r['pair_status'] for r in rows))
    both = [r for r in rows if r['Gamma'] is not None]
    k = counts['chunk_wins'] + counts['repair_unstable']
    result = dict(case=rows[0]['case'], group=rows[0]['group'], N=rows[0]['N'], n=n,
        counts=counts, both_stable=len(both), chunk_preferable_count=k,
        chunk_preferable_pointwise_CP95=ci(k,n),
        chunk_preferable_simultaneous_CP95_over_48_cells=ci(k,n,.05/multiplicity),
        finite_chunk_win_count=counts['chunk_wins'], finite_chunk_win_pointwise_CP95=ci(counts['chunk_wins'],n),
        repair_below_B2=sum(r['repair_below_B2'] for r in rows),
        gap_on_both_stable=describe([r['Gamma'] for r in both]),
        percent_reduction_from_short_h2_by_repair_on_both_stable=describe([
            100*r['Gamma']/r['controllers']['short']['h2']['J'] for r in both]),
        controllers={})
    joint_strict = 0
    joint_with_instability = 0
    allfour_strict = 0
    four_winners = Counter()
    for r in rows:
        c = r['controllers']
        target = c['short']['h2']
        others = [c['short']['h1'], c['repair']['h1']]
        if target['stable']:
            tol = 1e-9*max([1.,target['J']]+[v['J'] for v in others if v['stable']])
            win = all(not v['stable'] or target['J'] < v['J']-tol for v in others)
            joint_with_instability += win
            joint_strict += win and all(v['stable'] for v in others)
        options = {f'{m}_{h}':c[m][h] for m in ['short','repair'] for h in ['h1','h2']}
        valid = {key:v['J'] for key,v in options.items() if v['stable']}
        if not valid:
            four_winners['none_stable'] += 1
        else:
            best = min(valid, key=valid.get)
            tol = 1e-9*max(1.,max(abs(x) for x in valid.values()))
            near = [key for key,x in valid.items() if x-valid[best] <= tol]
            four_winners[best if len(near)==1 else 'numerical_tie'] += 1
            allfour_strict += len(near)==1 and best=='short_h2' and len(valid)==4
    result.update(chunk_beats_baseline_and_repair_all3_stable=joint_strict,
        chunk_beats_baseline_and_repair_including_instability=joint_with_instability,
        chunk_beats_baseline_and_repair_pointwise_CP95=ci(joint_strict,n),
        chunk_beats_baseline_and_repair_simultaneous_CP95_over_48_cells=ci(joint_strict,n,.05/multiplicity),
        short_h2_strict_best_all4_stable=allfour_strict,
        best_of_four_counts=dict(four_winners))
    for method in ['short','repair']:
        result['controllers'][method] = {}
        for h in ['h1','h2']:
            costs = [r['controllers'][method][h] for r in rows]
            stable = [c for c in costs if c['stable']]
            result['controllers'][method][h] = dict(stable=len(stable), unstable=n-len(stable),
                cost_on_stable=describe([c['J'] for c in stable]),
                decision_penalty_on_stable=describe([c['D'] for c in stable]),
                largest_rho=float(max(c['rho'] for c in costs)))
        eligible = [r['controllers'][method] for r in rows if all(r['controllers'][method][h]['stable'] for h in ['h1','h2'])]
        ds = [r['h2']['J']-r['h1']['J'] for r in eligible]
        wins = sum(r['h2']['J']-r['h1']['J'] < -1e-9*max(1,abs(r['h2']['J']),abs(r['h1']['J'])) for r in eligible)
        result['controllers'][method]['within_history_both_stable'] = len(eligible)
        result['controllers'][method]['h2_wins_within_history'] = wins
        result['controllers'][method]['within_history_gap'] = describe(ds)
    if len(both)>1:
        x = np.array([r['controllers']['short']['h2']['J'] for r in both])
        y = np.array([r['controllers']['repair']['h1']['J'] for r in both])
        vs,vr,cov = float(np.var(x,ddof=1)),float(np.var(y,ddof=1)),float(np.cov(x,y)[0,1])
        vg = float(np.var(x-y,ddof=1))
        result['paired_training_variation'] = dict(var_short=vs,var_repair=vr,covariance=cov,
            correlation=float(np.corrcoef(x,y)[0,1]), var_gap=vg,
            variance_sum_without_covariance=vs+vr, identity_residual=vg-(vs+vr-2*cov),
            ratio_gap_to_unpaired_variance=vg/(vs+vr))
    return result


def main():
    protocol = json.loads((EXP/'protocol_step11.json').read_text())
    rows = [json.loads(line) for line in (EXP/'step11_raw.jsonl').read_text().splitlines()]
    pop = json.loads((EXP/'step11_population.json').read_text())
    cases = [c['name'] for c in protocol['configs']]
    Ns = protocol['training_windows']
    multiplicity = len(cases)*len(Ns)
    assert len(rows)==len(cases)*len(Ns)*protocol['replications']
    assert len(set((r['case'],r['rep'],r['N']) for r in rows))==len(rows)
    cells = [summarize_cell([r for r in rows if r['case']==case and r['N']==N],multiplicity)
             for case in cases for N in Ns]
    totals=[]
    for group in ['all','delayed_reference','reciprocal_coupled']:
        for N in Ns:
            rr = [r for r in rows if r['N']==N and (group=='all' or r['group']==group)]
            cc = Counter(r['pair_status'] for r in rr)
            totals.append(dict(group=group,N=N,n=len(rr),counts=dict(cc),
                repair_below_B2=sum(r['repair_below_B2'] for r in rr),
                strict_chunk_remedy_all3_stable=sum(c['chunk_beats_baseline_and_repair_all3_stable'] for c in cells
                    if c['N']==N and (group=='all' or c['group']==group)),
                best_of_four_counts=dict(sum((Counter(c['best_of_four_counts']) for c in cells
                    if c['N']==N and (group=='all' or c['group']==group)),Counter())),
                controller_instabilities={f'{m}_{h}':sum(not r['controllers'][m][h]['stable'] for r in rr)
                    for m in ['short','repair'] for h in ['h1','h2']},
                note='Descriptive total across different plants; not an iid binomial sample.'))
    violations=[]
    for r in rows:
        if r['repair_below_B2'] and r['pair_status'] in ('chunk_wins','repair_unstable','both_unstable'):
            violations.append([r['case'],r['N'],r['rep'],r['pair_status']])
    popsummary=[]
    for r in pop:
        rec=dict(case=r['case'],Jstar=r['Jstar'],B2=r['B2'])
        for planner in ['standard','corrected']:
            rec[planner]=dict(r[planner])
            rec[planner]['costs']={f'{method}_{h}':r['methods'][method][planner][h]['J']
                                  for method in ['short','repair'] for h in ['h1','h2']}
        popsummary.append(rec)
    variance_max=max(abs(c['paired_training_variation']['identity_residual']) for c in cells)
    out=dict(scope='Paired training-law numerical experiment; oracle evaluation only.',
        source_sha256={n:hashlib.sha256((EXP/n).read_bytes()).hexdigest()
            for n in ['protocol_step11.json','step11_raw.jsonl','step11_population.json']},
        n_cells=multiplicity,cells=cells,descriptive_totals=totals,population=popsummary,
        checks=dict(unique_rows=len(rows),repair_floor_observed_contradictions=violations,
            max_paired_variance_identity_residual=variance_max),
        uncertainty_note='Pointwise CP intervals are exact for each fixed training-law event. Supplementary Bonferroni intervals jointly cover the 48 primary cross-comparison event probabilities with at least 95% confidence. The additional baseline-qualified event was examined after the primary run and remains exploratory; its reported intervals do not establish a preregistered confirmatory discovery. Neither interval type is a confidence set for a deployed controller gap, nor conditional certificate accuracy. Nested N may be dependent; Bonferroni does not require independence across cells.')
    (HERE/'step11_analysis.json').write_text(json.dumps(out,indent=2)+'\n')
    tab=[]
    for c in cells:
        d=dict(case=c['case'],N=c['N'],replicates=c['n'],both_stable=c['both_stable'],**c['counts'],
            repair_below_B2=c['repair_below_B2'],
            strict_chunk_remedy_all3_stable=c['chunk_beats_baseline_and_repair_all3_stable'],
            strict_chunk_remedy_CP95_lower=c['chunk_beats_baseline_and_repair_pointwise_CP95'][0],
            strict_chunk_remedy_CP95_upper=c['chunk_beats_baseline_and_repair_pointwise_CP95'][1],
            paired_gap_median=c['gap_on_both_stable']['median'],
            paired_gap_q05=c['gap_on_both_stable']['q05'],paired_gap_q95=c['gap_on_both_stable']['q95'],
            chunk_preferable_CP95_lower=c['chunk_preferable_pointwise_CP95'][0],
            chunk_preferable_CP95_upper=c['chunk_preferable_pointwise_CP95'][1],
            chunk_preferable_simultaneous95_lower=c['chunk_preferable_simultaneous_CP95_over_48_cells'][0],
            chunk_preferable_simultaneous95_upper=c['chunk_preferable_simultaneous_CP95_over_48_cells'][1])
        for m in ['short','repair']:
            for h in ['h1','h2']:
                v=c['controllers'][m][h]
                d[f'{m}_{h}_stable']=v['stable'];d[f'{m}_{h}_cost_median_on_stable']=v['cost_on_stable']['median']
        tab.append(d)
    with (HERE/'step11_all_48_cells.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(tab[0]));w.writeheader();w.writerows(tab)
    plot(cells,cases,Ns)
    write_findings(out)
    print(json.dumps(dict(rows=len(rows),cells=len(cells),checks=out['checks'],totals=totals),indent=2))


def plot(cells,cases,Ns):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(9,6.8),sharex=True,sharey=True)
    colors=['#1565A7','#D2691E','#15806A']
    groups=[('Delayed observation reference',cases[:3],['Beneficial','Harmful','Near tie'])]
    for a in [.3,.65,.85]:
        groups.append((f'Coupled states: persistence a = {a:g}',
            [f'coupled_a{a:g}_v{v:g}' for v in [.1,1,10]],[f'Observation noise V = {v:g}' for v in [.1,1,10]]))
    for ax,(title,names,labels) in zip(axes.flat,groups):
        for name,label,color in zip(names,labels,colors):
            rr=[next(c for c in cells if c['case']==name and c['N']==N) for N in Ns]
            y=np.array([r['chunk_preferable_count']/r['n'] for r in rr]);bounds=np.array([r['chunk_preferable_pointwise_CP95'] for r in rr])
            joint=np.array([r['chunk_beats_baseline_and_repair_all3_stable']/r['n'] for r in rr])
            ax.plot(Ns,y,marker='o',lw=1.7,ms=4,color=color,label=label)
            ax.fill_between(Ns,bounds[:,0],bounds[:,1],color=color,alpha=.11,lw=0)
            ax.plot(Ns,joint,ls=':',lw=1.7,marker='s',ms=3,color=color)
        ax.set_xscale('log',base=2);ax.set_xticks(Ns,[str(n) for n in Ns]);ax.set_ylim(-.035,1.035)
        ax.set_title(title,fontsize=11,loc='left');ax.grid(axis='y',alpha=.2)
        ax.legend(frameon=False,fontsize=8,loc='upper right')
    for ax in axes[:,0]:ax.set_ylabel('Training replicate fraction')
    for ax in axes[1,:]:ax.set_xlabel('Training windows N')
    fig.suptitle('Beating repair does not imply a benefit from longer execution',fontsize=13,x=.07,ha='left',y=.99)
    fig.text(.07,.012,'Solid: short h=2 preferred to repair h=1 (stable beats unstable). Shading: pointwise 95% intervals.\nDotted: short h=2 also beats unchanged short h=1, with all three stable. H=10 throughout.',fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.96],h_pad=2)
    fig.savefig(HERE/'step11_intervention_probability.png',dpi=180)
    fig.savefig(HERE/'step11_intervention_probability.pdf')
    plt.close(fig)


def write_findings(o):
    lines=['# Step 11 paired analysis','',
        'The target is the actual learned cross-controller gap Gamma = J(short history, h=2) - J(repaired history, h=1). Positive values favor repair. H=10 is fixed; the repair adds three observations and three actual past inputs. All fits use common raw trajectories and eligible windows.','',
        '## Population comparisons','',
        '| Case | Short h1 | Short h2 | Repair h1 | Gamma | Repair D / B2 |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in o['population']:
        s=r['standard'];c=s['costs'];lines.append(f"| {r['case']} | {c['short_h1']:.6f} | {c['short_h2']:.6f} | {c['repair_h1']:.6f} | {s['Gamma']:.6f} | {s['repair_D']/r['B2']:.4g} |")
    lines += ['', 'All 12 standard population repairs satisfy D_repair,1 < B2. The same condition holds for the separately evaluated Riccati-corrected population comparisons. The condition is sufficient, not necessary. These quantities use the true plant as an auditor; they are not a data-only certificate.','',
        '## Finite data','',
        '| Group | N | Finite chunk wins | Finite repair wins | Repair unstable only | Chunk unstable only | Both unstable | Repair below B2 | Strict chunk remedy |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in o['descriptive_totals']:
        if r['group']=='all':continue
        c=r['counts'];lines.append(f"| {r['group']} | {r['N']} | {c.get('chunk_wins',0)} | {c.get('repair_wins',0)} | {c.get('repair_unstable',0)} | {c.get('chunk_unstable',0)} | {c.get('both_unstable',0)} | {r['repair_below_B2']} / {r['n']} | {r['strict_chunk_remedy_all3_stable']} |")
    lines += ['', 'The strict chunk remedy event requires short h2 to beat both short h1 and repair h1, with all three controllers stable. This is a more relevant test of changing execution than Gamma alone. It is a supplementary diagnostic computed from the prespecified full two by two experiment, without refitting or choosing a new plant.']
    lines += ['', 'These totals pool distinct plants and are descriptive, not an iid binomial sample. The 48 individual cells and their pointwise and supplementary simultaneous intervals are retained in the CSV and JSON.','',
        '## Prespecified representative new case: a=0.85, V=1','',
        '| N | Stable pair | Chunk wins | Repair wins | Median Gamma | Median short h2 cost | Median repair h1 cost | Repair below B2 |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for c in o['cells']:
        if c['case']!='coupled_a0.85_v1':continue
        lines.append(f"| {c['N']} | {c['both_stable']} / {c['n']} | {c['counts']['chunk_wins']} | {c['counts']['repair_wins']} | {c['gap_on_both_stable']['median']:.6f} | {c['controllers']['short']['h2']['cost_on_stable']['median']:.6f} | {c['controllers']['repair']['h1']['cost_on_stable']['median']:.6f} | {c['repair_below_B2']} / {c['n']} |")
    ratios=[c['paired_training_variation']['ratio_gap_to_unpaired_variance'] for c in o['cells']]
    maximum=max(o['cells'],key=lambda c:c['chunk_beats_baseline_and_repair_all3_stable'])
    lines += ['', '## Critical baseline qualification','',
        f"No tested cell has an observed majority for the strict chunk remedy event. Its largest count is {maximum['chunk_beats_baseline_and_repair_all3_stable']}/{maximum['n']} in {maximum['case']} at N={maximum['N']}. This differs from merely beating the repaired controller.", '',
        'For a=0.3,V=10,N=64, short h2 beats repair h1 in 186/200 fits, but beats both repair h1 and unchanged short h1 in 80/200. Thus the conspicuous low-data cross-controller advantage largely reflects the smaller predictor/history choice; it is not evidence of a reliable chunk-specific advantage. All four controller costs and winner counts are preserved for this reason.', '',
        '| N | Best: short h1 | Best: short h2 | Best: repair h1 | Best: repair h2 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for r in o['descriptive_totals']:
        if r['group']!='all':continue
        c=r['best_of_four_counts']
        lines.append(f"| {r['N']} | {c.get('short_h1',0)} | {c.get('short_h2',0)} | {c.get('repair_h1',0)} | {c.get('repair_h2',0)} |")
    lines += ['', 'At N=8192, repair h1 beats short h2 in all 2400 pairs, but is best among all four candidates in 2395. In the remaining five fits, unchanged short h1 has the lowest cost. Best-of-four selection here is an auditor diagnostic, not an implemented data-only rule.']
    lines += ['', '## Uncertainty and checks','',
        f"The sample identity var(Gamma)=var(J_short)+var(J_repair)-2cov(J_short,J_repair) holds to maximum absolute residual {o['checks']['max_paired_variance_identity_residual']:.3g}. Across cells, the ratio of paired variance to the sum of marginal variances ranges from {min(ratios):.3g} to {max(ratios):.3g}; this is an empirical diagnostic on both-stable pairs, not a bound.", '',
        f"There are {len(o['checks']['repair_floor_observed_contradictions'])} observed contradictions of the repair-below-B2 implication. The complete numerical validation is owned by the separate validation module, not inferred from this summary.", '',
        o['uncertainty_note'], '',
        'No unconditional finite expectation of the learned stationary cost is claimed. Costs and gap quantiles are conditional on the displayed stability subset. Training trajectories are dependent within a replicate; only the 200 independently seeded replicates provide iid units for event-frequency intervals.','']
    (HERE/'step11_findings.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
