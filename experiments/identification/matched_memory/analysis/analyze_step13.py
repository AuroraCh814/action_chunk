"""Frozen matched-intervention analysis. No trial or controller is discarded."""
from pathlib import Path
import json, csv, hashlib
import numpy as np
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
ARMS=('reset_h1','reset_h2','carry_h1','carry_h2',
      'bridge_p1_h1','bridge_p1_h2','bridge_p4_h1','bridge_p4_h2')
MATCHED=ARMS[:4]
BUDGETS=(64,256,1024,8192,65536)

def stable(e):
    return e.get('status')=='stable' and e.get('stable') and np.isfinite(e['J'])

def beats(a,b):
    return stable(a) and stable(b) and b['J']-a['J']>1e-9*max(1.,a['J'],b['J'])

def cp(k,n,alpha=.05/60):
    return [float(beta.ppf(alpha/2,k,n-k+1)) if k else 0.,
            float(beta.ppf(1-alpha/2,k+1,n-k)) if k<n else 1.]

def stats(x):
    if len(x)==0:return {'n':0,'mean':None,'median':None,'q10':None,'q90':None,'minimum':None,'maximum':None}
    x=np.asarray(x)
    return dict(n=len(x),mean=float(np.mean(x)),median=float(np.median(x)),
        q10=float(np.quantile(x,.1)),q90=float(np.quantile(x,.9)),minimum=float(np.min(x)),maximum=float(np.max(x)))

def pair(rows,a,b):
    pairs=[(r['controllers'][a],r['controllers'][b]) for r in rows]
    eligible=[(x,y) for x,y in pairs if stable(x) and stable(y)]
    return dict(first=a,second=b,all_trials=len(pairs),both_stable=len(eligible),
        first_strictly_better=sum(beats(x,y) for x,y in pairs),
        second_strictly_better=sum(beats(y,x) for x,y in pairs),
        stable_first_nondeployable_second=sum(stable(x) and not stable(y) for x,y in pairs),
        stable_second_nondeployable_first=sum(stable(y) and not stable(x) for x,y in pairs),
        signed_first_minus_second=stats([x['J']-y['J'] for x,y in eligible]),
        first_relative_improvement_percent=stats([100*(y['J']-x['J'])/y['J'] for x,y in eligible]))

def main():
    path=ROOT/'experiment/learned_performance.jsonl'
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    assert len(rows)==12000
    assert len({(r['case_index'],r['rep'],r['B']) for r in rows})==12000
    names=[r['plant'] for r in sorted(rows,key=lambda x:x['case_index']) if r['rep']==0 and r['B']==64]
    assert len(names)==12
    poprows=json.loads((ROOT/'experiment/population_diagnostics.json').read_text())['rows']
    pops={r['plant']:r for r in poprows}
    cells=[];arm_csv=[];pair_csv=[]
    for name in names:
      for budget in BUDGETS:
        rr=[r for r in rows if r['plant']==name and r['B']==budget]
        assert len(rr)==200
        cell=dict(plant=name,B=budget,n=200,arms={},pairs={},events={})
        for a in ARMS:
            ev=[r['controllers'][a] for r in rr]
            summ=stats([e['J'] for e in ev if stable(e)])
            counts={k:sum(e.get('status')==k for e in ev) for k in ('stable','unstable','fit_failed','evaluation_failed')}
            cell['arms'][a]=dict(status_counts=counts,stable_only_cost=summ)
            arm_csv.append(dict(plant=name,B=budget,arm=a,**counts,**{'cost_'+k:v for k,v in summ.items()}))
        contrasts=[('reset_execution','reset_h2','reset_h1'),('carry_execution','carry_h2','carry_h1'),
            ('carry_vs_reset_chunk','carry_h1','reset_h2'),('carry_vs_reset_replan','carry_h1','reset_h1'),
            ('carry_vs_bridge_p4','carry_h1','bridge_p4_h1'),('carry_vs_bridge_p1_chunk','carry_h1','bridge_p1_h2'),
            ('bridge_p4_vs_p1_chunk','bridge_p4_h1','bridge_p1_h2')]
        for key,a,b in contrasts:
            p=pair(rr,a,b);cell['pairs'][key]=p
            pair_csv.append(dict(plant=name,B=budget,comparison=key,**{k:v for k,v in p.items() if not isinstance(v,dict)},
                **{'gap_'+k:v for k,v in p['signed_first_minus_second'].items()},
                **{'relative_improvement_'+k:v for k,v in p['first_relative_improvement_percent'].items()}))
        joint=0;deploy_joint=0;reversal=0;allfour=0;interaction=[]
        for r in rr:
            e=r['controllers'];r1,r2,c1,c2=[e[k] for k in MATCHED]
            joint+=beats(r2,r1) and beats(r2,c1)
            deploy_joint+=stable(r2) and ((not stable(r1)) or beats(r2,r1)) and ((not stable(c1)) or beats(r2,c1))
            reversal+=beats(r2,r1) and beats(c1,c2) and beats(c1,r2)
            if all(stable(e[k]) for k in MATCHED):
                allfour+=1;interaction.append((c2['J']-c1['J'])-(r2['J']-r1['J']))
        cell['events']=dict(primary_joint_chunk_win=joint,primary_joint_CP95_simultaneous_60=cp(joint,200),
            deployment_joint_chunk_win=deploy_joint,reset_chunk_carry_replan_reversal=reversal,
            all_four_stable=allfour,interaction_carry_gap_minus_reset_gap=stats(interaction))
        # High-data convergence diagnostic: same q20 population controller, not oracle.
        cell['population_relative_cost_error_percent']={a:stats([100*(r['controllers'][a]['J']/pops[name]['models']['q20_population']['controllers'][a]['J']-1)
            for r in rr if stable(r['controllers'][a])]) for a in MATCHED}
        cells.append(cell)
    out=dict(status='all frozen trials analyzed',source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        rows=len(rows),plants=names,budgets=list(BUDGETS),confidence={'primary_event':'reset h2 beats reset h1 and carry h1, all three stable',
        'method':'two-sided Clopper-Pearson with alpha=0.05/60 per cell','family_size':60,
        'coverage':'at least 95% simultaneous coverage of 60 unconditional replicate-event probabilities; no conditional-on-certificate interpretation',
        'other_events':'descriptive only'},cells=cells)
    (HERE/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    for filename,data in [('all_cells_arms.csv',arm_csv),('all_cells_pairs.csv',pair_csv)]:
        with (HERE/filename).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    with (HERE/'all_cells_primary_events.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['plant','B','all_trials','all_four_stable','joint_chunk_wins','joint_lower','joint_upper','deployment_joint_wins','reversal_count'])
        for c in cells:
            e=c['events'];w.writerow([c['plant'],c['B'],200,e['all_four_stable'],e['primary_joint_chunk_win'],*e['primary_joint_CP95_simultaneous_60'],e['deployment_joint_chunk_win'],e['reset_chunk_carry_replan_reversal']])
    make_figure(cells,names,pops)
    write_summary(out,pops)
    print(json.dumps({'cells':len(cells),'max_joint':max((c['events']['primary_joint_chunk_win'],c['plant'],c['B']) for c in cells),
        'primary_joint_by_budget':{b:sum(c['events']['primary_joint_chunk_win'] for c in cells if c['B']==b) for b in BUDGETS}},indent=2))

def make_figure(cells,names,pops):
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'font.family':'DejaVu Sans','pdf.fonttype':42})
    fig=plt.figure(figsize=(12.4,9.1)); gs=GridSpec(2,3,figure=fig,height_ratios=[1,1.5],hspace=.42,wspace=.28)
    colors=['#5B6770','#D55E00','#0072B2','#009E73'];labels=['Reset, h=1','Reset, h=2','Carry, h=1','Carry, h=2']
    selected=['delay_beneficial','coupled_a0.85_v1','coupled_a0.85_v10']
    titles=['Delayed reference','Coupled: a=0.85, V=1','Coupled: a=0.85, V=10']
    for i,(name,title) in enumerate(zip(selected,titles)):
        ax=fig.add_subplot(gs[0,i]);base=pops[name]['models']['q20_population']['controllers']['carry_h1']['J']
        cc=[next(c for c in cells if c['plant']==name and c['B']==b) for b in BUDGETS]
        for a,col,label in zip(MATCHED,colors,labels):
            yy=[100*(c['arms'][a]['stable_only_cost']['median']/base-1) for c in cc]
            ax.plot(BUDGETS,yy,color=col,marker='o',lw=1.8,ms=4,label=label)
            pv=100*(pops[name]['models']['q20_population']['controllers'][a]['J']/base-1)
            ax.axhline(pv,color=col,lw=.8,ls=':',alpha=.6)
        ax.set_xscale('log',base=2);ax.set_xticks(BUDGETS,['64','256','1,024','8,192','65,536'],rotation=25)
        ax.set_title(title);ax.set_xlabel('Budget B (raw length B + 13)');ax.grid(alpha=.18)
        ax.axhline(0,color='#333',lw=.5)
        if i==0:ax.set_ylabel('Median cost above population carry h=1 (%)')
    handles,labs=fig.axes[0].get_legend_handles_labels();fig.legend(handles,labs,ncol=4,loc='upper center',bbox_to_anchor=(.51,.987),frameon=False)
    ax=fig.add_subplot(gs[1,:]);data=np.array([[next(c for c in cells if c['plant']==n and c['B']==b)['events']['primary_joint_chunk_win'] for b in BUDGETS] for n in names])
    im=ax.imshow(data,aspect='auto',vmin=0,vmax=200,cmap='Blues')
    display=[n.replace('delay_','Delayed: ').replace('coupled_a','Coupled: a=').replace('_v',', V=') for n in names]
    ax.set_yticks(range(12),display);ax.set_xticks(range(5),['64','256','1,024','8,192','65,536']);ax.set_xlabel('Budget B')
    for i in range(12):
        for j in range(5):ax.text(j,i,str(data[i,j]),ha='center',va='center',color='white' if data[i,j]>110 else '#172B4D',fontsize=9)
    ax.set_title('Reset h=2 beats both reset h=1 and carry h=1: strict wins out of all 200 trials',pad=12)
    fig.colorbar(im,ax=ax,fraction=.018,pad=.02,label='Joint strict wins')
    fig.text(.06,.018,'Top: medians among stable fits; dotted lines are fixed-q population costs. Bottom: failures are not wins.\nSame learned parameters in all four matched arms. Full stability counts and all 12 cost tables accompany this figure.',fontsize=9,color='#444')
    fig.subplots_adjust(top=.91,bottom=.095,left=.15,right=.97)
    fig.savefig(HERE/'matched_memory_execution.png',dpi=200)
    fig.savefig(HERE/'matched_memory_execution.pdf')
    plt.close(fig)

def write_summary(out,pops):
    cells=out['cells'];s=[]
    s.append('# Step 13 numerical analysis\n')
    s.append('All 2,400 independent exploration trajectories, 12,000 budget-specific fits, and 96,000 controller evaluations are included. Prefixes are paired within a trajectory. Cost summaries below refer to observed stable fits, not an unrestricted expected cost of the fitting procedure. The learned primary arm knows the state order two and uses q=20 fixed ARX lags.\n')
    s.append('## Aggregate counts (descriptive, heterogeneous plants)\n')
    s.append('| B | Reset h2 beats reset h1 | Carry h2 beats carry h1 | Carry h1 beats reset h2 | Joint reset h2 remedy | Carry h1 beats direct p4 h1 |\n|---:|---:|---:|---:|---:|---:|')
    for b in BUDGETS:
        cc=[c for c in cells if c['B']==b]
        vals=[sum(c['pairs'][p]['first_strictly_better'] for c in cc) for p in ['reset_execution','carry_execution','carry_vs_reset_chunk']]
        vals += [sum(c['events']['primary_joint_chunk_win'] for c in cc),sum(c['pairs']['carry_vs_bridge_p4']['first_strictly_better'] for c in cc)]
        s.append('| '+str(b)+' | '+' | '.join(str(v)+'/2400' for v in vals)+' |')
    s.append('\n## High-budget cell detail: stable-fit median costs at B=65,536\n')
    s.append('| Plant | Reset h1 | Reset h2 | Carry h1 | Carry h2 | Joint chunk wins | Carry versus direct p4 wins |\n|---|---:|---:|---:|---:|---:|---:|')
    for c in cells:
        if c['B']!=65536:continue
        vals=[f"{c['arms'][a]['stable_only_cost']['median']:.6f}" for a in MATCHED]
        s.append('| '+c['plant']+' | '+' | '.join(vals)+f" | {c['events']['primary_joint_chunk_win']}/200 | {c['pairs']['carry_vs_bridge_p4']['first_strictly_better']}/200 |")
    s.append('\n## Matched-arm instability\n')
    s.append('| B | Reset h1 unstable | Reset h2 unstable | Carry h1 unstable | Carry h2 unstable |\n|---:|---:|---:|---:|---:|')
    for b in BUDGETS:
        cc=[c for c in cells if c['B']==b]
        s.append('| '+str(b)+' | '+' | '.join(str(sum(c['arms'][a]['status_counts']['unstable'] for c in cc))+'/2400' for a in MATCHED)+' |')
    s.append('## Interpretation with practical magnitudes\n')
    high=[c for c in cells if c['B']==65536]
    exc=[c['population_relative_cost_error_percent']['carry_h1']['median'] for c in high]
    maxexc=max(c['population_relative_cost_error_percent']['carry_h1']['maximum'] for c in high)
    gains=[c['pairs']['carry_vs_reset_chunk']['first_relative_improvement_percent']['median'] for c in high]
    s.append(f"At B=65536, the twelve cell medians for carry h1 lie {min(exc):.6f}% to {max(exc):.6f}% above its fixed-q population cost; the largest individual excess is {maxexc:.6f}%. Its median paired improvement over reset h2 ranges from {min(gains):.4f}% to {max(gains):.4f}% across plants. This is a competence check against the fitted model class's population limit, not a new finite-sample guarantee.\n")
    s.append('\n## Primary probability intervals\n')
    s.append('The joint event requires all three competitors to be stable and reset h2 to beat both reset h1 and carry h1 by the frozen numerical tolerance. Its denominator is all 200 independent repetitions. Exact Clopper-Pearson intervals use alpha=0.05/60; Bonferroni gives at least 95% simultaneous coverage over all 60 plant-budget cells. Shared data across budgets does not invalidate the union bound. Other events and aggregate heterogeneous counts are descriptive.\n')
    best=max(cells,key=lambda c:c['events']['primary_joint_chunk_win']);e=best['events']
    s.append(f"The largest primary joint count is {e['primary_joint_chunk_win']}/200 at {best['plant']}, B={best['B']}; its simultaneous interval is {e['primary_joint_CP95_simultaneous_60']}. The full table is in all_cells_primary_events.csv.\n")
    s.append('## Limits and interpretation\n')
    s.append('The reset arm clears its prior at each decision but keeps the same learned innovations gain. It is not a finite-window Bayes-optimal estimator, and it is not algebraically identical to the unrestricted direct predictor bridge. A memory intervention within the matched family is therefore isolated; cross-family cost differences also include representation and fitting changes. True-plant quantities are used only to generate data and evaluate stationary performance. No universal superiority, finite expected OLS cost, new algorithm, or publication novelty follows from these tables.\n')
    s.append('The fixed-q population realization is distinct from the exact innovations oracle. Population fit and terminal diagnostics, along with per-cell convergence to the q20 limit, must accompany interpretations of remaining learned error. No outcome-dependent plant or horizon selection was made.\n')
    (HERE/'summary.md').write_text('\n'.join(s)+'\n')

if __name__=='__main__':main()
