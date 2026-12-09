"""Summarize the frozen run; event definitions are fixed in protocol.json."""
from pathlib import Path
import csv, json
import numpy as np
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
z=np.load(ROOT/'outputs/results/fits_and_costs.npz')
NREPS=z['costs'].shape[0]
tail=.05/16
def interval(k):
    return [0. if k==0 else float(beta.ppf(tail,k,NREPS-k+1)),
            1. if k==NREPS else float(beta.ppf(1-tail,k+1,NREPS-k))]

summary={'replications':NREPS,'family_coverage_at_least':.95,'number_of_primary_intervals':8,
         'per_interval_tail_probability':tail,'budgets':[]}
flat=[]
for bi,N in enumerate(z['budgets']):
    cost=z['costs'][:,bi,:];stable=z['statuses'][:,bi,:]=='stable'
    e1=stable[:,1]&(cost[:,1]<237.5)
    e2=stable[:,1]&stable[:,3]&(cost[:,3]<cost[:,1])
    row={'N':int(N),'fitting_rows':int(N)-10,'controllers':{},'primary_events':{}}
    for ai,arm in enumerate(z['arms']):
        st=z['statuses'][:,bi,ai];good=stable[:,ai]
        r={'statuses':{str(k):int(v) for k,v in zip(*np.unique(st,return_counts=True))},
           'conditional_stable_cost_quantiles':dict(zip(['q10','q50','q90'],np.quantile(cost[good,ai],[.1,.5,.9]).tolist())),
           'stable_cost_min':float(cost[good,ai].min()),'stable_cost_max':float(cost[good,ai].max()),
           'rho_min':float(z['rhos'][:,bi,ai].min()),'rho_max':float(z['rhos'][:,bi,ai].max())}
        row['controllers'][str(arm)]=r
        for rep in range(NREPS):
            flat.append({'replication':rep,'N':int(N),'arm':str(arm),'status':str(st[rep]),
                         'cost':float(cost[rep,ai]) if good[rep] else '',
                         'rho':float(z['rhos'][rep,bi,ai])})
    for label,event in [('chunk_below_static_floor',e1),('memory_and_chunk_stable_memory_better',e2)]:
        k=int(event.sum());row['primary_events'][label]={'successes':k,'denominator':NREPS,'probability_interval':interval(k)}
    both=stable[:,1]&stable[:,3]
    row['diagnostic_paired_gap_memory_minus_chunk']={'jointly_stable_count':int(both.sum()),
        'conditional_quantiles':np.quantile(cost[both,3]-cost[both,1],[.1,.5,.9]).tolist()}
    row['closest_absolute_chunk_distance_to_floor']=float(np.min(abs(cost[stable[:,1],1]-237.5)))
    row['joint_primary_successes']=int((e1&e2).sum())
    summary['budgets'].append(row)

(ROOT/'outputs/results/summary.json').write_text(json.dumps(summary,indent=2))
with (ROOT/'outputs/results/controller_outcomes.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=flat[0].keys());writer.writeheader();writer.writerows(flat)
print(json.dumps(summary,indent=2))

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(10.8,3.8),layout='constrained')
xs=np.arange(4)
colors=['#3569a8','#bd6433','#7c6ba4','#28816c']
labels=['Current observation, h=1','Current observation, h=2','Half first action, h=1','Memory repair, h=1']
for ai,(color,label) in enumerate(zip(colors,labels)):
    qs=np.array([[r['controllers'][str(z['arms'][ai])]['conditional_stable_cost_quantiles'][q] for q in ['q10','q50','q90']] for r in summary['budgets']])
    axs[0].plot(xs,qs[:,1],marker='o',color=color,label=label)
    axs[0].fill_between(xs,qs[:,0],qs[:,2],alpha=.10,color=color)
axs[0].axhline(237.5,color='black',ls=':',lw=1.3,label='Uniform static class floor')
axs[0].set(yscale='log',ylabel='Cost: stable fits only (log scale)',xlabel='Raw training transitions',title='Median and 10–90% empirical quantiles')
axs[0].legend(fontsize=7.5,loc='upper right')
for j,(key,label,color) in enumerate([('chunk_below_static_floor','Chunk below certified static floor',colors[1]),('memory_and_chunk_stable_memory_better','Stable memory repair better than stable chunk',colors[3])]):
    rates=np.array([r['primary_events'][key]['successes']/NREPS for r in summary['budgets']])
    ci=np.array([r['primary_events'][key]['probability_interval'] for r in summary['budgets']])
    axs[1].errorbar(xs+(j-.5)*.07,rates,yerr=np.vstack([rates-ci[:,0],ci[:,1]-rates]),marker='o',capsize=3,color=color,label=label)
axs[1].set(ylim=(-.025,1.05),ylabel='Probability over training data',xlabel='Raw training transitions',title='All 200 trials; simultaneous 95% intervals')
axs[1].legend(fontsize=7.2,loc='lower right')
for ax in axs:
    ax.set_xticks(xs,[f'{n:,}' for n in z['budgets']]);ax.grid(axis='y',alpha=.2)
fig.savefig(ROOT/'outputs/results/learning_results.png',dpi=200)
fig.savefig(ROOT/'outputs/results/learning_results.pdf')
