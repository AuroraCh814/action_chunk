"""Plot the prescribed history comparison without implying actual cost ordering."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'report'
OUT.mkdir(exist_ok=True)
rows = json.loads((ROOT/'statistics/history_confidence_results.json').read_text())
assert len(rows) == 48
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.facecolor': 'white', 'axes.titleweight': 'bold'})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.65), constrained_layout=True)
for ax, plant, histories, label in [
    (axes[0], 'coupled_a0.85_v1', range(4, 9), 'Strong case'),
    (axes[1], 'coupled_a0.85_v10', range(5, 9), 'Noisy case')]:
    selected = [r for r in rows if r['plant']==plant and r['raw_budget_label']==1620000 and r['p'] in histories]
    p=np.array([r['p'] for r in selected]);u=np.array([r['U'] for r in selected])
    e=np.array([r['total_allowance'] for r in selected]);total=u+e
    ax.bar(p,u,width=.58,color='#246c9c',label='Population memory/planning bound')
    ax.bar(p,e,bottom=u,width=.58,color='#e2a348',label='Complete learning allowance')
    ax.plot(p,total,'o-',color='#1a2330',lw=1.4,ms=4,label='Sum: learned-cost upper bound')
    for x,y in zip(p,total):
        ax.annotate(f'{y:.5f}' if plant.endswith('v1') else f'{y:.4f}',(x,y),
                    xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
    ax.set_xticks(p);ax.set_xlabel('Retained history length p')
    ax.set_title(label);ax.set_ylabel('Decision-penalty upper bound')
    ax.set_ylim(0,max(total)*1.21);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    best=int(p[np.argmin(total)])
    ax.text(.98,.95,f'Smallest shown bound: p = {best}',transform=ax.transAxes,
            ha='right',va='top',fontsize=9,color='#485366')
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside lower center',ncol=1,frameon=False,fontsize=9)
fig.savefig(OUT/'history_cost_tradeoff.png',dpi=220)
plt.close(fig)

anatomy=json.loads((ROOT/'statistics/history_anatomy.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(10,3.5),constrained_layout=True)
for ax,plant,label in [(axes[0],'coupled_a0.85_v1','Strong case'),(axes[1],'coupled_a0.85_v10','Noisy case')]:
    rr=[r for r in anatomy if r['plant']==plant]
    pp=[r['p'] for r in rr]
    for key,color,lab in [('action_score_long_run_variance_trace','#b26c00','Action-score uncertainty'),
                          ('cost_score_long_run_variance','#246c9c','Signed cost-score uncertainty')]:
        vals=np.array([r[key] for r in rr]);vals=vals/vals[0]
        ax.semilogy(pp,vals,'o-',color=color,label=lab,ms=4,lw=1.7)
    ax.set_title(label);ax.set_xlabel('Retained history length p');ax.set_ylabel('Long-run variance relative to p = 1')
    ax.set_xticks(pp);ax.grid(axis='y',alpha=.15)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False,fontsize=9)
fig.savefig(OUT/'history_score_sensitivity.png',dpi=220)
plt.close(fig)
print('Created two research figures from the fixed 48-row calculation.')
