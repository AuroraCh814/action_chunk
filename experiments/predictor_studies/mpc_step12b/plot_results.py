"""Plot the experiment from its saved numerical outputs."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'report';OUT.mkdir(exist_ok=True)
s=json.loads((ROOT/'experiment/summary.json').read_text())
groups=s['groups']
strong=[g for g in groups if g['scope']=='primary_saved_p4' and g['plant']=='coupled_a0.85_v1']
noisy=[g for g in groups if g['scope']=='supplement_matched_p5']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(9.5,3.2),sharey=True)
for ax,gg,title in zip(axs,[strong,noisy],['Noise variance 1, history p = 4','Noise variance 10, history p = 5']):
    n=[g['N'] for g in gg]
    for field,color,marker,label in [('actual_repair_below_floor','#16826c','s','Actual penalty below threshold'),('directional_certificate','#135a93','o','Error direction retained'),('uniform_gain_certificate','#aa6937','^','Uniform action error radius')]:
        ax.plot(n,[g[field]/g['total'] for g in gg],'-'+marker,color=color,label=label)
    ax.set_xscale('log',base=2);ax.set_xticks(n);ax.set_xticklabels([str(v) for v in n])
    ax.set_xlabel('Saved training budget, N');ax.set_title(title);ax.set_ylim(-.04,1.04);ax.grid(alpha=.2)
axs[0].set_ylabel('Fraction of 200 fits');axs[1].legend(fontsize=7,loc='upper left')
fig.tight_layout();fig.savefig(OUT/'learned_repair_certificates.pdf',bbox_inches='tight');fig.savefig(OUT/'learned_repair_certificates.png',dpi=180,bbox_inches='tight');plt.close(fig)
