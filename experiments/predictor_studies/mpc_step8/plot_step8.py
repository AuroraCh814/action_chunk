from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from step8_certificate import blocks,metric,scalar_bound
HERE=Path(__file__).resolve().parent
rs=json.loads((HERE/'step8_results.json').read_text())['cases']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(11.5,3.8),layout='constrained')
for ax,r in zip(axes,rs):
    a,s,b=r['a'],r['s'],r['b'];scale=r['epsilon_boundary'];gap=r['population_delta']
    xx=np.linspace(0,2,161);bounds=[];actual=[]
    for x in xx:
        eps=x*scale;bounds.append(scalar_bound(a,s,eps)[0]/abs(gap))
        dif=[]
        for e in np.linspace(-eps,eps,21):
            m=[metric(*v)['J'] for v in blocks(a,s,b+e)]
            dif.append(abs(m[1]-m[0]-gap))
        actual.append(max(dif)/abs(gap))
    ax.plot(xx,bounds,color='#2855a2',lw=2,label='Guaranteed upper bound')
    ax.plot(xx,actual,color='#d27730',lw=2,label='Sampled worst gap change')
    ax.axhline(1,color='#666666',ls='--',lw=1,label='Population gap')
    ax.axvspan(0,.9,color='#46a985',alpha=.12)
    ax.set(title=r['case'].replace('_',' ').title(),xlabel='Error radius / certificate boundary',ylim=(0,2.2),xlim=(0,2))
    ax.text(.03,.95,f"Population gap: {gap:+.6f}\nSafe slope error: {r['epsilon_safe']:.3g}",transform=ax.transAxes,va='top',fontsize=9)
axes[0].set_ylabel('Cost-gap uncertainty / absolute population gap')
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
fig.suptitle('Step 8: the sufficient guarantee is conservative',fontsize=13)
fig.savefig(HERE/'step8_bound_validation.png',dpi=180);fig.savefig(HERE/'step8_bound_validation.svg')
