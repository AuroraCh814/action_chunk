"""Plots for the frozen structural test; no smoothing or selected points."""
from pathlib import Path
from data_paths import result_path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parent
pop=json.loads((result_path('population_results.json')).read_text())
summary=json.loads((ROOT/'summary.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
 'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
 'axes.labelcolor':'#27272a','text.color':'#27272a','svg.fonttype':'none'})

def save(fig,name):
    for ext in ['png','svg','pdf']:
        fig.savefig(ROOT/(name+'.'+ext),dpi=200,facecolor='white')
    plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(11.5,8))
fig.subplots_adjust(top=.82,bottom=.14,left=.09,right=.97,hspace=.39,wspace=.25)
fig.suptitle('Opposite static-calibration outcomes persist when CB is nonzero',
             fontsize=15,fontweight='bold',y=.97)
fig.text(.09,.913,r'$B=[\beta,1]^\top$; all other plant and planner settings fixed. Each dot is a predeclared population case.',fontsize=10)
for col,e in enumerate([0,1/3]):
    pp=sorted([p for p in pop if p['e']==e],key=lambda p:p['beta'])
    x=np.array([p['beta'] for p in pp]);delta=np.array([p['Delta'] for p in pp]);gamma=np.array([p['Gamma_lower'] for p in pp])
    ax=axes[0,col]
    ax.plot(x,delta,'o-',color='#52525b',lw=2,markersize=5)
    ax.set_title(['Zero persistence (e = 0)','Observed persistence (e = 1/3)'][col],pad=16)
    ax.set_ylabel(r'$\Delta=J_{\rm original}-J_{\rm chunk}$')
    ax.text(.04,.95,'Positive: chunk beats original feedback',transform=ax.transAxes,va='top',fontsize=9)
    for xx,v in zip(x,delta):
        ax.annotate(f'{v:.2f}',(xx,v),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
    if col==0:
        ax.scatter([x[0]],[delta[0]],color='#be4b45',s=40,zorder=5)
        ax.set_ylim(-1.3,12)
        ax.annotate('Original chunk advantage\ndisappears',xy=(x[0],delta[0]),xytext=(-.85,6.7),
                    fontsize=9,color='#a33b35',arrowprops={'arrowstyle':'->','color':'#a33b35','lw':.8})
    else:ax.set_ylim(-25,365)
    ax=axes[1,col];color=['#d17623','#277da8'][col]
    ax.plot(x,gamma,'o-',color=color,lw=2,markersize=5)
    ax.set_ylabel(r'$\Gamma=J_{\rm static}^{*}-J_{\rm chunk}$')
    ax.set_title(['A better static gain exists','Chunk beats every stable static gain'][col],fontsize=11,pad=12)
    for xx,v in zip(x,gamma):
        ax.annotate(f'{v:.2f}',(xx,v),xytext=(0,-17 if col==0 else 8),textcoords='offset points',ha='center',fontsize=9,color=color)
    ax.set_ylim((-7,1.1) if col==0 else (-1,8))
    for ax in axes[:,col]:
        ax.axhline(0,color='#7a7a82',lw=.9)
        ax.axvline(0,color='#aaaab1',ls=':',lw=1)
        ax.set_xticks(x,['−1','−0.5','0','0.5','1'])
        ax.set_xlim(-1.12,1.12)
        ax.set_xlabel(r'First input-output coefficient $\beta=CB$')
        ax.grid(axis='y',alpha=.13)
fig.text(.09,.059,'The global static-cost bracket is narrower than 6 × 10⁻¹⁴; its width is not visible. All 40 controller outcomes are stable.',fontsize=9)
fig.text(.09,.028,'Lines join tested points only. Panels use different vertical scales. Negative Γ implies a better static gain, not necessarily an existing chunk advantage.',fontsize=8.5)
save(fig,'structural_population_gaps')

fig,ax=plt.subplots(figsize=(11.5,6.2))
fig.subplots_adjust(top=.78,bottom=.19,left=.22,right=.94)
fig.suptitle('Three perturbed plants retain the full ordering at the largest budget',
             fontsize=15,fontweight='bold',y=.96)
labels=[r'$e=0,\ \beta=-1$',r'$e=0,\ \beta=+1$',r'$e=1/3,\ \beta=-1$',r'$e=1/3,\ \beta=+1$']
for j,(N,color,offset) in enumerate([(8192,'#277da8',-.13),(65536,'#d17623',.13)]):
    cs=[c for c in summary['cells'] if c['N']==N]
    y=np.arange(4)+offset;p=np.array([c['primary_probability'] for c in cs]);ci=np.array([c['simultaneous_95_interval'] for c in cs])
    ax.errorbar(p,y,xerr=np.vstack((p-ci[:,0],ci[:,1]-p)),fmt='o',markersize=6,capsize=4,color=color,label=f'N = {N:,}')
    for pp,yy,c in zip(p,y,cs):
        ax.text(1.035,yy,f"{c['primary_successes']}/200",va='center',fontsize=10,color=color)
ax.set_yticks(np.arange(4),labels);ax.invert_yaxis();ax.set_ylim(3.5,-.5)
ax.set_xlim(0,1.16);ax.set_xticks(np.arange(0,1.01,.2));ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.set_xlabel('Fraction satisfying the full primary ordering')
ax.grid(axis='x',alpha=.17)
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=2,frameon=False)
fig.text(.04,.104,r'At e = 0: $J_{\rm repair}<J_{\rm half}<J_{\rm chunk}<J_{\rm original}$. At e = 1/3: $J_{\rm repair}<J_{\rm chunk}<L_{\rm static}$.',fontsize=10)
fig.text(.04,.063,'All 200 trials count; required controllers must be stable. Bars are simultaneous 95% intervals over eight prespecified events.',fontsize=9)
fig.text(.04,.026,'At e = 0, β = −1, the failures concern chunk versus original feedback; half gain and history repair still beat every fitted chunk.',fontsize=9)
save(fig,'structural_learning_reliability')
