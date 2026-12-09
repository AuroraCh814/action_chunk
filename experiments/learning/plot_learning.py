"""Scientific figures for the frozen Step17B.2 results. No smoothing or selection."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, PercentFormatter

ROOT=Path(__file__).resolve().parent
summary=json.loads((ROOT/'summary.json').read_text())
anchors=json.loads((ROOT/'population_anchors.json').read_text())
names=['pure_delay','observed_persistence']
titles=['Pure delay: calibration removes the advantage',
        'Observed persistence: the static class is outperformed']
colors={'original':'#52525b','chunk':'#277da8','half':'#d17623','memory':'#2b8c67'}
labels={'original':'Original feedback','chunk':'Two-action chunk',
        'half':'Half-gain feedback','memory':'Learned history repair'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
    'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
    'axes.labelcolor':'#27272a','text.color':'#27272a','svg.fonttype':'none'})

def setupx(ax):
    ax.set_xscale('log',base=2)
    ax.set_xticks([256,1024,8192,65536],['256','1,024','8,192','65,536'])
    ax.set_xlabel('Training transitions N')
    ax.grid(axis='y',alpha=.17)

def save(fig,name):
    for ext in ['png','svg','pdf']:
        fig.savefig(ROOT/(name+'.'+ext),dpi=200,facecolor='white')
    plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(12,5.1),sharey=True)
fig.subplots_adjust(top=.78,bottom=.22,left=.08,right=.97,wspace=.15)
fig.suptitle('Learning preserves both outcomes at the largest tested budget',
             fontsize=16,fontweight='bold',y=.97)
for i,(name,ax) in enumerate(zip(names,axs)):
    cells=[c for c in summary['cells'] if c['plant']==name]
    x=np.array([c['N'] for c in cells]); p=np.array([c['primary_probability'] for c in cells])
    ci=np.array([c['simultaneous_95_interval'] for c in cells])
    color=['#d17623','#277da8'][i]
    ax.errorbar(x,p,yerr=np.vstack((p-ci[:,0],ci[:,1]-p)),fmt='o-',
                color=color,lw=2,capsize=5,markersize=6)
    for xx,pp,c in zip(x,p,cells):
        ax.annotate(str(c['primary_successes'])+'/200',(xx,pp),
                    xytext=(0,12 if pp<.96 else -23),textcoords='offset points',
                    ha='center',fontsize=10,fontweight='bold')
    ax.set_title(['Pure delay (e = 0)','Observed persistence (e = 1/3)'][i],pad=24)
    event=[r'$J_{\rm repair}<J_{\rm half}<J_{\rm chunk}<J_{\rm original}$',
           r'$J_{\rm repair}<J_{\rm chunk}<L_{\rm static}$'][i]
    ax.text(.5,1.025,event,transform=ax.transAxes,ha='center',fontsize=11)
    setupx(ax); ax.set_ylim(0,1.11);ax.set_yticks(np.arange(0,1.01,.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
axs[0].set_ylabel('Fraction satisfying the full primary event')
fig.text(.08,.09,'All 200 trials are counted, including unstable fits. Required controllers must be stable.',fontsize=10)
fig.text(.08,.045,'Bars: simultaneous 95% binomial intervals across all eight events. Lines join tested budgets only.',fontsize=10)
save(fig,'learning_ordering_reliability')

fig,axs=plt.subplots(2,2,figsize=(12.5,8.7))
fig.subplots_adjust(top=.87,bottom=.15,left=.075,right=.97,wspace=.24,hspace=.46)
fig.suptitle('The learned comparisons approach two different population regimes',
             fontsize=16,fontweight='bold',y=.97)
fig.text(.075,.922,'Fixed predictor horizon H = 10; matched raw data within each trial; no stability filtering or gain retuning.',fontsize=10)
for i,name in enumerate(names):
    cells=[c for c in summary['cells'] if c['plant']==name]
    anchor=anchors[i]['summary'];x=np.array([c['N'] for c in cells]);ax=axs[0,i]
    for k in ['original','chunk','half','memory']:
        q=np.array([[c['stable_only_cost_quantiles_descriptive'][k][v] for v in ['q25','median','q75']] for c in cells])
        ax.plot(x,q[:,1],'o-',color=colors[k],label=labels[k],lw=1.8,markersize=4)
        ax.fill_between(x,q[:,0],q[:,2],color=colors[k],alpha=.12)
    ax.axhline(anchor['static_lower_bound'],color='#8b5ca6',ls=':',lw=1.5,label='All-static lower bound')
    ax.set_title(['Pure delay (e = 0)','Observed persistence (e = 1/3)'][i],pad=10)
    ax.set_ylabel(r'Stationary cost $J=\mathbb{E}[y^2+u^2]$')
    setupx(ax)
    if i==0:ax.set_ylim(143,179)
    else:ax.set_ylim(192,445)
    ax=axs[1,i]
    key=['chunk_minus_half','static_floor_minus_chunk'][i]
    q=np.array([[c['both_stable_gap_quantiles_descriptive'][key][v] for v in ['q25','median','q75']] for c in cells])
    col=['#d17623','#277da8'][i]
    ax.plot(x,q[:,1],'o-',color=col,lw=2,markersize=5)
    ax.fill_between(x,q[:,0],q[:,2],color=col,alpha=.16)
    pop=[anchor['J_chunk']-anchor['J_half'],anchor['static_lower_bound']-anchor['J_chunk']][i]
    ax.axhline(pop,color=col,ls='--',lw=1,label='Population gap')
    ax.axhline(0,color='#52525b',lw=.9)
    ax.set_title(['Positive gap: half gain beats the chunk','Positive gap: chunk beats the entire static class'][i],fontsize=11,pad=12)
    ax.set_ylabel([r'$J_{\rm chunk}-J_{\rm half}$',r'$L_{\rm static}-J_{\rm chunk}$'][i])
    setupx(ax)
    if i==0:ax.set_ylim(-.8,13)
    else:
        ax.set_yscale('symlog',linthresh=3,linscale=1)
        ax.set_yticks([-100,-30,-10,-3,0,3]);ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.text(.03,.08,'Symmetric log scale outside ±3',transform=ax.transAxes,fontsize=8,color='#52525b')
    ax.legend(loc='upper right' if i==0 else 'lower right',frameon=False,fontsize=9)
handles,legendlabels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,legendlabels,loc='lower center',bbox_to_anchor=(.5,.072),ncol=5,frameon=False,fontsize=9)
fig.text(.075,.048,'Solid lines: medians. Shading: middle 50% of stable fits, not confidence intervals. Dashed lines: population gaps.',fontsize=9)
fig.text(.075,.022,'Gap summaries require the relevant controllers to be stable. All instability is retained in the primary-event figure and results.',fontsize=9)
save(fig,'learned_calibration_comparison')
