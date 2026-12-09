"""Publication-style static figures from the complete recorded results."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch
from step6a_estimators import HERE

plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'savefig.dpi':200,'svg.fonttype':'none','axes.titleweight':'bold'})
D=json.loads((HERE/'step6a_results.json').read_text())
colors={'population':'#23679b','steady_gain_reset':'#d5792d','recursive_kf':'#48835d'}
labels={'population':'Population window','steady_gain_reset':'Steady-gain reset','recursive_kf':'Recursive Kalman'}


def save(fig,name):
    fig.savefig(HERE/(name+'.png'),bbox_inches='tight')
    fig.savefig(HERE/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)


fig,axs=plt.subplots(2,1,figsize=(8,8.5),layout='constrained')
base=[r for r in D['rows'] if r['case']=='c1_a0.75_v1' and r['p'] in [1,None]]
ax=axs[0]
for est in colors:
    rr=[r for r in base if r['estimator']==est]
    ax.plot([r['h'] for r in rr],[r['J'] for r in rr],'-o',color=colors[est],label=labels[est],ms=4)
ax.set(xlabel='Execution length h',ylabel='Average cost per physical step',xticks=range(1,11),title='A. The advantage survives steady-state gains with a reset window')
ax.legend(frameon=False,fontsize=10);ax.grid(alpha=.18)
ax=axs[1];x=np.arange(3);w=.22
terms=[]
for est in colors:
    rr=[r for r in base if r['estimator']==est and r['h'] in [1,2]]
    terms.append([rr[1]['reset_penalty']-rr[0]['reset_penalty'],rr[1]['gain_penalty']-rr[0]['gain_penalty'],rr[1]['missed'],rr[1]['J']-rr[0]['J']])
terms=np.array(terms)
for j,(name,col) in enumerate([('Discarded-prior contribution','#3779a8'),('Gain-difference contribution','#b9a6cb'),('Delayed-feedback cost','#bf6c45')]):
    ax.bar(x+(j-1)*w,terms[:,j],width=w,label=name,color=col)
ax.scatter(x,terms[:,3],marker='D',c='#20252c',s=42,label='Total cost difference',zorder=3)
for i,value in enumerate(terms[:,3]):ax.annotate(f'{value:+.3f}',(x[i],value),xytext=(7,4),textcoords='offset points',fontsize=10)
ax.axhline(0,c='#555',lw=.8);ax.set(xticks=x,xticklabels=[labels[k] for k in colors],ylabel=r'$J_{1,2}-J_{1,1}$ and its contributions',title='B. Reduced discarded-prior penalty pays for delayed feedback')
ax.legend(frameon=False,fontsize=9,ncol=2,loc='lower right');ax.grid(axis='y',alpha=.18)
save(fig,'step6a_mechanism')

fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
cs={c['case']:c['coupling'] for c in D['transition_configs']}
for est in ['population','steady_gain_reset']:
    sums=[s for s in __import__('step6a_estimators').summaries(D['transition_rows']) if s['estimator']==est]
    ax.plot([cs[s['case']] for s in sums],[s['delta2'] for s in sums],color=colors[est],label=labels[est],lw=2)
for br in D['transition_brackets']:
    c=(br['low']+br['high'])/2;ax.axvline(c,color=colors[br['estimator']],alpha=.6,ls=':')
    ax.text(c+.01,.1,f'{c:.4f}',color=colors[br['estimator']],fontsize=10)
ax.axhline(0,c='#333',lw=.9);ax.set(xlim=(0,1.05),ylim=(-2.05,.3),xlabel='Hidden-to-observed coupling c',ylabel=r'$J_{1,2}-J_{1,1}$',title='The transition depends on estimator design')
ax.text(.04,-1.78,'Below zero: h = 2 helps\nAbove zero: h = 1 is better',fontsize=10)
ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(.48,.04));ax.grid(alpha=.18)
save(fig,'step6a_transition')

fam=json.loads((HERE/'protocol_step6a.json').read_text())['primary_family']
cc,aa,vv=[fam[k] for k in ['coupling','persistence','measurement_variance']]
conf={c['case']:c for c in D['configs'] if c['group']=='primary'}
cmap=ListedColormap(['#dadde1','#dbe9f0','#edc091'])
fig,axs=plt.subplots(3,2,figsize=(9,9),layout='constrained')
for row,v in enumerate(vv):
    for col,est in enumerate(['population','steady_gain_reset']):
        ax=axs[row,col];arr=np.zeros((len(aa),len(cc)));textrows={}
        for s in D['summary']:
            if s['group']!='primary' or s['estimator']!=est or s['p']!=1:continue
            c=conf[s['case']]
            if c['measurement_variance']!=v:continue
            i,j=aa.index(c['persistence']),cc.index(c['coupling'])
            arr[i,j]=0 if s['classification']=='baseline_unstable' else 2 if s['classification']=='longer_better' else 1
            textrows[(i,j)]='U' if arr[i,j]==0 else str(s['best_h'])
        ax.imshow(arr,cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5],3),origin='lower',aspect='auto')
        for (i,j),label in textrows.items():ax.text(j,i,label,ha='center',va='center',fontsize=12)
        ax.set(xticks=range(len(cc)),xticklabels=cc,yticks=range(len(aa)),yticklabels=aa,
               xlabel='Coupling c',ylabel='Persistence a',title=f'{labels[est]}  |  V = {v:g}')
        ax.tick_params(length=0)
fig.legend(handles=[Patch(color='#dbe9f0',label='h = 1 optimal among tested lengths'),Patch(color='#edc091',label='Longer execution improves cost'),Patch(color='#dadde1',label='U: h = 1 unstable')],loc='outside lower center',ncol=1,frameon=False,fontsize=10)
fig.suptitle('Primary 72-setting family, p = 1\nCell number: best stable h among 1,...,10',fontsize=13)
save(fig,'step6a_regimes')
print('Saved three PNG/SVG figure pairs.')
