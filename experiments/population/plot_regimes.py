from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

root=Path(__file__).resolve().parent
rows=json.loads((root/'population_results.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
fig,axs=plt.subplots(2,3,figsize=(13.8,8.1),sharex=True,gridspec_kw={'height_ratios':[1,1.25]})
navy='#215B91';orange='#BE671E';green='#187B62';gray='#6A7480'
for col,c in enumerate([3,10,30]):
 rr=[r for r in rows if r['case']=='primary' and r['c']==c]
 x=np.array([r['e'] for r in rr]);delta=np.array([r['Delta_over_c2'] for r in rr])
 lo=np.array([r['Gamma_lower_over_c2'] for r in rr]);hi=np.array([r['Gamma_upper_over_c2'] for r in rr])
 axs[0,col].plot(x,delta,color=navy,lw=2.4)
 axs[0,col].axhline(0,color='black',lw=.7)
 axs[0,col].set_ylim(-.07,2.12);axs[0,col].set_title(f'Coupling c = {c}',pad=9)
 axs[0,col].text(.04,.88,f"Chunk beats original: {sum(r['chunk_beats_original'] for r in rr)} / {len(rr)}",transform=axs[0,col].transAxes,fontsize=10,color=navy)
 ax=axs[1,col]
 ax.fill_between(x,lo,hi,color=navy,alpha=.15)
 ax.plot(x,lo,color=navy,lw=1.8,label='Analytic class lower bound')
 ax.plot(x,hi,color=navy,lw=1.8,ls='--',label='Feasible static gain upper bound')
 ax.axhline(0,color='black',lw=1)
 ax.scatter(x[hi<0],hi[hi<0],s=11,color=orange,zorder=3)
 ax.scatter(x[lo>0],lo[lo>0],s=18,color=green,zorder=3)
 ax.scatter(x[(hi>=0)&(lo<=0)],np.zeros(sum((hi>=0)&(lo<=0))),s=20,marker='x',color=gray,zorder=4)
 ax.set_ylim(min(lo)-.025,max(.035,max(hi)+.025))
 axs[0,col].text(.04,.72,f'Static comparison: {sum(hi<0)} removable,\n{sum(lo>0)} resistant, {sum((hi>=0)&(lo<=0))} unresolved',transform=axs[0,col].transAxes,fontsize=10,color='#4D5660')
 ax.set_xlabel('Observed-state persistence e')
 for a in axs[:,col]:
  a.grid(alpha=.18);a.set_xlim(0,1/3);a.set_xticks([0,1/12,1/6,1/4,1/3],['0','1/12','1/6','1/4','1/3'])
axs[0,0].set_ylabel(r'Original minus chunk cost, $\Delta/c^2$')
axs[1,0].set_ylabel(r'Bounds on best-static minus chunk cost, $\Gamma/c^2$')
fig.suptitle('A chunk advantage can disappear or survive after static calibration',fontsize=17,fontweight='bold',y=.985)
fig.text(.5,.94,'Fixed population direct learner and planner: H = 10, a = 2/3, unit noise and exploration variances',ha='center',color='#4D5660',fontsize=11)
handles=[Line2D([0],[0],color=navy,lw=1.8,label='Lower bound'),Line2D([0],[0],color=navy,lw=1.8,ls='--',label='Upper bound from feasible gain'),Line2D([0],[0],color=orange,marker='o',ls='',label='Static gain beats chunk'),Line2D([0],[0],color=green,marker='o',ls='',label='Chunk beats static class'),Line2D([0],[0],color=gray,marker='x',ls='',label='Unresolved')]
fig.legend(handles=handles,loc='lower center',ncol=3,bbox_to_anchor=(.5,.035),frameon=False,fontsize=10)
fig.text(.5,.009,'Shaded brackets bound the static-class gap; they are not confidence intervals. Bottom panels use different vertical scales.\nAll 183 primary settings are stable; population history repair beats chunking throughout. No finite-data training in this figure.',ha='center',fontsize=9,color='#4D5660')
fig.subplots_adjust(top=.88,bottom=.20,left=.075,right=.985,wspace=.28,hspace=.22)
fig.savefig(root/'finite_calibration_regimes.png',dpi=180)
fig.savefig(root/'finite_calibration_regimes.svg')

fig,axs=plt.subplots(1,2,figsize=(11.4,4.6))
for ax,e,label in zip(axs,[0,1/3],['Pure delay: e = 0','Observed persistence: e = 1/3']):
 r=next(r for r in rows if r['case']=='primary' and r['c']==10 and abs(r['e']-e)<1e-12)
 keys=['J_original','J_chunk','J_half','J_memory'];vals=[r[k] for k in keys]
 ax.bar(np.arange(4),vals,color=[gray,navy,orange,green],width=.6)
 ax.axhspan(r['static_lower_bound'],r['J_static_witness'],color='#7849A4',alpha=.15)
 for i,v in enumerate(vals):ax.text(i,v+max(vals)*.018,f'{v:.2f}',ha='center',fontsize=10)
 ax.set_xticks(range(4),['Original','Chunk','Half gain','History repair']);ax.tick_params(axis='x',labelsize=10)
 ax.set_ylim(0,460);ax.set_title(label);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
axs[0].set_ylabel('Stationary cost per physical time step')
fig.suptitle('Changing persistence changes whether static calibration suffices',fontweight='bold',fontsize=14)
fig.legend(handles=[Patch(color='#7849A4',alpha=.15,label='Bounds containing the best stable static cost')],loc='lower center',bbox_to_anchor=(.5,.02),frameon=False)
fig.text(.5,.018,'Population calculation; a = 2/3, c = 10, H = 10. The static band is not a confidence interval.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.13,1,.92])
fig.savefig(root/'finite_endpoint_costs.png',dpi=180)
fig.savefig(root/'finite_endpoint_costs.svg')
print('saved four figures')
