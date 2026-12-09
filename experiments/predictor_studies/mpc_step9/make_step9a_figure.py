"""Scientific figure from exact Lyapunov costs and proved error bounds."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from step9_paired_gap import blocks, cost_direct

HERE=Path(__file__).resolve().parent
r=json.loads((HERE/'step9a_results.json').read_text())['cases'][0]
b,a,s=r['b'],r['a'],r['s']
xx=np.linspace(b-.035,b+.035,301)
yy=np.array([[float(cost_direct(z)) for z in blocks(a,s,v)] for v in xx])
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'svg.fonttype':'none','font.family':'DejaVu Sans'})
fig,(ax,ab)=plt.subplots(1,2,figsize=(11.8,4.7),gridspec_kw={'width_ratios':[1,1.2]})
fig.subplots_adjust(left=.07,right=.975,bottom=.23,top=.79,wspace=.40)
fig.suptitle('Does the two-action advantage survive learning error?',x=.07,ha='left',y=.975,
             fontsize=16,fontweight='bold')
fig.text(.07,.89,'Delayed noisy sensor; observation-only estimate; same planner for both execution choices.',
         fontsize=10,color='#45515e')
ax.axvspan(b-.01,b+.01,color='#e6edf4',zorder=0)
ax.plot(xx,yy[:,0],color='#426b9b',lw=2.6,label='Replan every action (h=1)')
ax.plot(xx,yy[:,1],color='#147f75',lw=2.6,label='Execute two actions (h=2)')
ax.axvline(b,color='#6d7780',ls=':',lw=1.2)
ax.scatter([b,b],r['J'],c=['#426b9b','#147f75'],s=32,zorder=5)
ax.set(xlabel='Fitted estimator coefficient b',ylabel='Average cost per physical step',
       title='Exact controller costs')
ax.legend(frameon=False,loc='upper left',fontsize=8.8)
ax.grid(axis='y',color='#e8ecf0');ax.set_axisbelow(True)
delta=r['population_gap']
for y,key,col,label in [(1,'step8_bound_at_001','#9c6d43','Step 8'),
                       (0,'paired_bound_at_001','#147f75','Step 9A')]:
    rad=r[key];lo,hi=delta-rad,delta+rad
    ab.plot([lo,hi],[y,y],color=col,lw=5,solid_capstyle='round')
    ab.scatter([delta],[y],s=40,color='#17212b',zorder=4)
    ab.text(delta,y-.18,f'[{lo:.3f}, {hi:.3f}]',ha='center',va='top',color=col,fontsize=10)
ab.axvline(0,color='#5e6872',lw=1,ls='--')
ab.set(yticks=[0,1],yticklabels=['Step 9A','Step 8'],ylim=(-.5,1.45),xlim=(-4.05,2.5),
       xlabel='Cost gap J₂ − J₁',title='Guaranteed ranges when |b − b∞| ≤ 0.01')
ab.spines['left'].set_visible(False);ab.tick_params(axis='y',length=0)
ab.text(-2.3,1.25,'Two actions cost less',ha='center',fontsize=9,color='#147f75')
ab.text(1.2,1.25,'One action costs less',ha='center',fontsize=9,color='#426b9b')
fig.text(.07,.07,f'Population gap = {delta:+.5f}.  The right panel shows each bound around this gap.',
         fontsize=10)
fig.text(.07,.025,'Shading: coefficient errors within ±0.01. Intervals are deterministic sufficient bounds, conditional on that error limit.',
         fontsize=9,color='#45515e')
fig.savefig(HERE/'step9a_toy_connection.png',dpi=180)
fig.savefig(HERE/'step9a_toy_connection.svg')
plt.close(fig)
