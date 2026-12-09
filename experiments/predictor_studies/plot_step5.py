"""Scientific plots from saved Step 5 results. No simulated data."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'step5_results.json').read_text())
rows=[r for r in data['rows'] if r['case']=='certified' and r['planner']=='riccati']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'svg.fonttype':'none','axes.titleweight':'bold'})
fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
colors=['#235c99','#41856b','#272f3d']
for p,label,color in zip([1,4,None],['History p = 1','History p = 4','Recursive Kalman'],colors):
    group=sorted([r for r in rows if r['p']==p],key=lambda r:r['h'])
    axes[0].plot([r['h'] for r in group],[r['J'] for r in group],marker='o',ms=4,lw=1.8,label=label,color=color)
axes[0].set(xlabel='Execution length h',ylabel='Average control cost J',xticks=range(1,11),
            title='Correcting planning preserves the reversal')
axes[0].grid(axis='y',alpha=.15);axes[0].legend(frameon=False,loc='lower right')
chosen=[next(r for r in rows if r['p']==p and r['h']==h) for p,h in [(1,1),(1,2),(4,1),(4,2)]]
x=np.arange(4);est=np.array([r['estimation'] for r in chosen]);miss=np.array([r['missed'] for r in chosen])
axes[1].bar(x,est,color='#235c99',label='Estimator discrepancy')
axes[1].bar(x,miss,bottom=est,color='#d38b2c',label='Missed innovations')
for i,r in enumerate(chosen):
    axes[1].text(i,est[i]+miss[i]+.045,f"{est[i]+miss[i]:.3f}",ha='center',va='bottom',fontsize=9)
axes[1].set(xticks=x,xticklabels=['p=1\nh=1','p=1\nh=2','p=4\nh=1','p=4\nh=2'],
            ylabel='Excess cost above optimal feedback',ylim=(0,3.2),title='Why two actions help only at short history')
axes[1].legend(frameon=False,loc='upper right');axes[1].grid(axis='y',alpha=.15);axes[1].set_axisbelow(True)
fig.suptitle('Step 5 · Certified plant · Riccati-corrected planner',fontsize=13,fontweight='bold')
fig.savefig(HERE/'step5_mechanism.png',dpi=180)
fig.savefig(HERE/'step5_mechanism.svg')
print('Saved step5_mechanism.png and step5_mechanism.svg')
