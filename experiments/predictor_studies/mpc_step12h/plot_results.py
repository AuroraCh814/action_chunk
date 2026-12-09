"""Plot the experiment from its saved numerical outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent; O=R/'report';O.mkdir(exist_ok=True)
read=lambda n:json.loads((R/'analysis'/n).read_text())
perf=read('performance_summary.json')
names=['coupled_a0.85_v1','coupled_a0.85_v10'];labels=['Lower observation noise','Higher observation noise']
budgets=[8192,380000,1620000]
get=lambda name,B,p:next(x for x in perf if x['plant']==name and x['B']==B and x['p']==p and x['h']==1)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
fig,ax=plt.subplots(2,2,figsize=(8.8,6.4),layout='constrained')
ps=np.arange(4,9);colors=['#aa5c28','#467a9a','#204a64']
for col,name in enumerate(names):
    for B,color in zip(budgets,colors):
        rr=[get(name,B,p) for p in ps]
        ax[0,col].plot(ps,[x['D']['mean'] for x in rr],'-o',color=color,label=f'B = {B:,}',ms=4)
    rr=[get(name,1620000,p) for p in ps]
    ax[0,col].plot(ps,[x['D0'] for x in rr],'k:',label='Population controller',lw=1.5)
    ax[0,col].set_title(labels[col]);ax[0,col].set_ylabel('Mean decision penalty D')
    ax[1,col].plot(ps,[x['D']['mean'] for x in rr],'-o',color=colors[-1],label='Observed mean',ms=4)
    ax[1,col].fill_between(ps,[x['D']['q05'] for x in rr],[x['D']['q95'] for x in rr],color=colors[-1],alpha=.16,label='5th to 95th percentiles')
    ax[1,col].plot(ps,[x['bound_upper'] for x in rr],'s--',color='#aa5c28',label='Complete upper bound',ms=4)
    ax[1,col].set_title('B = 1,620,000');ax[1,col].set_ylabel('Decision penalty / upper bound')
    for row in range(2):
        a=ax[row,col];a.set_yscale('log');a.set_xticks(ps);a.set_xlabel('History length p');a.grid(alpha=.15);a.legend(fontsize=8,frameon=False)
fig.savefig(O/'history_performance.png',dpi=210);plt.close(fig)
