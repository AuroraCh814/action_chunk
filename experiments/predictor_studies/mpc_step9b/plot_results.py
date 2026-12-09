"""Plot the experiment from its saved numerical outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'step9b_validation_summary.json').read_text());rows=data['rows']
geo=json.loads((HERE/'step9b_population_geometry.json').read_text())
names=['beneficial','harmful','near_tie','original'];labels=['Beneficial','Harmful','Near tie','Original']
def row(case,method,N=8192,mode='stationary_trajectory'):
    return next(x for x in rows if (x['case'],x['method'],x['N'],x['mode'])==(case,method,N,mode))

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.2),gridspec_kw={'width_ratios':[1.1,1]})
fig.subplots_adjust(left=.075,right=.975,top=.78,bottom=.25,wspace=.30)
fig.suptitle('Full learned predictor: what controls the cost-gap uncertainty?',x=.075,ha='left',y=.97,fontsize=15,fontweight='bold')
fig.text(.075,.88,'H = 10; execution lengths 1 and 2; both predictor matrices learned from the same data.',color='#45515e')
x=np.arange(4);colors=['#426b9b','#168478'];methods=['observation_only','previous_input']
for i,method in enumerate(methods):
    rr=[row(n,method) for n in names];pos=x+(i-.5)*.32
    ax.bar(pos,[r['gap_sd'] for r in rr],width=.28,color=colors[i],alpha=.85,label=['Latest observation','Observation + previous input'][i])
    ax.plot(pos,[r['predicted_linear_sd'] for r in rr],ls='',marker='_',mew=2.5,ms=15,color='#101820',label='Predicted first-order spread' if i==0 else None)
ax.set_yscale('log');ax.set_ylim(.001,.8);ax.set_xticks(x,labels);ax.set_ylabel('Standard deviation of the cost gap')
ax.set_title('Predicted versus observed spread\nOne trajectory, N = 8192',fontsize=11)
ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.legend(frameon=False,fontsize=8,loc='upper right')
ns=[32,128,512,2048,8192]
for i,method in enumerate(methods):
    rates=[]
    for N in ns:
        rr=[r for r in rows if r['method']==method and r['N']==N]
        rates.append(100*sum(r['approximate_95_covered'] for r in rr)/sum(r['total'] for r in rr))
    bx.plot(ns,rates,'o-',color=colors[i],lw=2.4,ms=5,label=['Latest observation','Observation + previous input'][i])
bx.axhline(95,color='#535d66',ls='--',lw=1.2);bx.text(33,96.8,'Nominal 95%',fontsize=9,color='#535d66')
bx.set_xscale('log',base=4);bx.set_xticks(ns,[str(n) for n in ns]);bx.set_ylim(35,101)
bx.set(xlabel='Training windows N',ylabel='Observed coverage (%)',title='Accuracy of the normal approximation\nPooled over four plants and both data designs')
bx.grid(axis='y',alpha=.18);bx.legend(frameon=False,fontsize=8,loc='lower right')
fig.text(.075,.115,'Bars: observed standard deviation. Black marks: predicted leading standard deviation. Nonlinear effects can remain.',fontsize=9.5)
fig.text(.075,.065,'Nominal intervals are asymptotic and use population variance. The full finite-sample certificate is inconclusive at these N.',fontsize=9.5)
fig.text(.075,.02,'2,400 fresh training datasets; 24,000 paired comparisons. Unstable fits count as coverage failures.',fontsize=9,color='#45515e')
fig.savefig(HERE/'step9b_full_predictor_validation.png',dpi=180)
fig.savefig(HERE/'step9b_full_predictor_validation.svg');plt.close(fig)
