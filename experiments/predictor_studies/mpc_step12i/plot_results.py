"""Plot the experiment from its saved numerical outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent;O=R/'report';O.mkdir(exist_ok=True)
rows=json.loads((R/'analysis/paired_summary.json').read_text())
names=['coupled_a0.85_v1','coupled_a0.85_v10'];labels=['Lower observation noise','Higher observation noise']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(8.3,3.2),layout='constrained')
for a,name,label in zip(ax,names,labels):
    rr=[r for r in rows if r['plant']==name];B=[r['B'] for r in rr]
    a.plot(B,[r['population_prediction']['predicted_surrogate_mean_gap'] for r in rr],'-s',color='#a45a2a',label='Frozen prediction',ms=4)
    a.errorbar(B,[r['jointly_stable_gap_descriptive']['mean'] for r in rr],yerr=[r['jointly_stable_gap_descriptive']['se'] for r in rr],fmt='o',color='#245671',label='Observed mean ± 1 SE',capsize=3,ms=4)
    a.axhline(0,color='gray',lw=.8);a.set_xscale('log',base=2);a.set_xticks(B,[f'{b//1024}k' for b in B]);a.set_xlabel('Budget B (k = 1,024)');a.set_ylabel('Cost gap: history 8 minus history 6');a.set_title(label);a.grid(alpha=.15);a.legend(fontsize=8,frameon=False)
fig.savefig(O/'frozen_predictions.png',dpi=210);plt.close(fig)
