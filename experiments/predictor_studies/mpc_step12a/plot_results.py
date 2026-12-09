"""Plot the experiment from its saved numerical outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'report'
OUT.mkdir(exist_ok=True)
rows = json.loads((ROOT/'experiment/population_results.json').read_text())
checks = json.loads((ROOT/'experiment/numerical_checks.json').read_text())
key = lambda r: (r['plant'], r['p'], r['mode'])
audit = {key(r): r for r in checks}
primary = [r for r in rows if r['mode']=='standard_H10_primary']
index = {(r['plant'],r['p']):r for r in primary}

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig, axs = plt.subplots(1,2,figsize=(9.6,3.45),sharey=True)
for ax,name,title in zip(axs,['coupled_a0.85_v1','coupled_a0.85_v10'],['Observation noise variance 1','Observation noise variance 10']):
    rr=[index[name,p] for p in range(1,9)]
    pp=[r['p'] for r in rr]
    ax.semilogy(pp,[r['U_over_B2'] for r in rr],'-o',color='#135a93',label='Sufficient upper bound')
    ax.semilogy(pp,[audit[key(r)]['actual']['D']/r['B2'] for r in rr],'-s',color='#16826c',label='Exact covariance evaluation')
    ax.axhline(1,color='#a34834',linestyle='--',label='Repair threshold')
    ax.set_title(title)
    ax.set_xlabel('Retained observations, p')
    ax.set_xticks(pp)
    ax.grid(alpha=.18,which='both')
axs[0].set_ylabel('Decision penalty / missed-feedback floor')
axs[0].legend(loc='lower left',fontsize=8)
fig.suptitle('Same plant dynamics and H = 10; execution h = 1',fontsize=11,y=1.01)
fig.tight_layout()
fig.savefig(OUT/'history_repair_bound.pdf',bbox_inches='tight')
fig.savefig(OUT/'history_repair_bound.png',dpi=180,bbox_inches='tight')
plt.close(fig)
