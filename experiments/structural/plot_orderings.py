"""Plot the training success rates for the prescribed cost orderings.

Run from any directory with Python 3, Matplotlib, NumPy and SciPy:
    python plot_orderings.py
No simulations or controller fits are performed.
"""
from pathlib import Path
from hashlib import sha256
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
import numpy as np
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parent
raw_protocol = (ROOT/'protocol.json').read_bytes()
protocol = json.loads(raw_protocol)
s = json.loads((ROOT/'summary.json').read_text())
assert sha256(raw_protocol).hexdigest() == s['protocol_sha256']
assert protocol['frozen_before_new_outcomes'] and protocol['N_transitions'] == [8192, 65536]
cells = s['cells']
assert len(cells) == 8
alpha_cell = 0.05 / len(cells)
n = protocol['independent_replicates_per_plant']
assert n == 200
rows = {}
for c in cells:
    k = c['primary_successes']
    assert n == c['n'] and np.isclose(k/n, c['primary_probability'])
    # Consistency checks from counts and separate secondary comparisons. They
    # are not new independent refits, nor a replacement for the archived audit.
    assert all(v == n for v in c['stable_counts'].values())
    assert all(v == 0 for v in c['unresolved_counts'].values())
    secondary = c['secondary_counts_descriptive']
    assert secondary['memory_beats_chunk'] == n
    if c['e'] == 0:
        assert secondary['half_beats_chunk'] == n
        assert k == secondary['chunk_beats_original']  # observed equality in these cells
    else:
        assert k == secondary['chunk_below_static_lower']
    lo = 0.0 if k == 0 else beta_dist.ppf(alpha_cell/2, k, n-k+1)
    hi = 1.0 if k == n else beta_dist.ppf(1-alpha_cell/2, k+1, n-k)
    assert np.allclose([lo,hi],c['simultaneous_95_interval'],rtol=0,atol=1e-12)
    rows[c['e'],c['beta'],c['N']] = (int(k), float(lo), float(hi))
assert len(rows) == 8 and sum(c['n'] for c in cells) == s['n_fit_cases'] == 1600
assert s['n_independent_trajectories'] == 800 and s['n_controller_outcomes'] == 6400

plt.rcParams.update({
    'font.family':'DejaVu Sans', 'font.size':8.1,
    'mathtext.fontset':'dejavusans', 'pdf.fonttype':42, 'ps.fonttype':42,
    'axes.spines.top':False, 'axes.spines.left':False, 'axes.spines.right':False,
    'axes.linewidth':0.65, 'axes.edgecolor':'#8997A0', 'text.color':'#263442',
    'axes.labelcolor':'#263442', 'xtick.color':'#41505B', 'ytick.color':'#263442',
    'savefig.facecolor':'white', 'figure.facecolor':'white', 'svg.fonttype':'none',
})
budgets = [8192, 65536]
styles = {8192: ('#007C78','o'),65536:('#A94918','D')}
fig, axes = plt.subplots(1,2,figsize=(6.6,2.78),sharey=True)
fig.subplots_adjust(left=0.100, right=0.982,bottom=0.260,top=0.800,wspace=0.20)
for ax,e,panel_idx in zip(axes,(0,1/3),('a','b')):
    estr='0' if e==0 else '1/3'
    ax.set_title(rf'$\mathbf{{({panel_idx})}}$  Observed persistence $e={estr}$',
                 fontsize=9.4,loc='left',pad=22)
    event = (r'$J_{\rm hist}<J_{\rm half}<J_{\rm chunk}<J_{\rm orig}$' if e==0 else
             r'$J_{\rm hist}<J_{\rm chunk}<L_{\rm stat}$')
    ax.text(0,1.042,event,fontsize=8.5,transform=ax.transAxes,color='#515D69')
    ax.set_xlim(-1,103)
    ax.set_ylim(-.47,1.45)
    ax.spines['bottom'].set_bounds(0,100)
    for tick in (0,25,50,75,100):
        ax.axvline(tick,color='#DCE2E5',linewidth=.62,zorder=0)
    ax.axhline(.50,color='#E2E6E8',linewidth=.65,zorder=0)
    ax.xaxis.set_major_locator(FixedLocator([0,25,50,75,100]))
    ax.yaxis.set_major_locator(FixedLocator([0,1]))
    ax.set_yticklabels([r'$\beta=-1$',r'$\beta=+1$'],fontsize=8.5)
    ax.tick_params(axis='x',length=2.5,pad=3)
    ax.tick_params(axis='y',pad=4,length=0)
    for coupling,base in [(1,1),(-1,0)]:
        for T,dy in zip(budgets,(.155,-.155)):
            col,mark=styles[T]
            k,lo,hi=rows[e,coupling,T]
            x,y = 100*k/n,base+dy
            ax.errorbar(x,y,xerr=[[x-100*lo],[100*hi-x]],fmt=mark,
                markersize=4.6, markeredgecolor=col,markerfacecolor=col,
                color=col, capsize=2.9,elinewidth=1.3,markeredgewidth=.9,zorder=3)
            # All counts are outside the interval, with a few points of padding.
            if hi > .75:
                anchor,halign,offset=100*lo,'right',-5
            else:
                anchor,halign,offset=100*hi,'left',5
            ax.annotate(f'{k}/{n}',xy=(anchor,y),xytext=(offset,0),
                        textcoords='offset points',ha=halign,va='center',color=col,fontsize=7.6)
fig.text(.541,.119,'Trials satisfying the prespecified cost ordering (%)',
         ha='center', va='center',fontsize=8.6)
legend_handles = [Line2D([0],[0],marker=styles[T][1], lw=0,color=styles[T][0],
                         markersize=4.8,label=f'{T:,} transitions') for T in budgets]
fig.legend(handles=legend_handles,ncol=2,frameon=False,loc='lower center',
           bbox_to_anchor=(.54,.001),fontsize=8.15,handlelength=1.0,
           handletextpad=.35,columnspacing=2.3,borderaxespad=.12)
fig.savefig(ROOT/'learned_orderings.pdf',metadata={'Title':'Finite training and recovery of the prescribed cost ordering'})
fig.savefig(ROOT/'learned_orderings.png',dpi=300)
plt.close(fig)
with (ROOT/'ordering_probabilities.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['e','beta','training_transitions','successes','trials','empirical_fraction','simultaneous95_lower','simultaneous95_upper'])
    for (e,b,T),(k,lo,hi) in sorted(rows.items()):
        writer.writerow(['0' if e==0 else '1/3',b,T,k,n,k/n,lo,hi])
print('Eight protocol cells and exact intervals verified. Ordering probabilities plotted.')
