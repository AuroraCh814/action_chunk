"""An analytic mechanism plot, not an empirical frequency estimate."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from step6b_conditions import HERE, family_pair, limits


def main():
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'savefig.facecolor':'white','figure.facecolor':'white'})
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.6),layout='constrained')
    aa=np.linspace(.25,.85,241)
    rstar=brentq(lambda r:r**3+2*r*r+2*r-1,0,1);astar=np.sqrt(rstar)
    ax=axes[0]
    ax.plot(aa,[limits(a)['E1'] for a in aa],color='#156f91',lw=2.5,label='Forgotten-prior penalty removed')
    ax.plot(aa,[limits(a)['B2'] for a in aa],color='#cc6b2c',lw=2.5,label='Cost of one missed feedback update')
    ax.axvline(astar,color='#59636a',ls=':',lw=1.5)
    ax.text(astar+.009,.88,f'Threshold\na = {astar:.4f}',color='#3a454d')
    ax.set(xlabel='Hidden-state persistence a',ylabel='Leading cost coefficient (cost / c²)',
           title='Why a persistence threshold appears',ylim=(0,1.12))
    ax.legend(loc='upper left',frameon=False,fontsize=9)
    ax=axes[1];cc=np.geomspace(.8,100,180)
    for a,color in [(.5,'#cc6b2c'),(.75,'#156f91')]:
        for est,style,short in [('steady_gain_reset','-','reset'),('population','--','population')]:
            yy=[family_pair(a,c,1.,estimator=est)['delta']/c**2 for c in cc]
            ax.plot(cc,yy,style,color=color,lw=2,label=f'a={a:g}, {short}')
        ax.axhline(limits(a)['delta'],color=color,ls=':',lw=1)
    ax.axhline(0,color='#59636a',lw=1)
    ax.set(xscale='log',xlabel='Coupling c',ylabel='(J₂ − J₁) / c²',
           title='Finite coupling still needs its own condition')
    ax.text(1.,-.175,'Below zero: two actions cost less',fontsize=10,color='#3a454d')
    ax.legend(frameon=False,fontsize=9,loc='upper right')
    for ax in axes:ax.grid(alpha=.15)
    fig.suptitle('Step 6B · one observation, corrected planner, delayed-observation family',fontsize=13)
    fig.savefig(HERE/'step6b_persistence_threshold.png',dpi=190)
    fig.savefig(HERE/'step6b_persistence_threshold.svg')


if __name__=='__main__':main()
