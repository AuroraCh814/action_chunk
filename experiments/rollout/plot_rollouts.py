"""Paper figures from simulated data, never from analytical cost curves.

Style adapted from Chen Liu, figures4papers scientific-figure-making guidance,
https://github.com/ChenLiu-1996/figures4papers,
commit b709de17da7e8f9a72e51a5de5bced924a01eeab, CC BY-NC 4.0.
Changes implement domain-specific time series, paired uncertainty, and labels.
"""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from scipy.stats import t as student_t

ROOT=Path(__file__).resolve().parent
PALETTE={'blue_main':'#0F4D92','red_strong':'#B64342','teal':'#42949E',
         'violet':'#9A4D8E','neutral':'#767676'}

@dataclass(frozen=True)
class FigureStyle:
    font_size: float=15
    axes_linewidth: float=1.8

def apply_publication_style(style=FigureStyle()):
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Helvetica','Arial'],
        'font.size':style.font_size,'axes.labelsize':style.font_size,
        'axes.titlesize':style.font_size,'axes.linewidth':style.axes_linewidth,
        'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
        'legend.fontsize':13,'xtick.labelsize':13,'ytick.labelsize':13,
        'xtick.major.width':1.3,'ytick.major.width':1.3,'xtick.major.size':5,
        'ytick.major.size':5,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'savefig.facecolor':'white','axes.unicode_minus':True,'mathtext.fontset':'dejavusans'})

def finalize_figure(fig,out_path,formats=('pdf','png','svg'),dpi=300):
    fig.tight_layout(pad=1.05,rect=(0,0,1,.88))
    out_path=Path(out_path);out_path.parent.mkdir(exist_ok=True,parents=True)
    for fmt in formats:fig.savefig(out_path.with_suffix('.'+fmt),dpi=dpi,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)

def curve(ax,time,samples,color,label,linestyle='-',scale=None):
    if scale is not None:samples=samples*scale[None,:]
    mean=samples.mean(axis=0)
    half=student_t.ppf(.975,len(samples)-1)*samples.std(axis=0,ddof=1)/np.sqrt(len(samples))
    ax.fill_between(time,mean-half,mean+half,color=color,alpha=.20,linewidth=0)
    ax.plot(time,mean,color=color,label=label,lw=2.4,ls=linestyle)
    return mean

def base_axes():
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.5))
    for i,ax in enumerate(axes):
        ax.set_title([r'(a) $e=0$',r'(b) $e=1/3$'][i],pad=10)
        ax.set_xlabel(r'Physical time $t$')
        ax.set_xlim(0,2000);ax.set_xticks([0,500,1000,1500,2000])
        ax.yaxis.set_major_locator(MaxNLocator(5));ax.grid(False)
    return fig,axes

def main():
    apply_publication_style()
    data=[np.load(ROOT/'data'/f'rollout_case{i}.npz') for i in range(2)]
    for cumulative in (False,True):
        fig,axes=base_axes()
        for i,ax in enumerate(axes):
            z=data[i];t=z['time'];samples=z['cluster_mean_cost']
            for j,label,color,style in [(0,r'Replan every step, $h=1$',PALETTE['red_strong'],'--'),
                                      (1,r'Execute two actions, $h=2$',PALETTE['blue_main'],'-')]:
                curve(ax,t,samples[:,j],color,label,style,scale=t if cumulative else None)
            ax.set_ylabel('Cumulative cost' if cumulative else 'Running average cost')
            ax.set_ylim(bottom=0)
            if cumulative:
                formatter=ScalarFormatter(useMathText=True);formatter.set_powerlimits((0,0));ax.yaxis.set_major_formatter(formatter)
            else:
                ax.set_ylim(0,[180,560][i])
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.0),ncol=2,columnspacing=2)
        finalize_figure(fig,ROOT/'figures'/('cumulative_cost' if cumulative else 'running_cost'))
    fig,axes=base_axes()
    for i,ax in enumerate(axes):
        z=data[i];t=z['time'];samples=z['cluster_mean_cost']
        ax.axhline(0,color='#767676',lw=1.3,zorder=0)
        for j,label,color,style in [(2,'Half gain',PALETTE['red_strong'],'--'),
                                  (4,'Best static gain (oracle)',PALETTE['violet'],'-.'),
                                  (3,'Learned history',PALETTE['teal'],'-')]:
            curve(ax,t,samples[:,j]-samples[:,1],color,label,style)
        ax.set_ylabel('Cost relative to the chunk')
        ax.set_ylim([(-14,2),(-42,15)][i])
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.0),ncol=3,columnspacing=2)
    finalize_figure(fig,ROOT/'figures/calibration_cost_gap')

if __name__=='__main__':main()
