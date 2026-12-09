"""Plot the experiment from its saved numerical outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent

def main():
    summary=json.loads((HERE/'step9c_validation_summary.json').read_text());rows=summary['rows']
    target=[r for r in rows if r['case']=='harmful' and r['q']==2 and r['design']==0]
    target.sort(key=lambda r:r['N'])
    Ns=[32,128,512,2048,8192];cases=['beneficial','harmful','near_tie','original'];labels=['Beneficial','Harmful','Near tie','Original']
    n8=[r for r in rows if r['N']==8192];traj=[r for r in n8 if r['design']==0]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(14.6,5.3));blue='#426B98';green='#16877F';orange='#B8782F';xx=np.arange(5)
    a=axes[0]
    a.plot(xx,[r['first_order_rmse'] for r in target],'-o',color=blue,label='Linear approximation')
    a.plot(xx,[r['second_order_rmse'] for r in target],'-o',color=green,label='Linear + quadratic')
    a.set_yscale('log');a.set_xticks(xx,[str(n) for n in Ns]);a.set_xlabel('Training windows N');a.set_ylabel('Approximation error (RMS)')
    a.set_title('Explaining the earlier failure\nHarmful plant, previous input');a.legend(fontsize=8.6);a.grid(axis='y',alpha=.18)
    a=axes[1]
    for field,label,color,style in [('normal_first_covered','First-order normal',blue,'-o'),('normal_bias_only_covered','Bias correction only',orange,'--s'),('polynomial_only_covered','Quadratic polynomial quantiles',green,'-o')]:
        a.plot(xx,[100*r[field]/r['total'] for r in target],style,color=color,label=label,markersize=4)
    a.axhline(95,color='#68727C',ls='--',lw=1);a.set_ylim(0,101);a.set_xticks(xx,[str(n) for n in Ns]);a.set_xlabel('Training windows N');a.set_ylabel('Observed coverage (%)')
    a.set_title('Approximation coverage\nSame subgroup, 300 fresh fits');a.legend(fontsize=8.1,loc='lower right');a.grid(axis='y',alpha=.18)
    a=axes[2];x=np.arange(4);width=.34
    for q,offset,color,label in [(1,-width/2,blue,'Current observation'),(2,width/2,green,'Observation + previous input')]:
        yy=[100*next(r for r in traj if r['case']==case and r['q']==q)['finite_sign_certificates']/300 for case in cases]
        a.bar(x+offset,yy,width,color=color,label=label)
    a.set_xticks(x,labels,rotation=18);a.set_ylim(0,123);a.set_yticks([0,25,50,75,100]);a.set_ylabel('Fits with a sign certificate (%)')
    a.set_title('Population-known certificates\nTrajectory training, N = 8192');a.legend(fontsize=8.2,loc='upper right');a.grid(axis='y',alpha=.18);a.set_axisbelow(True)
    fig.suptitle('Second-order effects explain missing variation and support clearer execution comparisons',fontsize=16,fontweight='bold',x=.055,ha='left',y=.98)
    fig.subplots_adjust(left=.065,right=.985,top=.77,bottom=.25,wspace=.37)
    fig.text(.065,.12,'Left: RMS among stable fits. Middle: approximation intervals, without the proved remainder; unstable fits count as misses.',fontsize=10,color='#4F5A65')
    fig.text(.065,.071,'Right: independent known-population calibration + proved cubic bound + stability gate. This is not a data-only selector.',fontsize=10,color='#4F5A65')
    fig.text(.065,.025,'2,400 fresh validation datasets; 7,992 separate calibration datasets. All unstable fits and undetermined cases are retained.',fontsize=9.5,color='#4F5A65')
    fig.savefig(HERE/'step9c_second_order_validation.png',dpi=170);fig.savefig(HERE/'step9c_second_order_validation.svg');plt.close(fig)


if __name__ == "__main__":
    main()
