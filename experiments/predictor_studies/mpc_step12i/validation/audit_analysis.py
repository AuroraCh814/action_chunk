"""Independent physical second-order centers, rotated-metric bounds and inference."""
from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,sys
import numpy as np
from scipy.linalg import solve_discrete_lyapunov,cho_factor,cho_solve
from scipy.stats import binom
from scipy.optimize import brentq
from independent_expansion import geometry,evaluate
from independent_physical import cost
from audit_experiment import CONFIGS,BUDGETS
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=ROOT/'baseline' if (ROOT/'baseline').exists() else ROOT.parent
op=lambda x:float(np.linalg.norm(x,2))
sc=lambda x:float(np.asarray(x).item())
sym=lambda x:(x+x.T)/2

def metric_geometry(pop):
    M,b,Z,Sigma,c=[np.asarray(pop[k]) for k in ['M','b','Z','Sigma','c']];S=float(pop['S'])
    P=solve_discrete_lyapunov(M.T,S*c.T@c);w=S*c+b.T@P@M
    K=solve_discrete_lyapunov(M.T,np.eye(len(M)))
    T=np.linalg.cholesky(sym(K)).T;Ti=np.linalg.inv(T)
    return dict(M=M,b=b,Z=Z,Sigma=Sigma,w=w,r=S+sc(b.T@P@b),T=T,Ti=Ti,A=T@M@Ti,X=T@Sigma@T.T,bt=T@b,wt=w@Ti)

def bound(g,F0,Fhat,F1,F2):
    df=Fhat[:1]-F0[:1];R=Fhat[:1]-F0[:1]-F1[:1]-F2[:1]
    l=df@g['Z']@g['Ti'];l1=F1[:1]@g['Z']@g['Ti'];lr=R@g['Z']@g['Ti'];delta=l-l1
    A=g['A'];X=g['X'];E=g['bt']@l;Ah=A+E;q=op(Ah)
    if q>=1:return dict(available=False,q=q,bound=None)
    E1=g['bt']@l1
    X1=sym(solve_discrete_lyapunov(A,E1@X@A.T+A@X@E1.T))
    B=Ah@X@Ah.T-A@X@A.T
    Brem=B-X1+Ah@X1@Ah.T
    dc=op(B)/(1-q*q);dr=op(Brem)/(1-q*q)
    a=2*op(g['wt'])*op(X)*op(lr)
    b=2*op(g['wt'])*(dr*op(l)+op(X1)*op(delta))
    c=g['r']*(op(X)*op(delta)*(op(l)+op(l1))+dc*op(l)**2)
    return dict(available=True,q=q,bound=float(np.nextafter((a+b+c)*(1+1e-12)+1e-14,np.inf)),linear=a,covariance=b,quadratic=c)

def main():
    pops=json.loads((BASE/'mpc_step12g/population/population_constants.json').read_text())
    gs={};ms={}
    for cfg in CONFIGS:
        for p in [6,8]:
            pop=pops[f'{cfg["name"]}_p{p}'];gs[cfg['name'],p]=geometry(cfg,p,pop);ms[cfg['name'],p]=metric_geometry(pop)
    rows=[json.loads(x) for x in (ROOT/'analysis/fit_diagnostics.jsonl').read_text().splitlines()]
    lookup={(r['plant'],r['rep'],r['B'],r['p']):r for r in rows}
    psummary=json.loads((ROOT/'analysis/paired_summary.json').read_text())
    maxima={k:0. for k in ['linear','gram','planner','covariance','energy','quadratic','center','bound_relative','metric_contraction']}
    fail=[];count=0;intervals=0;pairrecords=[];data={}
    for ci,cfg in enumerate(CONFIGS):
        name=cfg['name']
        for rep in range(200):
            z=np.load(ROOT/'experiment/replicates'/f'c{ci}_r{rep:03d}.npz')
            for bi,B in enumerate(BUDGETS):
                for p in [6,8]:
                    g=gs[name,p];m=ms[name,p];r=lookup[name,rep,B,p];N=B+4-p;d=len(g['Phi'])
                    S=z[f'scatter_p{p}'][bi];F=z[f'F_p{p}'][bi]
                    a=S[:d,:d]/N-g['Phi'];c=(S[d:,:d]-g['G']@S[:d,:d])/N
                    v=evaluate(g,a,c);ac=cost(cfg,F,p,1);bb=bound(m,g['F'],F,v['F1'],v['F2'])
                    for k in ['linear','gram','planner','covariance','energy','quadratic']:
                        err=abs(v[k]-r[k]);maxima[k]=max(maxima[k],err)
                        if err>1e-10:fail.append(dict(plant=name,rep=rep,B=B,p=p,kind='component',field=k,error=err))
                    D0=pops[f'{name}_p{p}'];D0=float(D0['S'])*sc(np.asarray(D0['c'])@np.asarray(D0['Sigma'])@np.asarray(D0['c']).T)
                    ec=abs((v['Jcenter']-g['J0']+D0)-r['center']);maxima['center']=max(maxima['center'],ec)
                    eq=abs(bb['q']-r['metric_contraction']);maxima['metric_contraction']=max(maxima['metric_contraction'],eq)
                    if ec>1e-10 or eq>1e-10 or bb['available']!=r['available']:fail.append(dict(plant=name,rep=rep,B=B,p=p,kind='gate_or_center',center=ec,gate=eq))
                    if bb['available']:
                        intervals+=1;eb=abs(bb['bound']-r['bound'])/max(1.,bb['bound']);maxima['bound_relative']=max(maxima['bound_relative'],eb)
                        if eb>1e-8:fail.append(dict(plant=name,rep=rep,B=B,p=p,kind='bound_reconstruction',error=eb))
                        if not ac['stable'] or abs(ac['J']-v['Jcenter'])>bb['bound']+1e-10:fail.append(dict(plant=name,rep=rep,B=B,p=p,kind='bound_violation'))
                    data[name,B,rep,p]=dict(J=ac['J'],stable=ac['stable'],center=v['Jcenter'],bound=bb['bound'])
                    count+=1
    for cfg in CONFIGS:
        name=cfg['name']
        for B in BUDGETS:
            actual=[];centers=[];wins=0;positive=0;negative=0;paired_available=0
            for rep in range(200):
                a,b=data[name,B,rep,8],data[name,B,rep,6]
                if a['stable'] and b['stable']:
                    gap=a['J']-b['J'];actual.append(gap);centers.append(a['center']-b['center'])
                    wins+=gap<-(1e-10*max(1.,abs(a['J']),abs(b['J'])))
                if a['bound'] is not None and b['bound'] is not None:
                    paired_available+=1;c=a['center']-b['center'];rad=a['bound']+b['bound']
                    if c-rad>0:positive+=1
                    if c+rad<0:negative+=1
                    if a['stable'] and b['stable'] and abs(gap-c)>rad+1e-10:fail.append(dict(plant=name,B=B,rep=rep,kind='paired_interval'))
            old=next(r for r in psummary if r['plant']==name and r['B']==B);tail=.0025;n=200;k=wins
            lo=0. if k==0 else brentq(lambda x:binom.sf(k-1,n,x)-tail,0.,1.,xtol=1e-14)
            hi=1. if k==n else brentq(lambda x:binom.cdf(k,n,x)-tail,0.,1.,xtol=1e-14)
            cp=max(abs(np.array([lo,hi])-np.array(old['win_probability_CP'])))
            rec=dict(plant=name,B=B,n=200,wins=int(wins),actual_mean=float(np.mean(actual)),center_mean=float(np.mean(centers)),CP=[lo,hi],CP_error=cp,
                     paired_available=paired_available,certifies_p6=positive,certifies_p8=negative)
            if wins!=old['wins'] or abs(rec['actual_mean']-old['jointly_stable_gap_descriptive']['mean'])>1e-10 or cp>1e-10:fail.append(dict(**rec,kind='paired_summary'))
            pairrecords.append(rec)
    out=dict(independent_physical_expansion_checks=count,finite_individual_intervals=intervals,
             maximum_discrepancies=maxima,paired_checks=pairrecords,failures=fail)
    (HERE/'analysis_independent_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)
    if fail:raise AssertionError(fail[:3])

if __name__=='__main__':main()
