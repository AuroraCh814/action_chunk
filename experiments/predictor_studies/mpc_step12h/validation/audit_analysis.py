"""Independent physical-coordinate signed attribution and paired inference audit."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,hashlib
import numpy as np
from scipy.linalg import solve_discrete_lyapunov,block_diag,cho_factor,cho_solve
from scipy.stats import binom
from scipy.optimize import brentq
from independent_physical import maps
from audit_experiment import CONFIGS,BUDGETS

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
OLD=ROOT.parent/'mpc_step12g'

def differential(G,F,E,q):
    U=G[:,q:];Z=G[:,:q];dU=E[:,q:];dZ=E[:,:q]
    return -cho_solve(cho_factor(np.eye(10)+U.T@U),dU.T@(Z+U@F)+U.T@(dZ+dU@F))

def main():
    pop=json.loads((OLD/'population/population_constants.json').read_text())
    geometry={}
    for cfg in CONFIGS:
        for p in range(1,9):
            c=pop[cfg['name']+'_p'+str(p)];G=np.asarray(c['population']['G']);F=np.asarray(c['population']['F']);f=F[:1]
            T,b,Q,Z,y=maps(cfg,p);M=T+b@f@Z
            S=solve_discrete_lyapunov(M,Q);P=solve_discrete_lyapunov(M.T,y.T@y+(f@Z).T@(f@Z))
            w=f@Z+b.T@P@M;g=2*w@S@Z.T;r=1+(b.T@P@b).item()
            geometry[cfg['name'],p]=dict(G=G,F=F,T=T,b=b,Q=Q,Z=Z,M=M,S=S,P=P,w=w,g=g,r=r,Sig=block_diag(np.asarray(c['Gamma']),np.eye(10)))
    diagnostics=[json.loads(s) for s in (ROOT/'analysis/signed_diagnostics.jsonl').read_text().splitlines()]
    lookup={(d['plant'],d['rep'],d['B'],d['p']):d for d in diagnostics}
    fields=['linear_action','covariance_signed','quadratic','score','gram_signed','planner_signed','change']
    maxima={k:0. for k in fields};failures=[];count=0
    for ci,cfg in enumerate(CONFIGS):
        name=cfg['name']
        for rep in range(200):
            z=np.load(ROOT/'experiment/replicates'/f'c{ci}_r{rep:03d}.npz')
            for bi,B in enumerate(BUDGETS):
                for p in range(1,9):
                    g=geometry[name,p];G=z[f'G_p{p}'][bi];F=z[f'F_p{p}'][bi];S=z[f'scatter_p{p}'][bi];d=2*p-1+10;N=B+4-p
                    df=F[:1]-g['F'][:1];L=df@g['Z'];Mhat=g['M']+g['b']@L
                    hat=solve_discrete_lyapunov(Mhat,g['Q']);linear=(g['g']@df.T).item()
                    covariance=2*(g['w']@(hat-g['S'])@L.T).item();quad=g['r']*(L@hat@L.T).item()
                    E0=cho_solve(cho_factor(g['Sig']),((S[d:,:d]-g['G']@S[:d,:d])/N).T).T
                    score=(g['g']@differential(g['G'],g['F'],E0,2*p-1)[:1].T).item()
                    linearfit=(g['g']@differential(g['G'],g['F'],G-g['G'],2*p-1)[:1].T).item()
                    actual=dict(linear_action=linear,covariance_signed=covariance,quadratic=quad,score=score,gram_signed=linearfit-score,planner_signed=linear-linearfit,change=linear+covariance+quad)
                    saved=lookup[name,rep,B,p]
                    for k in fields:
                        diff=abs(actual[k]-saved[k]);maxima[k]=max(maxima[k],diff)
                        if diff>1e-9:failures.append(dict(plant=name,rep=rep,B=B,p=p,field=k,error=diff))
                    count+=1
    rows=[json.loads(s) for s in (ROOT/'experiment/learned_performance.jsonl').read_text().splitlines()]
    primary=json.loads((ROOT/'analysis/primary_comparisons.json').read_text())
    paired=json.loads((ROOT/'analysis/paired_comparisons.json').read_text())
    pairs=[]
    for name,B,pa,pb in [(CONFIGS[0]['name'],1620000,8,6),(CONFIGS[1]['name'],1620000,8,7),(CONFIGS[0]['name'],8192,8,6)]:
        group=sorted([x for x in rows if x['plant']==name and x['B']==B],key=lambda x:x['rep'])
        vals=[];wins=0
        for row in group:
            a=row['controllers'][f'p{pa}']['h1'];b=row['controllers'][f'p{pb}']['h1']
            if a['stable'] and b['stable']:
                v=a['J']-b['J'];vals.append(v)
                wins+=v<-(1e-10*max(1.,abs(a['J']),abs(b['J'])))
            elif a['stable']:wins+=1
        saved=next(x for x in paired if x['kind']=='paired_history' and x['plant']==name and x['B']==B and x['p_a']==pa and x['p_b']==pb)
        rec=dict(plant=name,B=B,p_a=pa,p_b=pb,n=len(group),wins=int(wins),mean=float(np.mean(vals)),median=float(np.median(vals)),mean_error=abs(np.mean(vals)-saved['jointly_stable_gap_descriptive']['mean']),wins_match=wins==saved['wins'])
        if B==1620000:
            # Invert the binomial tail directly, independently of beta quantile.
            n=len(group);k=int(wins);tail=.0125
            lo=0. if not k else brentq(lambda q:binom.sf(k-1,n,q)-tail,0.,1.,xtol=1e-14)
            hi=1. if k==n else brentq(lambda q:binom.cdf(k,n,q)-tail,0.,1.,xtol=1e-14)
            rec['CP_direct_binomial']=[lo,hi];rec['CP_error']=max(abs(np.array([lo,hi])-np.array(saved['unconditional_win_probability_CP'])))
            if rec['CP_error']>1e-12:failures.append(rec)
        la=[lookup[name,r['rep'],B,pa]['change']-lookup[name,r['rep'],B,pb]['change'] for r in group]
        qu=[lookup[name,r['rep'],B,pa]['quadratic']-lookup[name,r['rep'],B,pb]['quadratic'] for r in group]
        rec['learning_gap_mean']=float(np.mean(la));rec['quadratic_gap_mean']=float(np.mean(qu))
        if rec['mean_error']>1e-12 or not rec['wins_match']:failures.append(rec)
        pairs.append(rec)
    out=dict(physical_coordinate_diagnostic_checks=count,max_component_discrepancies=maxima,paired_checks=pairs,failures=failures)
    (HERE/'analysis_independent_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)
    if failures:raise AssertionError(failures)

if __name__=='__main__':main()
