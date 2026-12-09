"""Fixed-protocol fresh experiment. Truth is used only by simulator/auditor."""
import json,sys,time,os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mpc_step9b'))
from step9b_directional import plants,raw_cov,planner,build,full_blocks,cost
from step10a_selector import select,point_choice

def wishart_scatter(rng,cov,df):
    # Bartlett factor gives the exact Gaussian X.T@X law without materializing
    # all df rows. Independent increments implement nested sample sizes.
    d=len(cov);T=np.zeros((d,d))
    for i in range(d):
        T[i,i]=np.sqrt(rng.chisquare(df-i));T[i,:i]=rng.standard_normal(i)
    L=np.linalg.cholesky(cov);R=L@T;return R@R.T

def jd(x):
    if isinstance(x,(np.integer,np.floating)):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.bool_):return bool(x)
    raise TypeError(type(x).__name__)

def main():
    protocol=json.loads((HERE/'protocol_step10a.json').read_text());H=protocol['H'];records=[];fits=[];sfit=[];scal=[];Gsave=[];Fsave=[];started=time.monotonic()
    prefix=os.environ.get('STEP10_OUTPUT_PREFIX','step10a')
    for ci,case in enumerate(plants()[:3]):
        if 'STEP10_CASE' in os.environ and ci!=int(os.environ['STEP10_CASE']):continue
        A,B,W,V=case[1:];a=A[1,1];c=A[0,1];g0=c*c*(W[1,1]+1)/(1-a*a)+W[0,0]+V;g1=a*(g0-W[0,0]-V);theta=np.array([a,c,g0,g1])
        items=[('y',0),('u',-1)]+[('u',j) for j in range(H)]+[('y',j) for j in range(1,H+1)]
        Kfit=raw_cov(A,B,W,V,items);Kid=raw_cov(A,B,W,V,[('u',0),('y',2),('y',3)])
        pops={q:build(case,q,H)['gap'] for q in [1,2]}
        for rep in range(int(os.environ.get('STEP10_REP_BEGIN',0)),int(os.environ.get('STEP10_REP_END',protocol['replicates_per_plant']))):
            entropy=[protocol['seed_base'],protocol['seed_namespace'],ci,rep];rngfit=np.random.default_rng(np.random.SeedSequence(entropy+[0]));rngid=np.random.default_rng(np.random.SeedSequence(entropy+[1]))
            S=np.zeros((3,3));last=0;IDs={}
            for n in protocol['identification_sizes']:
                S=S+wishart_scatter(rngid,Kid,n-last);last=n;IDs[n]=(S.copy(),len(scal));scal.append(S.copy())
            S=np.zeros_like(Kfit);last=0
            for nf in protocol['fit_sizes']:
                S=S+wishart_scatter(rngfit,Kfit,nf-last);last=nf;sid=len(sfit);sfit.append(S.copy())
                for q in [1,2]:
                    ix=[0]+list(range(2,H+2)) if q==1 else list(range(H+2));G=np.linalg.solve(S[np.ix_(ix,ix)],S[H+2:,ix].T).T;F=planner(G,q);fi=len(fits)
                    v=[cost(*full_blocks(A,B,W,V,F,h)) for h in [1,2]];stable=all(x['stable'] for x in v);gap=v[1]['J']-v[0]['J'] if stable else None
                    fits.append(dict(case=case[0],rep=rep,N_fit=nf,history=q,seed_entropy=entropy,fit_scatter_index=sid,stable=stable,costs=v,gap=gap,population_gap=pops[q]))
                    pad=np.full((H,H+2),np.nan);pad[:,:H+q]=G;Gsave.append(pad);fp=np.full((H,2),np.nan);fp[:,:q]=F;Fsave.append(fp)
                    for n,(SS,cid) in IDs.items():
                        ans=select(F,SS,n,protocol['delta_per_fixed_identification_size'],protocol['maximum_interval_leaves']);base=point_choice(F,SS,n)
                        truth=2 if stable and gap<0 else (1 if stable and gap>0 else 0)
                        conf=ans['confidence'];contains=None
                        if conf['available']:
                            box=np.array(conf['box']);contains=bool(np.all(theta>=box[:,0]) and np.all(theta<=box[:,1]))
                        records.append(dict(fit_index=fi,identification_scatter_index=cid,N_id=n,selector=ans,point_choice=base,true_best=truth,
                            wrong_certificate=bool(ans['choice'] and ans['choice']!=truth),wrong_point_choice=bool(base and base!=truth),
                            confidence_contains_truth=contains,gap_covered=bool(ans['gate'] and stable and ans['gap'][0]<=gap<=ans['gap'][1]),
                            learned_population_reversal=bool(stable and gap*pops[q]<0),certified_reversal=bool(ans['choice'] and stable and gap*pops[q]<0)))
            if (rep+1)%10==0:print(f'{case[0]}: {rep+1}/{protocol["replicates_per_plant"]}; comparisons={len(records)}; seconds={time.monotonic()-started:.1f}',flush=True)
    (HERE/(prefix+'_raw.json')).write_text(json.dumps(dict(protocol=protocol,fits=fits,records=records),default=jd))
    np.savez_compressed(HERE/(prefix+'_sufficient_statistics.npz'),fit_scatter=np.array(sfit),identification_scatter=np.array(scal),G=np.array(Gsave),F=np.array(Fsave))
    print(json.dumps(dict(fits=len(fits),comparisons=len(records),seconds=time.monotonic()-started),indent=2),flush=True)

if __name__=='__main__':main()
