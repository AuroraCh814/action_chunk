"""Fresh full-predictor validation using the pre-specified Step 9B protocol."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm
from step9b_directional import *

def simulate_batch(case,seeds,N,H,independent):
    count=len(seeds);A,B,W,V=case[1:];items=[('y',0),('u',-1)]+[('u',j) for j in range(H)]+[('y',j) for j in range(1,H+1)]
    if independent:
        L=np.linalg.cholesky(raw_cov(A,B,W,V,items))
        return np.stack([np.random.default_rng(s).standard_normal((N,len(items)))@L.T for s in seeds])
    length=N+H+2;P=lyap(A,W+np.outer(B,B));LP=np.linalg.cholesky(P);LW=np.linalg.cholesky(W)
    noises=[];initial=[]
    for seed in seeds:
        rng=np.random.default_rng(seed);initial.append(LP@rng.standard_normal(2));noises.append(rng.standard_normal((length,4)))
    noises=np.array(noises);x=np.array(initial);ys=np.empty((count,length));us=noises[:,:,0]
    for t in range(length):
        ys[:,t]=x[:,0]+np.sqrt(V)*noises[:,t,3]
        x=x@A.T+us[:,t,None]*B+noises[:,t,1:3]@LW.T
    return np.stack([ys[:,1:N+1],us[:,:N]]+[us[:,1+j:N+1+j] for j in range(H)]+[ys[:,2+j:N+2+j] for j in range(H)],axis=2)

def main():
    here=Path(__file__).resolve().parent;protocol=json.loads((here/'protocol_step9b.json').read_text());H=protocol['H'];NS=protocol['sample_sizes'];reps=protocol['replicates_per_case_per_design']
    records=[];GG=[];FF=[];population=[];z95=float(norm.ppf(.975));rng_ids=set()
    for ci,case in enumerate(plants()):
      models={q:build(case,q,H) for q in [1,2]}
      for q,mo in models.items():population.append(population_report(mo))
      for di,independent in enumerate([False,True]):
        mode='independent_stationary_windows' if independent else 'stationary_trajectory'
        cert={(q,N):confidence(mo,N,independent) for q,mo in models.items() for N in NS}
        for begin in range(0,reps,20):
            ii=list(range(begin,min(begin+20,reps)));seeds=[np.random.SeedSequence([protocol['seed_base'],ci,di,r]) for r in ii]
            for r in ii:
                key=(protocol['seed_base'],ci,di,r);assert key not in rng_ids;rng_ids.add(key)
            data=simulate_batch(case,seeds,max(NS),H,independent)
            for N in NS:
                for q,mo in models.items():
                    idx=[0]+list(range(2,H+2)) if q==1 else list(range(H+2));phi=data[:,:N,idx];Y=data[:,:N,H+2:]
                    gram=phi.transpose(0,2,1)@phi/N;cross=Y.transpose(0,2,1)@phi/N
                    fitted=np.linalg.solve(gram,cross.transpose(0,2,1)).transpose(0,2,1)
                    cc=cert[q,N];sd=np.sqrt(cc['finite_N_linear_variance']);width=z95*sd
                    for k,r in enumerate(ii):
                        G=fitted[k];F=planner(G,q);v=[cost(*full_blocks(*case[1:],F,h)) for h in [1,2]];stable=all(x['stable'] for x in v)
                        delta=v[1]['J']-v[0]['J'] if stable else None
                        An=mo['Vi']@gram[k]@mo['Vi'];Cn=root(mo['R'],True)@(cross[k]-mo['G']@gram[k])@mo['Vi']
                        linear=float(np.sum(mo['direction']*Cn));gaperr=delta-mo['gap'] if stable else None
                        gainlinear=(mo['J']@Cn.reshape(-1)).reshape(2,q);gainerr=F[:2]-mo['Fa']
                        choice=2 if stable and delta+width<0 else (1 if stable and delta-width>0 else 0)
                        row=dict(case=case[0],method='observation_only' if q==1 else 'previous_input',mode=mode,N=N,rep=r,
                            seed_entropy=[protocol['seed_base'],ci,di,r],G_row_index=len(GG),stable=stable,h1=v[0],h2=v[1],gap=delta,population_gap=mo['gap'],
                            linear_influence=linear,gap_error=gaperr,nonlinear_remainder=gaperr-linear if stable else None,
                            gain_error=nf(gainerr),gain_linear_error=nf(gainerr-gainlinear),gram_error=n2(An-np.eye(mo['d'])),score_norm=nf(Cn),
                            finite_directional_bound=cc['directional_linear_bound'],finite_directional_miss=bool(abs(linear)>cc['directional_linear_bound']),
                            finite_gap_bound=cc['finite_gap_bound'],finite_ranking_certified=cc['ranking_certified'],
                            approximate_95_half_width=width,approximate_95_covers=bool(stable and abs(gaperr)<=width),approximate_choice=choice,
                            approximate_choice_wrong=bool(choice and choice!=(2 if mo['gap']<0 else 1)))
                        if cc['finite_gap_bound'] is not None:row['finite_gap_covers']=bool(stable and abs(gaperr)<=cc['finite_gap_bound'])
                        records.append(row);pG=np.full((H,H+2),np.nan);pG[:,:H+q]=G;GG.append(pG);pF=np.full((H,2),np.nan);pF[:,:q]=F;FF.append(pF)
            if begin%100==0:print(case[0],mode,'completed',min(begin+20,reps),'of',reps,flush=True)
    summaries=[]
    for case in plants():
      for method in ['observation_only','previous_input']:
       for mode in ['stationary_trajectory','independent_stationary_windows']:
        for N in NS:
          rr=[x for x in records if (x['case'],x['method'],x['mode'],x['N'])==(case[0],method,mode,N)];good=[x for x in rr if x['stable']]
          gap=np.array([x['gap'] for x in good]);lin=np.array([x['linear_influence'] for x in rr]);rem=np.array([x['nonlinear_remainder'] for x in good]);selected=[x for x in rr if x['approximate_choice']]
          summaries.append(dict(case=case[0],method=method,mode=mode,N=N,total=len(rr),stable=len(good),unstable=len(rr)-len(good),population_gap=rr[0]['population_gap'],
            mean_gap=float(gap.mean()) if len(gap) else None,gap_sd=float(gap.std(ddof=1)) if len(gap)>1 else None,h2_wins=int(np.sum(gap<0)),
            predicted_linear_sd=rr[0]['approximate_95_half_width']/z95,empirical_linear_sd=float(lin.std(ddof=1)),
            nonlinear_rmse=float(np.sqrt(np.mean(rem*rem))) if len(rem) else None,approximate_95_covered=sum(x['approximate_95_covers'] for x in rr),
            approximate_selected=len(selected),approximate_wrong=sum(x['approximate_choice_wrong'] for x in rr),
            finite_directional_misses=sum(x['finite_directional_miss'] for x in rr),finite_gap_bound=rr[0]['finite_gap_bound'],finite_ranking_certified=rr[0]['finite_ranking_certified']))
    np.savez_compressed(here/'step9b_full_fits.npz',G=np.array(GG),F=np.array(FF))
    def encode(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError('Unsupported report value: '+type(x).__name__)
    (here/'step9b_raw.json').write_text(json.dumps(records,separators=(',',':'),default=encode))
    (here/'step9b_validation_summary.json').write_text(json.dumps(dict(training_datasets=len(rng_ids),paired_comparisons=len(records),population=population,rows=summaries),indent=2,default=encode))
    print(json.dumps(dict(training_datasets=len(rng_ids),pairs=len(records),N8192=[x for x in summaries if x['N']==8192]),indent=2,default=encode),flush=True)

if __name__=='__main__':main()
