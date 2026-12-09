"""Fixed-protocol calibration and fresh full-predictor validation.

Run --phase calibration first, then --phase validation. No statistical
calibration uses the held-out fits. Population calibration is explicitly
an oracle benchmark, not a fitted bootstrap or a data-only procedure.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import norm
from step9c_second_order import *
from run_step9b_validation import simulate_batch

def key(ci,q,di,N):return f'c{ci}_q{q}_d{di}_N{N}'

def moments(mo,data,N):
    H,q=mo['H'],mo['q'];idx=[0]+list(range(2,H+2)) if q==1 else list(range(H+2))
    phi=data[:,:N,idx];Y=data[:,:N,H+2:]
    gram=phi.transpose(0,2,1)@phi/N;cross=Y.transpose(0,2,1)@phi/N
    An=mo['Vi']@gram@mo['Vi']-np.eye(mo['d'])
    Cn=root(mo['R'],True)@(cross-mo['G']@gram)@mo['Vi']
    ii=np.array(mo['A_indices']);ww=np.concatenate([Cn.reshape(len(data),-1),An[:,ii[:,0],ii[:,1]]],axis=1)
    return ww,Cn,An,gram,cross

def calibration(protocol):
    M=protocol['calibration_replicates'];NS=protocol['sample_sizes'];samples={};summaries=[]
    for ci,case in enumerate(plants()):
      models={q:build_second(case,q,protocol['H']) for q in [1,2]}
      for di,independent in enumerate([False,True]):
        for q in models:
          for N in NS:samples[key(ci,q,di,N)]=np.empty((M,4))
        for begin in range(0,M,20):
            reps=list(range(begin,min(begin+20,M)));seeds=[np.random.SeedSequence([protocol['seed_base'],0,ci,di,r]) for r in reps]
            data=simulate_batch(case,seeds,max(NS),protocol['H'],independent)
            for N in NS:
              for q,mo in models.items():
                ww,CC,AA,_,_=moments(mo,data,N);c=ww[:,:mo['nc']]
                lin=ww@mo['linear'];gram=-np.einsum('ij,bij->b',mo['direction'],CC@AA)
                plan=np.einsum('bi,ij,bj->b',c,mo['Qplanner'],c)
                ctl=np.einsum('bi,ij,bj->b',c,mo['Qcost'],c)
                samples[key(ci,q,di,N)][reps]=np.column_stack([lin,gram,plan,ctl])
            if begin%200==0:print('calibration',case[0],di,min(begin+20,M),'/',M,flush=True)
        for q,mo in models.items():
          for N in NS:
            pp=samples[key(ci,q,di,N)];lin=pp[:,0];quad=pp[:,1:].sum(axis=1);pol=lin+quad;ordered=np.sort(pol)
            st=polynomial_statistics(mo,N,independent);lo,hi=[ordered[k-1] for k in protocol['calibration_order_statistics']]
            summaries.append(dict(key=key(ci,q,di,N),case=case[0],q=q,design=di,N=N,replicates=M,
                q_lower=lo,q_upper=hi,population_gap=mo['gap'],**st,
                empirical_polynomial_mean=float(pol.mean()),empirical_quadratic_mean=float(quad.mean()),
                empirical_linear_variance=float(np.var(lin,ddof=1)),empirical_quadratic_variance=float(np.var(quad,ddof=1)),
                empirical_linear_quadratic_covariance=float(np.cov(lin,quad)[0,1]),empirical_polynomial_sd=float(np.std(pol,ddof=1))))
        np.savez_compressed(HERE/'step9c_calibration_samples.npz',**samples)
        (HERE/'step9c_calibration_summary.json').write_text(json.dumps(summaries,indent=2,default=json_default))
    print('Calibration complete:',M*8,'independent simulated training datasets;',len(summaries),'fixed groups.',flush=True)

def validation(protocol):
    cal={r['key']:r for r in json.loads((HERE/'step9c_calibration_summary.json').read_text())}
    reps=protocol['validation_replicates'];NS=protocol['sample_sizes'];z95=float(norm.ppf(.975));records=[];GG=[];FF=[];WW=[]
    for ci,case in enumerate(plants()):
      models={q:build_second(case,q,protocol['H']) for q in [1,2]}
      for di,independent in enumerate([False,True]):
        for begin in range(0,reps,20):
            rr=list(range(begin,min(begin+20,reps)));seeds=[np.random.SeedSequence([protocol['seed_base'],1,ci,di,r]) for r in rr]
            data=simulate_batch(case,seeds,max(NS),protocol['H'],independent)
            for N in NS:
              for q,mo in models.items():
                cc=cal[key(ci,q,di,N)];ww,CC,AA,gram,cross=moments(mo,data,N)
                fitted=np.linalg.solve(gram,cross.transpose(0,2,1)).transpose(0,2,1)
                w1=z95*np.sqrt(cc['linear_variance']);w2=z95*np.sqrt(cc['gaussian_polynomial_variance']);mu=cc['polynomial_mean']
                for j,r in enumerate(rr):
                    G=fitted[j];F=planner(G,q);v=[cost(*full_blocks(*case[1:],F,h)) for h in [1,2]];stable=all(x['stable'] for x in v)
                    delta=v[1]['J']-v[0]['J'] if stable else None;err=delta-mo['gap'] if stable else None
                    ex=evaluate_expansion(mo,CC[j],AA[j],F);bound=ex['cubic_bound'];gate=bool(np.isfinite(bound))
                    if gate:assert stable
                    lo,hi=cc['q_lower'],cc['q_upper'];cert_choice=0
                    if gate:
                        if mo['gap']+hi+bound<0:cert_choice=2
                        elif mo['gap']+lo-bound>0:cert_choice=1
                    row=dict(case=case[0],q=q,method='observation_only' if q==1 else 'previous_input',design=di,
                        mode='independent_stationary_windows' if independent else 'stationary_trajectory',N=N,rep=r,
                        seed_entropy=[protocol['seed_base'],1,ci,di,r],matrix_row=len(GG),stable=stable,h1=v[0],h2=v[1],gap=delta,
                        population_gap=mo['gap'],gap_error=err,**ex,
                        first_order_residual=err-ex['linear'] if stable else None,
                        second_order_residual=err-ex['polynomial'] if stable else None,
                        normal_first_covered=bool(stable and abs(err)<=w1),
                        normal_bias_only_covered=bool(stable and abs(err-mu)<=w1),
                        normal_gaussian_second_covered=bool(stable and abs(err-mu)<=w2),
                        polynomial_only_covered=bool(stable and lo<=err<=hi),
                        polynomial_calibration_covers_itself=bool(lo<=ex['polynomial']<=hi),
                        finite_gate=gate,finite_interval_miss=bool(gate and not lo-bound<=err<=hi+bound),
                        finite_cubic_bound_violation=bool(gate and abs(err-ex['polynomial'])>bound+1e-9),
                        finite_choice=cert_choice,finite_choice_wrong=bool(cert_choice and cert_choice!=(2 if delta<0 else 1)),
                        finite_preserves_population=bool(cert_choice and cert_choice==(2 if mo['gap']<0 else 1)),
                        polynomial_lower=lo,polynomial_upper=hi,polynomial_mean=mu,normal_first_width=w1,normal_second_width=w2)
                    if not gate:row['cubic_bound']=None
                    records.append(row);H=protocol['H'];pg=np.full((H,H+2),np.nan);pg[:,:H+q]=G;GG.append(pg)
                    pf=np.full((H,2),np.nan);pf[:,:q]=F;FF.append(pf)
                    pw=np.full(198,np.nan);pw[:mo['moment_dim']]=ww[j];WW.append(pw)
            if begin%100==0:print('validation',case[0],di,min(begin+20,reps),'/',reps,flush=True)
    np.savez_compressed(HERE/'step9c_full_fits_and_moments.npz',G=np.array(GG),F=np.array(FF),moments=np.array(WW))
    (HERE/'step9c_raw.json').write_text(json.dumps(records,separators=(',',':'),default=json_default))
    print('Fresh validation complete:',reps*8,'datasets;',len(records),'paired comparisons.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['calibration','validation'],required=True);args=parser.parse_args()
    protocol=json.loads((HERE/'protocol_step9c.json').read_text())
    (calibration if args.phase=='calibration' else validation)(protocol)
