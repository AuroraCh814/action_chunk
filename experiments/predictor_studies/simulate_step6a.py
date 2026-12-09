"""Physical trajectory check, using paired noise and literal window filters.

These simulations check population controllers; they do not fit finite-data
predictors. The covariance calculations remain the primary cost estimates.
"""
import json
import numpy as np
from scipy.stats import t as student_t
from step6a_estimators import *


def simulate(config,p,seed,replicates=64,burn=2000,horizon=20000):
    A,B,C,W,V=matrices(config);n,m,d=A.shape[0],B.shape[1],C.shape[0]
    o=oracle(A,B,C,W,V);plan=plan_gain(A,B,C,10,o,'riccati')
    pop=population_predictor(A,B,C,np.eye(m),W,V,p,10)
    choices=[(est,h) for est in ['population','steady_gain_reset','recursive_kf'] for h in [1,2]]
    nc=len(choices);rng=np.random.default_rng(seed)
    x=np.zeros((nc,replicates,n));prior=x.copy()
    ys=np.zeros((nc,replicates,p,d));us=np.zeros((nc,replicates,p-1,m))
    held=np.zeros((nc,replicates,2*m));acc=np.zeros((nc,replicates))
    for t in range(burn+horizon):
        v=rng.multivariate_normal(np.zeros(d),V,size=replicates)
        y=x@C.T+v[None,:,:]
        post=prior+(y-prior@C.T)@o['L'].T
        if p>1:ys[:,:,:-1]=ys[:,:,1:]
        ys[:,:,-1]=y
        for k,(est,h) in enumerate(choices):
            if t%h:continue
            if est=='recursive_kf':estimate=post[k]
            else:
                estimate=np.zeros((replicates,n))
                gains=pop['filter_gains'] if est=='population' else [o['L']]*p
                for i,gain in enumerate(gains):
                    estimate=estimate+(ys[k,:,i]-estimate@C.T)@gain.T
                    if i<p-1:estimate=estimate@A.T+us[k,:,i]@B.T
            held[k]=estimate@plan[:2*m].T
        u=np.stack([held[k,:,(t%h)*m:(t%h+1)*m] for k,(_,h) in enumerate(choices)])
        if t>=burn:acc+=(y*y).sum(axis=-1)+(u*u).sum(axis=-1)
        if p>1:
            if p>2:us[:,:,:-1]=us[:,:,1:]
            us[:,:,-1]=u
        w=rng.multivariate_normal(np.zeros(n),W,size=replicates)
        x=x@A.T+u@B.T+w[None,:,:]
        prior=post@A.T+u@B.T
    vals=acc/horizon;refs=run_config(config,ps=(p,),hs=(1,2));out=[];gaps=[]
    quantile=float(student_t.ppf(.975,replicates-1))
    def stats(vec,truth):
        mean=float(vec.mean());se=float(vec.std(ddof=1)/np.sqrt(replicates))
        return dict(mean=mean,standard_error=se,ci95=[mean-quantile*se,mean+quantile*se],
                    analytical=truth,z_error=abs(mean-truth)/max(se,1e-15))
    for k,(est,h) in enumerate(choices):
        ref=next(r for r in refs if r['estimator']==est and r['h']==h)
        out.append(dict(estimator=est,h=h,**stats(vals[k],ref['J'])))
    for k in [0,2,4]:
        truth=out[k+1]['analytical']-out[k]['analytical']
        gaps.append(dict(estimator=choices[k][0],**stats(vals[k+1]-vals[k],truth)))
    return dict(case=config['case'],p=p,seed=seed,replicates=replicates,burn_in=burn,
                measured_steps=horizon,costs=out,paired_gaps=gaps)


def main():
    data=json.loads((HERE/'step6a_results.json').read_text())
    configs=[(config2(c,.75,1.),1) for c in [0.,.65,1.]]
    configs.append((next(c for c in data['configs'] if c['case']=='four_state_08'),8))
    results=[]
    for i,(config,p) in enumerate(configs):
        r=simulate(config,p,2026101920+i);results.append(r)
        print(config['case'],[(x['estimator'],round(x['mean'],6),round(x['standard_error'],6)) for x in r['paired_gaps']],flush=True)
    worst=max(x['z_error'] for r in results for x in r['costs']+r['paired_gaps'])
    assert worst<5.,worst
    report=dict(purpose='Independent physical trajectory validation of population controllers; not finite-data training.',
                shared_noise='Within each system, all six controllers receive identical physical process and measurement noise for each replicate.',
                selection='Three coupling regimes plus four_state_08 at p=8, selected after the grid as diagnostics; not held-out discovery evidence.',
                results=results,max_standard_error_discrepancy=worst)
    (HERE/'step6a_simulation.json').write_text(json.dumps(report,indent=2));print('max standardized discrepancy',worst)


if __name__=='__main__':main()
