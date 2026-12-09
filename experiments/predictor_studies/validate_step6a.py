"""Independent literal timing and pathwise checks of Step 6A."""
import json
import numpy as np
from step6a_estimators import *
from validate_step4a import reference_stationary
from validate_step5 import reference_kf


def literal_window(A,B,C,gains,ys,us):
    x=np.zeros(A.shape[0])
    for i,gain in enumerate(gains):
        x=x+gain@(ys[i]-C@x)
        if i<len(gains)-1:x=A@x+B@us[i]
    return x


def pathwise(A,B,C,W,V,o,p,gains,Z,seed):
    rng=np.random.default_rng(seed);n,m,d=A.shape[0],B.shape[1],C.shape[0]
    x=rng.normal(size=n);prior=np.zeros(n)
    ys=[];us=[];priors=[];innov=[];err=0.;linear=0.
    T,Rs=error_maps(A,C,gains,o['L'])
    for t in range(160):
        y=C@x+rng.multivariate_normal(np.zeros(d),V);xi=y-C@prior
        post=prior+o['L']@xi
        ys.append(y);priors.append(prior.copy());innov.append(xi)
        if t>=p-1:
            win_y=ys[-p:];win_u=us[-(p-1):] if p>1 else []
            est=literal_window(A,B,C,gains,win_y,win_u)
            z=np.concatenate(win_y+win_u)
            formula=-T@priors[-p]+sum((R@e for R,e in zip(Rs,innov[-p:])),np.zeros(n))
            err=max(err,relative(est-post,formula));linear=max(linear,relative(est,Z@z))
        # Causal feedback with a dither; same actual inputs in both filters.
        u=o['K']@post+.2*rng.normal(size=m);us.append(u)
        x=A@x+B@u+rng.multivariate_normal(np.zeros(n),W)
        prior=A@post+B@u
    return err,linear


def main():
    data=json.loads((HERE/'step6a_results.json').read_text())
    configs=[c for c in data['configs'] if c['case'] in ['c0_a0.75_v1','c1_a0.75_v1','c2_a0.9_v1','pilot_population','four_state_02','four_state_08']]
    rng=np.random.default_rng(2026101907)
    for i in range(6):
        n,m,d=[(1,1,1),(3,2,2)][i%2]
        A=rng.normal(size=(n,n));A*=.7/rho(A);B=rng.normal(size=(n,m));C=rng.normal(size=(d,n))
        configs.append(dict(case=f'validation_{i}',group='validation',A=A.tolist(),B=B.tolist(),C=C.tolist(),W=np.eye(n).tolist(),V=(.6*np.eye(d)).tolist()))
    errors={k:0. for k in ['independent_cost','augmented_rho_identity','pathwise_split','literal_window_map','covariance_split','penalty_split']}
    count=unstable=paths=0
    for c in configs:
        A,B,C,W,V=matrices(c);o=oracle(A,B,C,W,V);plan=plan_gain(A,B,C,10,o,'riccati')
        for est in ['population','steady_gain_reset']:
            for p in [1,2,4,8]:
                pop=population_predictor(A,B,C,np.eye(B.shape[1]),W,V,p,10)
                Z,gains=(pop['L'],pop['filter_gains']) if est=='population' else (steady_window(A,B,C,o['L'],p),[o['L']]*p)
                pe,le=pathwise(A,B,C,W,V,o,p,gains,Z,1000+paths);paths+=1
                errors['pathwise_split']=max(errors['pathwise_split'],pe)
                errors['literal_window_map']=max(errors['literal_window_map'],le)
                for h in [1,2,5]:
                    r=evaluate(A,B,C,W,V,plan,o,h,p,Z)
                    ref=reference_stationary(A,B,C,W,V,p,plan@Z,h)
                    assert r['stable']==ref['stable'],(c['case'],est,p,h)
                    # The tracking model appends a full KF that does not drive
                    # this controller. Its extra eigenvalues are those of F_e^h.
                    expected_rho=max(ref['rho'],o['filter_rho']**h)
                    errors['augmented_rho_identity']=max(errors['augmented_rho_identity'],abs(r['rho']-expected_rho))
                    if not r['stable']:unstable+=1;continue
                    count+=1;add_split(A,B,C,W,V,plan,o,r,h,p,gains)
                    errors['independent_cost']=max(errors['independent_cost'],relative(r['J'],ref['J']))
                    errors['covariance_split']=max(errors['covariance_split'],r['covariance_split_error'])
                    errors['penalty_split']=max(errors['penalty_split'],r['penalty_split_error'])
        for h in [1,2,5]:
            r=evaluate(A,B,C,W,V,plan,o,h);ref=reference_kf(A,B,C,W,V,plan,o['L'],h)
            assert r['stable'] and ref['stable'];count+=1
            errors['independent_cost']=max(errors['independent_cost'],relative(r['J'],ref['J']))
    assert max(errors.values())<1e-8,errors
    report=dict(systems=len(configs),stable_cost_checks=count,unstable_checks=unstable,
        pathwise_trajectories=paths,steps_per_trajectory=160,errors=errors,
        independent_cost_method='Pre-observation physical buffers and literal current-observation timing; independent Lyapunov representation.',
        numerical_not_exact_certificate=True)
    (HERE/'step6a_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
