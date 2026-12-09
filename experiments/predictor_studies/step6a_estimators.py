"""Step 6A: controlled population estimator comparison.

Depends on the unchanged Steps 4A/4B/5 modules. Results are numerical
stationary population evaluations, not finite-data learning experiments.
"""
from pathlib import Path
import sys
import json
import csv
import hashlib
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
for folder in ['mpc_step5', 'mpc_step4b', 'mpc_step4a', 'mpc_step3', 'mpc_step2']:
    if (HERE.parent / folder).exists():
        sys.path.insert(0, str(HERE.parent / folder))
from step5_mechanism import oracle, plan_gain, evaluate, public, sym, rho
from population_history import population_predictor


def relative(a, b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b))/max(1., np.linalg.norm(b)))


def steady_window(A, B, C, L, p):
    """Closed-form FIR observer with zero prior mean and constant gain L.

    Uses p observations and p-1 actual inputs, ordered as Step 4B.
    This is a diagnostic observer, not the finite-window conditional mean.
    """
    n, m, d = A.shape[0], B.shape[1], C.shape[0]
    F = (np.eye(n)-L@C)@A
    Z = np.zeros((n, p*d+(p-1)*m))
    for i in range(p):
        Z[:, i*d:(i+1)*d] = np.linalg.matrix_power(F, p-1-i)@L
    for i in range(p-1):
        Z[:, p*d+i*m:p*d+(i+1)*m] = np.linalg.matrix_power(F, p-2-i)@(np.eye(n)-L@C)@B
    return Z


def error_maps(A, C, gains, L):
    """delta_t=-T mu_s^- + sum R_i innovation_(s+i)."""
    T = np.eye(A.shape[0])-gains[0]@C
    Rs = [gains[0]-L]
    for gain in gains[1:]:
        F = (np.eye(A.shape[0])-gain@C)@A
        T = F@T
        Rs = [F@R for R in Rs]+[gain-L]
    return T, Rs


def prior_phase_covariances(A, B, W, V, plan, result, h):
    """Covariance of KF prior mean just before observation at each phase."""
    model=result['_model']; Sig=result['_Sigma']
    M0,U,T,Z=[model[k] for k in ['A','B','T','Z']]
    Xi=model['Gw']@W@model['Gw'].T+model['Gv']@V@model['Gv'].T
    M=np.eye(M0.shape[0]); Om=np.zeros_like(M); out=[None]*h
    m=B.shape[1]
    for j in range(h):
        Fj=plan[j*m:(j+1)*m]@Z
        pred=A@T@M+B@Fj
        out[(j+1)%h]=sym(pred@Sig@pred.T+A@T@Om@T.T@A.T)
        M,Om=M0@M+U@Fj,M0@Om@M0.T+Xi
    return out


def add_split(A,B,C,W,V,plan,o,result,h,p,gains):
    if not result['stable']: return result
    T,Rs=error_maps(A,C,gains,o['L'])
    phase=(-(p-1))%h
    prior=prior_phase_covariances(A,B,W,V,plan,result,h)[phase]
    Sy=C@o['Z']@C.T+V
    Mr=sym(T@prior@T.T)
    Mg=sym(sum((R@Sy@R.T for R in Rs),np.zeros_like(Mr)))
    model=result['_model']; diff=model['Z']-model['T']
    Mdirect=sym(diff@result['_Sigma']@diff.T)
    Rh=sum((np.linalg.matrix_power(A,j).T@o['K'].T@o['S']@o['K']@np.linalg.matrix_power(A,j)
            for j in range(h)),np.zeros_like(Mr))/h
    er=float(np.trace(Rh@Mr));eg=float(np.trace(Rh@Mg))
    result.update(reset_penalty=er,gain_penalty=eg,
        reset_mismatch_mse=float(np.trace(Mr)),gain_mismatch_mse=float(np.trace(Mg)),
        prior_phase=phase,prior_mean_mse=float(np.trace(prior)),
        covariance_split_error=relative(Mr+Mg,Mdirect),
        penalty_split_error=abs(er+eg-result['estimation'])/max(1.,result['J']),
        reset_covariance=Mr.tolist(),gain_covariance=Mg.tolist(),
        prior_mean_covariance=prior.tolist(),error_forgetting_map=T.tolist())
    return result


def matrices(config):
    return [np.asarray(config[k],dtype=float) for k in ['A','B','C','W','V']]


def run_config(config, ps=(1,2,4,8), hs=range(1,11), include_kf=True):
    A,B,C,W,V=matrices(config);H=10
    o=oracle(A,B,C,W,V);plan=plan_gain(A,B,C,H,o,'riccati');rows=[]
    for estimator in ['population','steady_gain_reset']:
        for p in ps:
            if estimator=='population':
                pop=population_predictor(A,B,C,np.eye(B.shape[1]),W,V,p,H)
                Z=pop['L']; gains=pop['filter_gains']
            else:
                Z=steady_window(A,B,C,o['L'],p);gains=[o['L']]*p
            for h in hs:
                r=evaluate(A,B,C,W,V,plan,o,h,p,Z)
                add_split(A,B,C,W,V,plan,o,r,h,p,gains)
                r.update(case=config['case'],group=config['group'],estimator=estimator,p=p,h=h,H=H)
                rows.append(public(r))
    if include_kf:
        for h in hs:
            r=evaluate(A,B,C,W,V,plan,o,h)
            r.update(case=config['case'],group=config['group'],estimator='recursive_kf',p=None,h=h,H=H,
                     reset_penalty=0.,gain_penalty=0.,covariance_split_error=0.,penalty_split_error=0.)
            rows.append(public(r))
    return rows


def config2(c,a,v,case=None,group='primary'):
    return dict(case=case or f'c{c:g}_a{a:g}_v{v:g}',group=group,
        coupling=float(c),persistence=float(a),measurement_variance=float(v),
        A=[[.5,float(c)],[0.,float(a)]],B=[[.25],[1.]],C=[[1.,0.]],W=np.eye(2).tolist(),V=[[float(v)]])


def summaries(rows):
    groups={}
    for r in rows: groups.setdefault((r['case'],r['estimator'],r['p']),[]).append(r)
    out=[]
    for (case,est,p),rr in groups.items():
        stable=[r for r in rr if r['stable']]
        one=next(r for r in rr if r['h']==1)
        best=min(stable,key=lambda r:r['J']) if stable else None
        tol=1e-9*max(1.,abs(one['J'] or 0.))
        two=next((r for r in rr if r['h']==2),None)
        d2=None if not one['stable'] or two is None or not two['stable'] else two['J']-one['J']
        cls=('baseline_unstable' if not one['stable'] else 'no_stable_alternative' if best is None else
             'longer_better' if best['J']<one['J']-tol else 'h1_optimal_or_tied')
        out.append(dict(case=case,group=rr[0]['group'],estimator=est,p=p,
            stable_count=len(stable),total_count=len(rr),best_h=best['h'] if best else None,
            J1=one['J'],J2=two['J'] if two else None,best_J=best['J'] if best else None,
            delta2=d2,best_improvement=None if not one['stable'] or best is None else one['J']-best['J'],
            classification=cls))
    return out


def transition_slice(protocol):
    configs=[config2(round(c,6),.75,1.,f'slice_{i:03}','transition_slice') for i,c in enumerate(np.linspace(0,1.5,61))]
    rows=[]
    for config in configs: rows+=run_config(config,ps=(1,),hs=(1,2),include_kf=False)
    sums=summaries(rows);brackets=[]
    def gap(c,est):
        rr=run_config(config2(c,.75,1.),ps=(1,),hs=(1,2),include_kf=False)
        pair=[r for r in rr if r['estimator']==est]
        if not all(r['stable'] for r in pair): return None
        return pair[1]['J']-pair[0]['J']
    for est in ['population','steady_gain_reset']:
        seq=[s for s in sums if s['estimator']==est]
        for i in range(len(seq)-1):
            dl,dr=seq[i]['delta2'],seq[i+1]['delta2']
            if dl is None or dr is None or dl*dr>=0: continue
            lo,hi=configs[i]['coupling'],configs[i+1]['coupling']
            original=[lo,hi]
            while hi-lo>1e-7:
                mid=(lo+hi)/2;dm=gap(mid,est)
                if dm is None: raise RuntimeError('Unstable transition interval')
                if dl*dm<=0:hi=mid;dr=dm
                else:lo=mid;dl=dm
            brackets.append(dict(estimator=est,initial_interval=original,low=lo,high=hi,
                                 delta_low=dl,delta_high=dr,numerical_not_interval_certified=True))
    return configs,rows,brackets


def main():
    protocol_path=HERE/'protocol_step6a.json';proto=json.loads(protocol_path.read_text())
    fam=proto['primary_family'];configs=[]
    for c in fam['coupling']:
        for a in fam['persistence']:
            for v in fam['measurement_variance']:configs.append(config2(c,a,v))
    pilot=dict(case='pilot_population',group='pilot',A=[[.75,1.],[0.,.75]],B=[[0.],[1.]],C=[[1.,0.]],W=np.eye(2).tolist(),V=[[1.]])
    configs.append(pilot)
    rng=np.random.default_rng(proto['four_state_check']['seed'])
    for i in range(12):
        A=rng.normal(size=(4,4));A*=([.4,.7,.9][i%3])/rho(A)
        B=rng.normal(size=(4,1));v=[.1,1.,10.][(i//3)%3]
        configs.append(dict(case=f'four_state_{i:02}',group='four_state',A=A.tolist(),B=B.tolist(),
            C=[[1.,0.,0.,0.]],W=np.eye(4).tolist(),V=[[v]]))
    # Persist all configurations before evaluating any of them.
    (HERE/'step6a_configs.json').write_text(json.dumps(configs,indent=2))
    rows=[]
    for i,config in enumerate(configs):
        rows+=run_config(config)
        if (i+1)%12==0:print(f'Evaluated {i+1}/{len(configs)} systems',flush=True)
    sc,sr,brackets=transition_slice(proto)
    allrows=rows+sr;stable=[r for r in allrows if r['stable']]
    errors={k:max(r.get(k,0.)/max(1.,r['J']) for r in stable) for k in ['decomposition_error','performance_identity_error']}
    errors.update({k:max(r.get(k,0.) for r in stable) for k in ['covariance_split_error','penalty_split_error','lyapunov_relative_residual','kf_error_relative_residual']})
    assert max(errors.values())<1e-8,errors
    sums=summaries(rows)
    counts={}
    for group in ['primary','pilot','four_state']:
        for est in ['population','steady_gain_reset','recursive_kf']:
            for p in ([None] if est=='recursive_kf' else [1,2,4,8]):
                ss=[s for s in sums if s['group']==group and s['estimator']==est and s['p']==p]
                counts[f'{group}/{est}/p{p}']=dict(Counter(s['classification'] for s in ss))
    report=dict(protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        scope=proto['scope'],configs=configs,rows=rows,summary=sums,
        transition_configs=sc,transition_rows=sr,transition_brackets=brackets,
        counts=counts,validation=dict(grid_systems=72,four_state_systems=12,pilot_systems=1,
            main_controller_evaluations=len(rows),slice_controller_evaluations=len(sr),
            stable=len(stable),unstable=len(allrows)-len(stable),max_errors=errors,
            exact_arithmetic_certificate=False))
    (HERE/'step6a_results.json').write_text(json.dumps(report,indent=2))
    fields=['case','group','estimator','p','h','stable','rho','J','Jstar','estimation','missed',
            'reset_penalty','gain_penalty','deployed_estimation_mse','estimator_mismatch_mse',
            'reset_mismatch_mse','gain_mismatch_mse','prior_phase','prior_mean_mse']
    with (HERE/'step6a_results.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');wr.writeheader();wr.writerows(allrows)
    print(json.dumps(dict(counts=counts,transition_brackets=brackets,validation=report['validation']),indent=2))


if __name__=='__main__':main()
