"""Held-out scalar fits and arbitrary finite-history planning-gain perturbations.
Protocol fixed in protocol_step9a.json before this script's validation draws.
"""
from pathlib import Path
import sys,json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as lyap
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
for folder in ['mpc_step7','mpc_step8','mpc_step4a','mpc_step4b']:sys.path.insert(0,str(HERE.parent/folder))
from reproduce_step7 import RNG,cost,controlled_blocks
from step9_paired_gap import *
from history_cost import augment,lift,stationary_cost
from population_history import population_predictor


def heldout():
    proto=json.loads((HERE/'protocol_step9a.json').read_text());cfg=proto['held_out_training'];reps=cfg['replicates_per_case_per_mode'];ns=cfg['sample_sizes']
    old_raw=json.loads((HERE.parent/'mpc_step7/step7_controlled_rerun.json').read_text())
    old_seeds={r['seed'] for r in old_raw};oldfull=json.loads((HERE.parent/'mpc_step7/step7_full_predictor_rerun.json').read_text());old_seeds.update(r['seed'] for r in oldfull)
    del old_raw,oldfull
    allnew=[];summary=[];raw=[]
    for mi,mode in enumerate(['trajectory','independent']):
      for ci,(name,a,s) in enumerate(CASES):
        seeds=[cfg['base_seed']^(((ci+1)*0x9E3779B9)&0xffffffff)^(((rep+1)*0x85EBCA6B)&0xffffffff)^(((mi+1)*0xC2B2AE35)&0xffffffff) for rep in range(reps)]
        assert not set(seeds).intersection(old_seeds);allnew.extend(seeds)
        rng=RNG(seeds);tr=training(a,s);r=scalar_result(name,a,s);models=scalar_models(a,s);gap=r['population_gap']
        x=np.sqrt(tr['P'])*rng.normal();z=x+np.sqrt(1/s)*rng.normal();zz=np.zeros(reps);zt=np.zeros(reps)
        for N in range(1,max(ns)+1):
            if mode=='independent':x=np.sqrt(tr['P'])*rng.normal();z=x+np.sqrt(1/s)*rng.normal()
            u=rng.normal();nx=a*x+u+rng.normal();target=nx+np.sqrt(1/s)*rng.normal()
            zz+=z*z;zt+=z*target;x,z=nx,target
            if N not in ns:continue
            bfit=zt/zz;eps=eps_iid(N,a,s) if mode=='independent' else eps_trajectory(N,a,s)
            conf_new=paired_bound(models,eps) if np.isfinite(eps) else float('inf')
            conf_old=old_bound(a,s,eps)[0] if np.isfinite(eps) else float('inf')
            stat=dict(case=name,mode=mode,N=N,seeds=reps,epsilon_N=eps if np.isfinite(eps) else None,
              confidence_stability_certified=bool(np.isfinite(conf_new)),confidence_gap_bound=conf_new if np.isfinite(conf_new) else None,
              step8_confidence_gap_bound=conf_old if np.isfinite(conf_old) else None,
              confidence_ranking_certified=bool(conf_new<abs(gap)),step8_confidence_ranking_certified=bool(conf_old<abs(gap)),
              estimation_outside_radius=0,unstable_pairs=0,h2_wins=0,gap_bound_violations=0,
              gap_confidence_misses=0,oracle_within_step8_safe=0,oracle_within_step9_safe=0,oracle_certified_wrong=0)
            gaps=[];errors=[]
            for rep,b in enumerate(bfit):
                err=abs(float(b)-tr['b']);errors.append(err)
                v=[cost(*block) for block in controlled_blocks(a,s,float(b),0.)]
                stable=all(q['stable'] for q in v);delta=v[1]['J']-v[0]['J'] if stable else None
                Bd=paired_bound(models,err)
                stat['estimation_outside_radius']+=int(err>eps)
                stat['unstable_pairs']+=int(not stable)
                stat['h2_wins']+=int(stable and delta<0)
                stat['oracle_within_step8_safe']+=int(err<=r['step8_safe_radius'])
                stat['oracle_within_step9_safe']+=int(err<=r['paired_safe_radius'])
                if np.isfinite(Bd):
                    assert stable
                    violation=abs(delta-gap)>Bd+1e-9;stat['gap_bound_violations']+=int(violation);assert not violation
                if err<=r['paired_safe_radius']:
                    bad=not stable or np.sign(delta)!=np.sign(gap);stat['oracle_certified_wrong']+=int(bad);assert not bad
                if np.isfinite(conf_new):stat['gap_confidence_misses']+=int(not stable or abs(delta-gap)>conf_new+1e-9)
                if stable:gaps.append(delta)
                raw.append(dict(case=name,mode=mode,N=N,rep=rep,seed=seeds[rep],b=float(b),error=err,h1=v[0],h2=v[1],delta=delta,
                  paired_bound_at_actual_error=Bd if np.isfinite(Bd) else None))
            stat.update(mean_gap=float(np.mean(gaps)),empirical_95pct_error=float(np.quantile(errors,.95)))
            summary.append(stat)
    assert len(allnew)==len(set(allnew))
    (HERE/'step9a_heldout_raw.json').write_text(json.dumps(raw,separators=(',',':')))
    report=dict(protocol_file='protocol_step9a.json',new_independent_training_seeds=len(allnew),overlap_with_step7=0,paired_comparisons=len(raw),rows=summary)
    (HERE/'step9a_heldout_summary.json').write_text(json.dumps(report,indent=2))
    return report


def extract(model,F,h,W,V):
    L=lift(model,W,V,F,h);D=np.vstack([x for M,Om,K in L['phases'] for x in [model['O']@M,K]])/np.sqrt(h)
    k=sum(np.trace(model['O']@Om@model['O'].T) for M,Om,K in L['phases'])/h
    return L['M'],L['Omega'],D.T@D,k,D

def general_validation():
    rng=np.random.default_rng(20261024);A=np.array([[.5,1.],[0,.75]]);B=np.array([[.25],[1.]]);C=np.array([[1.,0.]]);W=np.eye(2);V=np.ones((1,1));H=5
    checks=0;maxratio=0.;identity=0.;graderr=0.;maxgradient_disagreement=0.
    for p in [1,2,4]:
        pop=population_predictor(A,B,C,np.eye(1),W,V,p,H);F=pop['F'];model=augment(A,B,C,p);models=[]
        for h in [1,2,4]:
            M,N,Q,k,D=extract(model,F,h,W,V);dMs=[];dDs=[];dQs=[]
            for ix in np.ndindex(F.shape):
                E=np.zeros_like(F);E[ix]=1
                Me,Ne,Qe,ke,De=extract(model,F+E,h,W,V)
                dMs.append(Me-M);dDs.append(De-D);dQs.append((De-D).T@D+D.T@(De-D))
            m=sensitivity(M,N,Q,k,dMs,dQs,dDs=dDs,D=D);models.append(m)
            # Independent differentiated covariance equation agrees with the cost-adjoint derivative.
            for E,Q1,g in zip(dMs,dQs,m['gradient']):
                Sd=lyap(M,E@m['Sigma']@M.T+M@m['Sigma']@E.T)
                gd=float(np.trace(Q1@m['Sigma'])+np.trace(Q@Sd))
                maxgradient_disagreement=max(maxgradient_disagreement,abs(gd-g))
        safe=min((1-m['r'])/m['L'] for m in models)
        for rep in range(25):
            E=rng.normal(size=F.shape);E/=nf(E);E*=safe*rng.uniform(.01,.4)
            vals=[]
            for h,m in zip([1,2,4],models):
                Mh,Nh,Qh,kh,Dh=extract(model,F+E,h,W,V);Sh=lyap(Mh,Nh);Jh=float(np.trace(Qh@Sh)+kh);vals.append(Jh)
                exact=float(np.trace((Qh-m['Q']+Mh.T@m['V']@Mh-m['M'].T@m['V']@m['M'])@Sh))
                identity=max(identity,abs(exact-(Jh-m['J'])))
                hfd=1e-5;unit=E/nf(E)
                plus=stationary_cost(model,W,V,F+hfd*unit,h)['J'];minus=stationary_cost(model,W,V,F-hfd*unit,h)['J']
                fd=(plus-minus)/(2*hfd);gd=float(m['gradient']@unit.reshape(-1));graderr=max(graderr,abs(fd-gd))
            for j in [1,2]:
                pair=[models[0],models[j]];nom=pair[1]['J']-pair[0]['J'];gap=vals[j]-vals[0];bd=paired_bound(pair,nf(E));err=abs(gap-nom)
                assert err<=bd+1e-9;maxratio=max(maxratio,err/bd);checks+=1
    assert maxgradient_disagreement<1e-9 and graderr<1e-6
    report=dict(history_values=[1,2,4],execution_pairs=[[1,2],[1,4]],paired_direction_checks=checks,max_gap_error_to_bound_ratio=maxratio,
        max_exact_identity_residual=identity,max_centered_difference_gradient_error=graderr,max_adjoint_vs_covariance_gradient_error=maxgradient_disagreement)
    (HERE/'step9a_general_validation.json').write_text(json.dumps(report,indent=2));return report

if __name__=='__main__':
    report=general_validation();print(json.dumps(report,indent=2),flush=True)
    h=heldout();print(json.dumps({'seeds':h['new_independent_training_seeds'],'pairs':h['paired_comparisons'],'N8192':[r for r in h['rows'] if r['N']==8192]},indent=2))
