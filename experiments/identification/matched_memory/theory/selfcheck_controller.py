import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parents[3] / 'predictor_studies' / 'mpc_step11' / 'experiment'
sys.path.insert(0,str(BASE))
sys.path.insert(0,str(Path(__file__).parent))
import step11_core as old
from controller import evaluate,oracle_model,planner,simulate

def main():
    rows=[]; terminal_err=0.; simrows=[]; sim_relmax=0.; similarity_err=0.; reset_analytic=0.
    for idx,p in enumerate(old.plants()):
        model=oracle_model(p)
        o=old.oracle(p)
        for h in (1,2,3,10):
            ev=evaluate(p,model,'carry',h,terminal=model['terminal'])
            target=o['Jstar']+old.missed_feedback(p,h,o)
            terminal_err=max(terminal_err,abs(ev['J']-target))
            rows.append(dict(plant=p['name'],h=h,J=ev['J'],Jstar_plus_B=target,error=ev['J']-target))
        A,B,C,W,V=old.matrices(p)
        F=planner(model['A'],model['B'],model['C'])
        g=float((F[:1]@model['K']).item())
        Af=A+B*g@C
        Q=W+B*g*g*float(V.item())@B.T
        from scipy.linalg import solve_discrete_lyapunov
        X=solve_discrete_lyapunov(Af,Q)
        expected=float((1+g*g)*(C@X@C.T+V).item())
        ev=evaluate(p,model,'reset',1)
        reset_analytic=max(reset_analytic,abs(ev['J']-expected))
        T=np.array([[1.2,.3],[-.2,.8]]); Ti=np.linalg.inv(T)
        transformed=dict(A=T@model['A']@Ti,B=T@model['B'],C=model['C']@Ti,K=T@model['K'])
        for mem in ('reset','carry'):
            for h in (1,2):
                a=evaluate(p,model,mem,h)
                b=evaluate(p,transformed,mem,h)
                similarity_err=max(similarity_err,abs(a['J']-b['J']))
        if idx in (0,5,11):
            for mem in ('reset','carry'):
                for h in (1,2):
                    ex=evaluate(p,model,mem,h)
                    sm=simulate(p,model,mem,h,T=300000,burn=10000,seed=20261029+idx*10+h)
                    rel=abs(ex['J']-sm['J'])/ex['J']
                    sim_relmax=max(sim_relmax,rel)
                    simrows.append(dict(plant=p['name'],memory=mem,h=h,exact=ex['J'],simulation=sm['J'],relative_error=rel))
    out=dict(terminal_identity_max_absolute_error=terminal_err,similarity_max_absolute_error=similarity_err,
             reset_h1_analytic_max_absolute_error=reset_analytic,simulation_max_relative_error=sim_relmax,
             terminal_cases=rows,simulation_cases=simrows)
    out['passed']=bool(terminal_err<1e-9 and similarity_err<1e-9 and reset_analytic<1e-9 and sim_relmax<.035)
    Path(__file__).with_name('selfcheck_results.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if not isinstance(v,list)},indent=2))
    assert out['passed']
if __name__=='__main__': main()
