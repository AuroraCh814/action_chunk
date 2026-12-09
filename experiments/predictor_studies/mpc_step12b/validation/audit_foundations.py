"""Independent planner and dependent-Gaussian checks for Step12B."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,json,numpy as np
from scipy.linalg import solve_discrete_lyapunov

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=next(p for p in [ROOT.parent/'research_step12a/baseline/mpc_step11',ROOT.parent/'mpc_step11'] if p.exists())
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
core=module('foundation_core',BASE/'experiment/step11_core.py')
pb=module('foundation_planner',ROOT/'planner/planner_bounds.py')
sg=module('foundation_statistics',ROOT/'statistics/dependent_gaussian.py')

def independent_planner(G,q):
    Z,U=G[:,:q],G[:,q:];H=U.shape[1]
    return np.linalg.lstsq(np.vstack([U,np.eye(H)]),np.vstack([-Z,np.zeros((H,q))]),rcond=None)[0]

def history_cov(config,p):
    A,B,C,W,V=core.matrices(config)
    P=solve_discrete_lyapunov(A,W+B@B.T)
    times=list(range(1-p,1));q=2*p-1;out=np.zeros((q,q))
    for i,t in enumerate(times):
        for j,s in enumerate(times):out[i,j]=(C@np.linalg.matrix_power(A,abs(t-s))@P@C.T).item()+(V.item() if t==s else 0)
        for j,s in enumerate(times[:-1]):
            out[i,p+j]=(C@np.linalg.matrix_power(A,t-s-1)@B).item() if t>s else 0
            out[p+j,i]=out[i,p+j]
    out[p:,p:]=np.eye(p-1)
    return out

def run():
    rng=np.random.default_rng(2026102712);cases=[];failures=[]
    configs=[(c,4) for c in core.plants()]+[(c,5) for c in core.plants() if c['name']=='coupled_a0.85_v10']
    for config,p in configs:
        q=2*p-1;G=core.population(config,p)['G'];W=history_cov(config,p);c=pb.constants(G,q,W)
        W2=c['W2'];Wi2=np.linalg.inv(W2)
        F=independent_planner(G,q)
        record=dict(plant=config['name'],p=p,planner_base_error=float(np.max(abs(F-c['F']))),
            max_jacobian_error=0.,max_normal_identity_error=0.,max_remainder_identity_error=0.,
            min_global_slack=1e100,min_local_slack=1e100,min_realized_slack=1e100,perturbations=0)
        # Complex-step differentiates the real algebraic planner, rather than its
        # SVD implementation, and checks every full-predictor coordinate.
        for k in range(G.size):
            e=np.zeros_like(G);e.flat[k]=1
            raw=e.copy();raw[:,:q]=e[:,:q]@Wi2
            Z=(G+1j*1e-24*raw)[:,:q];U=(G+1j*1e-24*raw)[:,q:]
            fc=-np.linalg.solve(np.eye(10)+U.T@U,U.T@Z)
            derivative=(fc[0].imag/1e-24)@W2
            record['max_jacobian_error']=max(record['max_jacobian_error'],float(max(abs(derivative-c['jacobian'][:,k]))))
        directions=[]
        for radius in [1e-7,1e-4,.001,.01,.05,.2,1.]:
            for _ in range(10):
                e=rng.standard_normal(G.shape);e*=radius/np.linalg.norm(e,'fro');directions.append(e)
        for k in range(G.size):
            e=np.zeros_like(G);e.flat[k]=.01;directions.append(e)
        for e in directions:
            raw=e.copy();raw[:,:q]=e[:,:q]@Wi2
            Gh=G+raw;Fh=independent_planner(Gh,q)
            actual=float(np.linalg.norm((Fh[0]-F[0])@W2))
            b=pb.realized_bounds(Gh,G,q,W,c)
            record['max_normal_identity_error']=max(record['max_normal_identity_error'],b['normal_identity_residual'])
            record['max_remainder_identity_error']=max(record['max_remainder_identity_error'],b['remainder_identity_residual'])
            record['min_global_slack']=min(record['min_global_slack'],b['global_spectral_bound']-actual)
            record['min_local_slack']=min(record['min_local_slack'],b['uniform_fro']['bound']-actual)
            record['min_realized_slack']=min(record['min_realized_slack'],min(b['direction_bound'],b['directional_linear_bound'])-actual)
            if min(b['global_spectral_bound'],b['uniform_fro']['bound'],b['direction_bound'],b['directional_linear_bound'])+1e-11<actual:
                failures.append(dict(plant=config['name'],p=p,error_norm=float(np.linalg.norm(e)),actual=actual,bounds=b))
            record['perturbations']+=1
        # Direct raw Gaussian lag calculations exercise the resolvent tail,
        # rather than repeating only N shorter than the window overlap.
        model=sg.build(config,p);dim=model['d']+model['m'];T=model['transform'];base=model['base']
        ids=[0,len(model['selectors'])//3,len(model['selectors'])//2,len(model['selectors'])-1]
        ids+=rng.choice(len(model['selectors']),size=12,replace=False).tolist()
        errors=[]
        for N in [3,base+1,base+8,64]:
            gam=[T@sg.raw_cov(config,model['items'],k)@T.T for k in range(N)]
            for idx in ids:
                M=model['selectors'][idx][3]
                direct=2*sum((N if k==0 else 2*(N-k))*np.trace(M@g@M@g.T) for k,g in enumerate(gam))/(N*N)
                fast=sg.variance_from_parts(model,model['selector_stats'][idx],N)
                errors.append(abs(direct-fast))
        record['direct_lag_variance_checks']=len(errors)
        record['maximum_direct_lag_variance_error']=float(max(errors))
        record['training_history_covariance_error']=float(np.max(abs(W-model['Sigma'][:q,:q])))
        cases.append(record)
        print(config['name'],p,record['perturbations'],record['maximum_direct_lag_variance_error'],flush=True)
    out=dict(cases=cases,planner_perturbations=sum(x['perturbations'] for x in cases),
             gaussian_variance_checks=sum(x['direct_lag_variance_checks'] for x in cases),failures=failures,
             max_jacobian_error=max(x['max_jacobian_error'] for x in cases),
             max_direct_lag_variance_error=max(x['maximum_direct_lag_variance_error'] for x in cases))
    (HERE/'foundation_checks.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))

if __name__=='__main__':run()
