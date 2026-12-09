"""Validate frozen Step 11 outputs independently of its evaluator.

Imports only the local independent_cost module, never step11_core. Paths to
saved primary arrays are inputs. Run with BLAS thread counts set to one.
"""
from pathlib import Path
import json,time,hashlib
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from independent_cost import cost,high_precision_cost,direct_penalty,simulate_stationary

HERE=Path(__file__).resolve().parent
PRIMARY=HERE.parent/'experiment'

def args(config):return tuple(np.asarray(config[k],float) for k in ('A','B','C','W','V'))

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def independent_population_predictor(config,p,H=10):
    A,B,C,W,V=args(config);P=solve_discrete_lyapunov(A,W+B@B.T)
    features=[('y',j) for j in range(1-p,1)]+[('u',j) for j in range(1-p,0)]+[('u',j) for j in range(H)]
    target=[('y',j) for j in range(1,H+1)]
    def cov(a,b):
        kind,i=a;kind2,j=b
        if kind=='u' and kind2=='u':return float(i==j)
        if kind=='y' and kind2=='y':
            return float((C@np.linalg.matrix_power(A,abs(i-j))@P@C.T).item())+(float(V.item()) if i==j else 0.)
        if kind=='u':return cov(b,a)
        return float((C@np.linalg.matrix_power(A,i-j-1)@B).item()) if i>j else 0.
    gram=np.array([[cov(a,b) for b in features] for a in features])
    cross=np.array([[cov(a,b) for b in features] for a in target])
    G=np.linalg.solve(gram,cross.T).T;q=2*p-1;Gu=G[:,q:]
    F=-np.linalg.solve(np.eye(H)+Gu.T@Gu,Gu.T@G[:,:q])
    return G,F

def independent_scatter(config,ci,rep,Ns,master):
    A,B,C,W,V=args(config);Nmax=max(Ns);T=Nmax+13
    rng=np.random.default_rng(np.random.SeedSequence([master,ci,rep]))
    P=solve_discrete_lyapunov(A,W+B@B.T)
    x=np.linalg.cholesky(P)@rng.standard_normal(len(A))
    u=rng.standard_normal(T);w=rng.standard_normal((T,len(A)))@np.linalg.cholesky(W).T
    v=np.sqrt(V.item())*rng.standard_normal(T);y=np.empty(T)
    for t in range(T):
        y[t]=float((C@x).item())+v[t];x=A@x+B[:,0]*u[t]+w[t]
    rows=np.array([list(y[t-3:t+1])+list(u[t-3:t])+list(u[t:t+10])+list(y[t+1:t+11]) for t in range(3,Nmax+3)])
    return {N:rows[:N].T@rows[:N] for N in Ns}

def main():
    begin=time.time();protocol=json.loads((PRIMARY/'protocol_step11.json').read_text())
    configs=protocol['configs'];pop=json.loads((PRIMARY/'step11_population.json').read_text())
    records=[json.loads(l) for l in (PRIMARY/'step11_raw.jsonl').read_text().splitlines()]
    with np.load(PRIMARY/'step11_fits_statistics.npz') as archive:
        saved={key:archive[key] for key in archive.files}
    result=dict(protocol_sha256=sha(HERE/'validation_protocol.json'),primary_protocol_sha256=sha(PRIMARY/'protocol_step11.json'),
                input_sha256={n:sha(PRIMARY/n) for n in ['step11_core.py','step11_population.json','step11_raw.jsonl','step11_fits_statistics.npz']},
                population={},fit_reconstruction={},independent_cost={},high_precision=[],monte_carlo=[],failures=[])
    Perrors=[];Pcost=[];Pdecision=[];Pidentity=[];highprecision_tasks={}
    for ci,(cfg,prow) in enumerate(zip(configs,pop)):
        for name,p in [('short',1),('repair',4)]:
            G,F=independent_population_predictor(cfg,p)
            Perrors.append(float(np.max(abs(G-np.asarray(prow['methods'][name]['G'])))))
            for plan in ['standard','corrected']:
                F=np.asarray(prow['methods'][name]['F' if plan=='standard' else 'Fcorrected'])
                for h in [1,2]:
                    truth=prow['methods'][name][plan][f'h{h}'];val=cost(*args(cfg),F,p,h)
                    if truth['stable']!=val['stable']:result['failures'].append(['population_stability',ci,p,h,plan])
                    if val['stable']:
                        Pcost.append(abs(val['cost']-truth['J']))
                        pen=direct_penalty(*args(cfg),F,p,h)
                        Pdecision.append(abs(pen['D']-truth['D']))
                        Pidentity.append(abs(pen['J_identity']-val['cost']))
                        Pidentity.append(abs(pen['total_penalty']-pen['D']-pen['B']))
                    if plan=='standard' and ((p==1 and h==2) or (p==4 and h==1)) and val['stable']:
                        highprecision_tasks[('population',ci,p,h)]=(cfg,F,p,h,truth['J'])
    result['population']=dict(predictor_checks=len(Perrors),max_predictor_coefficient_error=max(Perrors),cost_checks=len(Pcost),
        max_cost_absolute_error=max(Pcost),max_decision_penalty_absolute_error=max(Pdecision),max_identity_absolute_error=max(Pidentity))
    print('Population independently checked.',flush=True)
    coefferr=0.;planerr=0.;scattererr=0.;indexfail=0;count=0;costcount=0;relerr=0.;abserr=0.;maxres=0.;stability_mismatches=[]
    nearzero=[];subset_decision=[]
    for row in records:
        i=row['index'];ci=row['case_index'];cfg=configs[ci]
        if (saved['case_index'][i],saved['rep'][i],saved['N'][i]) != (ci,row['rep'],row['N']):indexfail+=1
        S=saved['scatter'][i]
        for name,p in [('short',1),('repair',4)]:
            features=([3] if p==1 else list(range(7)))+list(range(7,17))
            gram=S[np.ix_(features,features)];target=S[np.ix_(range(17,27),features)]
            G=np.linalg.solve(gram,target.T).T;G0=saved['G_'+name][i]
            U=G[:,2*p-1:];F=-np.linalg.solve(np.eye(10)+U.T@U,U.T@G[:,:2*p-1]);F0=saved['F_'+name][i]
            coefferr=max(coefferr,float(np.max(abs(G-G0))));planerr=max(planerr,float(np.max(abs(F-F0))));count+=1
            for h in [1,2]:
                truth=row['controllers'][name][f'h{h}'];val=cost(*args(cfg),F0,p,h)
                if truth['stable']!=val['stable']:stability_mismatches.append([i,name,h])
                if val['stable']:
                    err=abs(val['cost']-truth['J']);abserr=max(abserr,err);relerr=max(relerr,err/max(1.,abs(val['cost'])));costcount+=1
                    maxres=max(maxres,val['residual'])
                if row['rep']==0 and row['N']==8192 and ((p==1 and h==2) or (p==4 and h==1)) and val['stable']:
                    highprecision_tasks[('learned',i,p,h)]=(cfg,F0,p,h,truth['J'])
                    pen=direct_penalty(*args(cfg),F0,p,h)
                    subset_decision.append([abs(pen['D']-truth['D']),abs(pen['J_identity']-truth['J'])])
        if row['Gamma'] is not None and abs(row['Gamma'])<1e-7:
            nearzero.append(i)
            for name,p,h in [('short',1,2),('repair',4,1)]:
                highprecision_tasks[('learned',i,p,h)]=(cfg,saved['F_'+name][i],p,h,row['controllers'][name][f'h{h}']['J'])
    print('All fitted costs and reconstructions independently checked.',flush=True)
    for ci,cfg in enumerate(configs):
        for rep in [0,199]:
            scatters=independent_scatter(cfg,ci,rep,protocol['training_windows'],protocol['master_seed'])
            for N,Sc in scatters.items():
                ix=np.where((saved['case_index']==ci)&(saved['rep']==rep)&(saved['N']==N))[0]
                if len(ix)!=1:raise RuntimeError('invalid saved fit indexing')
                scattererr=max(scattererr,float(np.max(abs(Sc-saved['scatter'][ix[0]]))))
    result['fit_reconstruction']=dict(fits=count,max_G_absolute_error=coefferr,max_F_absolute_error=planerr,
        index_mismatches=indexfail,regenerated_trajectories=24,regenerated_scatter_checks=96,max_regenerated_scatter_error=scattererr)
    result['independent_cost']=dict(stable_cost_checks=costcount,total_controllers=len(records)*4,
        max_absolute_error=abserr,max_relative_error=relerr,max_lyapunov_relative_residual=maxres,
        stability_mismatches=stability_mismatches,near_zero_pair_indices=nearzero,
        selected_decision_penalty_checks=len(subset_decision),
        max_selected_decision_penalty_error=max(x[0] for x in subset_decision),
        max_selected_identity_error=max(x[1] for x in subset_decision))
    for key,(cfg,F,p,h,expected) in highprecision_tasks.items():
        t=time.time();value,digits=high_precision_cost(*args(cfg),F,p,h,digits=80)
        result['high_precision'].append(dict(key=list(key),value_60digits=digits,value=value,expected=expected,
                      absolute_error=abs(value-expected),relative_error=abs(value-expected)/max(1.,abs(value)),seconds=time.time()-t))
    print('High precision checks complete.',flush=True)
    for ci,(cfg,prow) in enumerate(zip(configs,pop)):
        name,p,h=('short',1,2) if ci%2==0 else ('repair',4,1)
        F=np.asarray(prow['methods'][name]['F'])
        mc=simulate_stationary(*args(cfg),F,p,h,seed=110026501+ci,replicates=64,steps=4096)
        mc.update(case=cfg['name'],p=p,h=h);result['monte_carlo'].append(mc)
    # These cutoffs detect implementation disagreements, not statistical theorems.
    if max(Perrors)>1e-9:result['failures'].append('population prediction mismatch')
    if relerr>1e-9:result['failures'].append('independent double precision cost disagreement')
    if coefferr>1e-10 or planerr>1e-10:result['failures'].append('fitted controller reconstruction discrepancy')
    if scattererr>1e-7:result['failures'].append('shared trajectory/scatter mismatch')
    if stability_mismatches or indexfail:result['failures'].append('stability or index mismatch')
    if max(r['relative_error'] for r in result['high_precision'])>1e-10:result['failures'].append('high precision cost mismatch')
    if max(abs(r['z_score']) for r in result['monte_carlo'] if r['stable'])>6:result['failures'].append('Monte Carlo discrepancy above six standard errors')
    result['max_high_precision_relative_error']=max(r['relative_error'] for r in result['high_precision'])
    result['wall_seconds']=time.time()-begin
    result['validation_source_sha256']={n:sha(HERE/n) for n in ['independent_cost.py','validate_step11.py']}
    (HERE/'independent_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['high_precision','monte_carlo']},indent=2),flush=True)
    if result['failures']:raise SystemExit(1)

if __name__=='__main__':main()
