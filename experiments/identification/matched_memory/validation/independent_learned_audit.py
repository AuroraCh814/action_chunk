"""Independent validation of the frozen learned study.

Checks every saved matched-controller stationary cost using separate chunk
unrolling, plus six complete direct-loop trajectories and twelve explicit-window
least-squares fits. Recomputes counts from individual records.
"""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from independent_validate import independent_cost,jsonable,step11_core
ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiment'
BUDGETS=(64,256,1024,8192,65536)


def independent_trajectory(plant,ci,rep):
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261029013,ci,rep])))
    A,B,C,W,V=(np.asarray(plant[k],float) for k in ('A','B','C','W','V'))
    T=65536+13
    P=solve_discrete_lyapunov(A,W+B@B.T)
    x=np.linalg.cholesky(P)@rng.standard_normal(len(A));x0=x.copy()
    u=rng.standard_normal(T)
    w=rng.standard_normal((T,len(A)))@np.linalg.cholesky(W).T
    v=np.sqrt(V.item())*rng.standard_normal(T)
    y=np.zeros(T)
    for t in range(T):
        y[t]=(C@x).item()+v[t]
        x=A@x+B[:,0]*u[t]+w[t]
    return y,u,x0,w,v


def independent_realize(theta):
    markov=np.c_[theta[20:],theta[:20]]
    Hankel=np.vstack([markov[i:i+10].reshape(-1) for i in range(10)])
    U,s,Vh=np.linalg.svd(Hankel,full_matrices=False)
    O=U[:,:2]@np.diag(np.sqrt(s[:2]));R=np.diag(np.sqrt(s[:2]))@Vh[:2]
    Ab=np.linalg.lstsq(O[:-1],O[1:],rcond=None)[0]
    C=O[:1];B=R[:,:1];K=R[:,1:2]
    return dict(A=Ab+K@C,B=B,C=C,K=K)


def main():
    start=time.time();plants=step11_core.plants()
    paths=sorted((EXP/'replicates').glob('c*_r*.json'))
    assert len(paths)==2400,len(paths)
    release=json.loads((ROOT/'experiment_manifest.json').read_text())
    release_sha=hashlib.sha256((ROOT/'experiment_manifest.json').read_bytes()).hexdigest()
    for p,h in release['code_sha256'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    counts={k:0 for k in ('stable','unstable','fit_failed','evaluation_failed')}
    matched_counts={k:0 for k in counts}
    max_cost=0.;max_rho=0.;n_comparisons=0;fitfails=0;bridgefails=0
    cell_counts={};sample_checks=[];all_rows=[];q20rows=0
    for index,path in enumerate(paths):
        data=json.loads(path.read_text());ci=data['case_index'];rep=data['rep'];plant=plants[ci]
        assert data['metadata']['release_sha256']==release_sha
        assert data['metadata']['raw_length']==65549
        arrays=np.load(path.with_suffix('.npz'))
        assert len(data['rows'])==5
        for bi,row in enumerate(data['rows']):
            assert row['B']==BUDGETS[bi] and row['arx_rows']==BUDGETS[bi]-7
            assert row['raw_prefix_length']==BUDGETS[bi]+13
            all_rows.append(row)
            key=(ci,row['B']);cell_counts.setdefault(key,{k:0 for k in ('all4stable','reset2_beats_both','carry1_beats_reset2','execution_reversal')})
            if row['innovations_fit']['status']!='ok':fitfails+=1
            else:
                model={k:arrays['model_'+k][bi] for k in ('A','B','C','K')}
                for memory in ('reset','carry'):
                    for h in (1,2):
                        ev=row['controllers'][f'{memory}_h{h}']
                        independent=independent_cost(plant,model,memory,h)
                        assert independent['stable']==ev['stable'],(ci,rep,row['B'],memory,h)
                        max_rho=max(max_rho,abs(independent['rho']-ev['rho']))
                        if independent['stable']:
                            err=abs(independent['J']-ev['J'])/max(1.,abs(independent['J']))
                            max_cost=max(max_cost,err)
                            assert err<1e-8,(ci,rep,row['B'],memory,h,err)
                        n_comparisons+=1
            bridgefails+=sum(v['status']!='ok' for v in row['bridge_fits'].values())
            for k,ev in row['controllers'].items():
                counts[ev['status']]+=1
                if not k.startswith('bridge'):matched_counts[ev['status']]+=1
            c=row['controllers'];keys=('reset_h1','reset_h2','carry_h1','carry_h2')
            if all(c[k]['stable'] for k in keys):cell_counts[key]['all4stable']+=1
            def beats(a,b):
                if not(c[a]['stable'] and c[b]['stable']):return False
                tol=1e-9*max(1.,c[a]['J'],c[b]['J'])
                return c[a]['J']<c[b]['J']-tol
            if beats('reset_h2','reset_h1') and beats('reset_h2','carry_h1'):cell_counts[key]['reset2_beats_both']+=1
            if beats('carry_h1','reset_h2'):cell_counts[key]['carry1_beats_reset2']+=1
            if beats('reset_h2','reset_h1') and beats('carry_h1','carry_h2'):cell_counts[key]['execution_reversal']+=1
        if ci in (0,10,11) and rep in (0,199):
            y,u,x0,w,v=independent_trajectory(plant,ci,rep)
            perr=float(np.max(abs(y[:256]-arrays['prefix_outputs'])))
            assert perr<1e-10
            assert np.array_equal(u[:256],arrays['prefix_inputs'])
            assert np.array_equal(x0,arrays['initial_state'])
            assert np.array_equal(w[:256],arrays['first_process'])
            assert np.array_equal(v[:256],arrays['first_measurement'])
            assert hashlib.sha256(u.tobytes()).hexdigest()==data['metadata']['input_sha256']
            for bi in (0,4):
                budget=BUDGETS[bi];T=budget+13;t=np.arange(20,T)
                X=np.column_stack([y[t-j] for j in range(1,21)]+[u[t-j] for j in range(1,21)])
                Y=y[t];allmat=np.c_[X,Y];S=allmat.T@allmat/len(t)
                saved=arrays['arx_mean_scatter'][bi]
                scatter_err=float(np.max(abs(S-saved))/max(1.,float(np.max(abs(S)))))
                assert scatter_err<1e-11
                theta=np.linalg.lstsq(X,Y,rcond=None)[0];own=independent_realize(theta)
                savedmodel={k:arrays['model_'+k][bi] for k in ('A','B','C','K')}
                merr=0.
                for k in range(10):
                    a=own['C']@np.linalg.matrix_power(own['A'],k)@np.hstack((own['B'],own['K']))
                    b=savedmodel['C']@np.linalg.matrix_power(savedmodel['A'],k)@np.hstack((savedmodel['B'],savedmodel['K']))
                    merr=max(merr,float(np.max(abs(a-b))))
                assert merr<1e-7
                bridge_err=0.
                for p in (1,4):
                    tt=np.arange(p-1,budget+3)
                    Xb=np.column_stack([y[tt+j] for j in range(-p+1,1)]+[u[tt+j] for j in range(-p+1,0)]+[u[tt+j] for j in range(10)])
                    Yb=np.column_stack([y[tt+j] for j in range(1,11)])
                    G=np.linalg.lstsq(Xb,Yb,rcond=None)[0].T
                    berr=float(np.max(abs(G-arrays[f'bridge_G_p{p}'][bi])))
                    bridge_err=max(bridge_err,berr)
                    assert berr<1e-8
                sample_checks.append(dict(case_index=ci,rep=rep,B=budget,prefix_y_max_error=perr,arx_scatter_relative_error=scatter_err,realization_markov_max_error=merr,bridge_QR_fit_max_error=bridge_err))
        arrays.close()
    run=json.loads((EXP/'run_checks.json').read_text())
    assert counts==run['status_counts']
    assert fitfails==run['innovations_fitting_failures']
    assert bridgefails==run['bridge_fitting_failures']
    combined=[json.loads(x) for x in (EXP/'learned_performance.jsonl').read_text().splitlines()]
    assert combined==all_rows,'combined ordered rows differ'
    result=dict(status='passed',elapsed_seconds=time.time()-start,trajectories=2400,budget_rows=len(all_rows),
        all_controller_status_counts=counts,matched_controller_status_counts=matched_counts,
        all_saved_matched_costs_recomputed=n_comparisons,max_relative_cost_error=max_cost,max_rho_error=max_rho,
        innovations_fit_failures=fitfails,bridge_fit_failures=bridgefails,sample_explicit_fit_checks=sample_checks,
        cell_event_counts=[dict(case_index=k[0],plant=plants[k[0]]['name'],B=k[1],**v) for k,v in cell_counts.items()],
        combined_rows_match_individual_records=True,code_release_hashes_match=True)
    (ROOT/'validation/independent_learned_audit.json').write_text(json.dumps(jsonable(result),indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('cell_event_counts','sample_explicit_fit_checks')},indent=2))
if __name__=='__main__':main()
