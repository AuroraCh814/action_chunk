"""Step12I held-out-budget matched full-predictor learning experiment.

Population predictions must be frozen before any held-out training starts.
The separate preflight draws only a tiny implementation-check trajectory.
Known-plant stationary evaluation is an auditor, not a learner input.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys, json, time, hashlib, argparse, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.signal import lfilter
from scipy.linalg import solve_discrete_lyapunov

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = next(p for p in (ROOT/'baseline/mpc_step11/experiment',
                       ROOT.parent/'mpc_step11/experiment') if p.exists())
sys.path.insert(0, str(BASE))
import step11_core as core

H = 10
BUDGETS = (4096, 16384, 32768, 65536, 131072)
PS = (1, 6, 8)
REPS = 200
MASTER_SEED = 20261029012
NAMES = ('coupled_a0.85_v1', 'coupled_a0.85_v10')
CONFIGS = [next(c for c in core.plants() if c['name'] == name) for name in NAMES]
ITEMS = [('y',j) for j in range(-7,1)] + [('u',j) for j in range(-7,0)] + [('u',j) for j in range(10)] + [('y',j) for j in range(1,11)]
SHA = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def serial(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,(np.integer,np.floating,np.bool_)): return x.item()
    if isinstance(x,dict): return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [serial(v) for v in x]
    return x


def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(serial(obj),separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(path)


def resolve_prediction_path(recorded):
    pred=Path(recorded)
    if not pred.is_absolute(): return ROOT/pred
    if not pred.exists(): return ROOT/'statistics/population_pair_predictions.json'
    return pred


def load_release(path):
    """Verify an explicit local freeze record before generating held-out data."""
    path=Path(path).resolve()
    data=json.loads(path.read_text())
    pred=resolve_prediction_path(data['population_prediction_file'])
    if SHA(pred) != data['population_prediction_sha256']:
        raise RuntimeError('Population prediction changed after freeze.')
    if SHA(ROOT/'protocol.json') != data['protocol_sha256']:
        raise RuntimeError('Protocol changed after release.')
    return dict(release_sha256=SHA(path),protocol_sha256=data['protocol_sha256'],
                population_prediction_sha256=data['population_prediction_sha256'],
                population_prediction_file=str(pred),release_file=str(path))


def trajectory(config,ci,rep,Bmax=BUDGETS[-1],master_seed=MASTER_SEED):
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([master_seed,ci,rep])))
    A,B,C,W,V=core.matrices(config); T=Bmax+H+3
    Ptr=solve_discrete_lyapunov(A,W+B@B.T)
    x0=np.linalg.cholesky(Ptr)@rng.standard_normal(len(A))
    u=rng.standard_normal(T)
    process=rng.standard_normal((T,len(A)))@np.linalg.cholesky(W).T
    measurement=np.sqrt(V.item())*rng.standard_normal(T)
    vals,Q=np.linalg.eig(A)
    if np.max(abs(vals.imag))>1e-12 or np.max(abs(Q.imag))>1e-12:
        raise ValueError('Fast recurrence requires the real eigensystem of the fixed plants.')
    vals,Q=vals.real,Q.real
    drive=(process+u[:,None]*B[:,0])@np.linalg.inv(Q).T
    z0=np.linalg.solve(Q,x0)
    states=np.column_stack([lfilter([0.,1.],[1.,-v],drive[:,j],zi=[z0[j]])[0]
                            for j,v in enumerate(vals)])@Q.T
    y=states@C.ravel()+measurement
    x=x0.copy();err=0.
    for t in range(min(256,T)):
        err=max(err,float(np.max(abs(x-states[t]))))
        x=A@x+B[:,0]*u[t]+process[t]
    return y,u,dict(seed_entropy=[master_seed,ci,rep],raw_length=T,
        initial_state=x0,first_process=process[:256],first_measurement=measurement[:256],
        generation_recurrence_max_error=err,
        output_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
        input_sha256=hashlib.sha256(u.tobytes()).hexdigest())


def master_scatters(y,u,budgets=BUDGETS):
    """Exact finite scatters via lag products and all short boundary corrections."""
    groups={}
    for i,(vi,oi) in enumerate(ITEMS):
        for j in range(i,len(ITEMS)):
            vj,oj=ITEMS[j]
            if vi==vj: a,b=sorted((oi,oj));v,w=vi,vj
            elif vi=='y': a,b,v,w=oi,oj,vi,vj
            else: a,b,v,w=oj,oi,vj,vi
            groups.setdefault((v,w,b-a),[]).append((i,j,a))
    data={'y':y,'u':u}; result={B:np.zeros((35,35)) for B in budgets}
    for (v,w,lag),entries in groups.items():
        a0=min(e[2] for e in entries);start=7+a0
        x,z=data[v],data[w]
        for B in budgets:
            stop=B+3+a0
            base=float(np.dot(x[start:stop],z[start+lag:stop+lag]))
            for i,j,a in entries:
                shift=a-a0
                correction=float(np.dot(x[stop:stop+shift],z[stop+lag:stop+lag+shift])-
                                 np.dot(x[start:start+shift],z[start+lag:start+lag+shift])) if shift else 0.
                result[B][i,j]=result[B][j,i]=base+correction
    return result


def p_indices(p):
    return list(range(8-p,8))+list(range(15-(p-1),15))+list(range(15,35))


def first_rows(y,u,p):
    t=np.arange(p-1,7)
    return np.column_stack([y[t+j] for j in range(-p+1,1)]+
        [u[t+j] for j in range(-p+1,0)]+[u[t+j] for j in range(10)]+
        [y[t+j] for j in range(1,11)])


def scatter_for_p(master,y,u,p):
    idx=p_indices(p);extra=first_rows(y,u,p)
    return master[np.ix_(idx,idx)]+extra.T@extra


def failed_evaluation(kind,exc):
    return dict(stable=False,J=None,D=None,rho=None,status=kind,
                error_type=type(exc).__name__,error=str(exc))


def run_one(task):
    ci,rep,freeze=task;name=NAMES[ci];start=time.time()
    dest=HERE/'replicates'/f'c{ci}_r{rep:03d}'
    jpath=dest.with_suffix('.json');npath=dest.with_suffix('.npz')
    if jpath.exists() and npath.exists():
        obj=json.loads(jpath.read_text())
        if obj['metadata']['release_sha256']!=freeze['release_sha256']:
            raise RuntimeError('Cannot reuse replicate under a different frozen release.')
        return dict(case_index=ci,rep=rep,cached=True)
    y,u,meta=trajectory(CONFIGS[ci],ci,rep)
    scatters=master_scatters(y,u)
    arrays={'prefix_outputs':y[:256],'prefix_inputs':u[:256],
        'initial_state':meta.pop('initial_state'),'first_process':meta.pop('first_process'),
        'first_measurement':meta.pop('first_measurement'),
        'master_scatter':np.array([scatters[B] for B in BUDGETS]),'budgets':np.array(BUDGETS)}
    rows=[];o=core.oracle(CONFIGS[ci]);maxnormal=0.;maxplanner=0.;fit_failures=0;eval_failures=0
    for B in BUDGETS:
        row=dict(plant=name,case_index=ci,rep=rep,B=B,raw_prefix_length=B+H+3,controllers={})
        for p in PS:
            S=scatter_for_p(scatters[B],y,u,p);d=2*p-1+H
            gram=S[:d,:d];cross=S[d:,:d];hs=(range(1,H+1) if p==1 else (1,))
            c=dict(p=p,n_windows=B+4-p,status='ok',gram_condition=float(np.linalg.cond(gram)),
                gram_min_eigenvalue=float(np.linalg.eigvalsh(gram)[0]))
            try:
                G=np.linalg.solve(gram,cross.T).T;F=core.planner(G,2*p-1)
                if not np.all(np.isfinite(G)) or not np.all(np.isfinite(F)):
                    raise FloatingPointError('Nonfinite fitted predictor or planner.')
                normal=float(np.linalg.norm(G@gram-cross)/max(1.,np.linalg.norm(cross)))
                Z,U=G[:,:2*p-1],G[:,2*p-1:]
                planner=float(np.linalg.norm((np.eye(H)+U.T@U)@F+U.T@Z)/max(1.,np.linalg.norm(U.T@Z)))
                maxnormal=max(maxnormal,normal);maxplanner=max(maxplanner,planner)
                c.update(normal_residual=normal,planner_residual=planner)
            except Exception as exc:
                fit_failures+=1;c.update(status='fit_failed',error_type=type(exc).__name__,error=str(exc))
                G=np.full((H,d),np.nan);F=np.full((H,2*p-1),np.nan)
                for h in hs:c[f'h{h}']=failed_evaluation('fit_failed',exc)
            if c['status']=='ok':
                for h in hs:
                    try:
                        ev=core.stationary(CONFIGS[ci],F,p,h,o=o)
                        if ev['stable'] and not np.isfinite(ev['J']):
                            raise FloatingPointError('Nonfinite stable stationary cost.')
                        ev['status']='stable' if ev['stable'] else 'unstable'
                        c[f'h{h}']=ev
                    except Exception as exc:
                        eval_failures+=1;c[f'h{h}']=failed_evaluation('evaluation_failed',exc)
            row['controllers'][f'p{p}']=c
            for key,value in [('scatter',S),('G',G),('F',F)]:arrays.setdefault(f'{key}_p{p}',[]).append(value)
        rows.append(row)
    meta['prefix_hashes']={str(B):dict(outputs=hashlib.sha256(y[:B+H+3].tobytes()).hexdigest(),
                                    inputs=hashlib.sha256(u[:B+H+3].tobytes()).hexdigest()) for B in BUDGETS}
    meta.update(freeze,max_normal_residual=maxnormal,max_planner_residual=maxplanner,
                fitting_failures=fit_failures,evaluation_failures=eval_failures,elapsed_seconds=time.time()-start)
    obj=dict(plant=name,case_index=ci,rep=rep,metadata=meta,rows=rows)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=npath.with_suffix('.tmp.npz');np.savez_compressed(tmp,**{k:np.asarray(v) for k,v in arrays.items()});tmp.replace(npath)
    atomic_json(jpath,obj)
    return dict(case_index=ci,rep=rep,seconds=meta['elapsed_seconds'],
                generation_error=meta['generation_recurrence_max_error'],fitting_failures=fit_failures,evaluation_failures=eval_failures)


def check_implementation():
    # Namespace/rep not in the held-out protocol; never uses actual experiment outcomes.
    y,u,meta=trajectory(CONFIGS[0],0,999,Bmax=1000,master_seed=20261029099)
    budgets=(20,200,1000);sc=master_scatters(y,u,budgets)
    failures=[];worst=0.;checks=0
    for B in budgets:
        for p in PS:
            t=np.arange(p-1,B+3)
            rows=np.column_stack([y[t+j] for j in range(-p+1,1)]+[u[t+j] for j in range(-p+1,0)]+
                                 [u[t+j] for j in range(10)]+[y[t+j] for j in range(1,11)])
            direct=rows.T@rows;calc=scatter_for_p(sc[B],y,u,p);checks+=1
            err=float(np.max(abs(direct-calc))/max(1.,np.max(abs(direct))));worst=max(worst,err)
            if err>1e-12:failures.append(dict(B=B,p=p,relative_error=err))
    if meta['generation_recurrence_max_error']>1e-11:
        failures.append(dict(generation=meta['generation_recurrence_max_error']))
    out=dict(held_out_training_run=False,implementation_seed=[20261029099,0,999],
        explicit_window_checks=checks,max_relative_scatter_error=worst,
        generation_recurrence_max_error=meta['generation_recurrence_max_error'],failures=failures)
    atomic_json(HERE/'implementation_checks.json',out)
    if failures:raise AssertionError(failures)
    return out


def combine():
    rows=[];metas=[];missing=[]
    for ci in range(2):
        for rep in range(REPS):
            path=HERE/'replicates'/f'c{ci}_r{rep:03d}.json'
            if not path.exists():missing.append([ci,rep]);continue
            obj=json.loads(path.read_text());rows.extend(obj['rows']);metas.append({k:v for k,v in obj.items() if k!='rows'})
    tmp=HERE/'learned_performance.jsonl.tmp'
    with tmp.open('w') as f:
        for row in rows:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(HERE/'learned_performance.jsonl');atomic_json(HERE/'trajectory_records.json',metas)
    evals=[v for r in rows for c in r['controllers'].values() for k,v in c.items() if k.startswith('h') and k[1:].isdigit()]
    checks=dict(completed_trajectories=len(metas),expected_trajectories=400,budget_rows=len(rows),expected_budget_rows=2000,
        predictor_fits=sum(len(r['controllers']) for r in rows),expected_predictor_fits=6000,
        controller_evaluations=len(evals),expected_controller_evaluations=24000,missing=missing,
        unstable_count=sum(v.get('status')=='unstable' for v in evals),
        fitting_failures=sum(c['status']=='fit_failed' for r in rows for c in r['controllers'].values()),
        evaluation_failures=sum(v.get('status')=='evaluation_failed' for v in evals),
        max_generation_error=max([m['metadata']['generation_recurrence_max_error'] for m in metas],default=0.),
        max_normal_residual=max([m['metadata']['max_normal_residual'] for m in metas],default=0.),
        max_planner_residual=max([m['metadata']['max_planner_residual'] for m in metas],default=0.))
    atomic_json(HERE/'run_checks.json',checks)
    return checks


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--release',default=str(ROOT/'experiment_release.json'))
    ap.add_argument('--combine',action='store_true')
    args=ap.parse_args()
    if args.preflight:print('CHECK',json.dumps(check_implementation()),flush=True);return
    if args.combine:print('FINAL',json.dumps(combine()),flush=True);return
    freeze=load_release(args.release)
    print('FROZEN_RELEASE',json.dumps(freeze),flush=True)
    print('CHECK',json.dumps(check_implementation()),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run_one,(ci,rep,freeze)) for ci in range(2) for rep in range(REPS)]
        for i,future in enumerate(as_completed(jobs),1):
            try: print('DONE',i,json.dumps(future.result()),flush=True)
            except Exception:
                (HERE/'unexpected_failure.txt').write_text(traceback.format_exc());raise
    print('FINAL',json.dumps(combine()),flush=True)

if __name__=='__main__': main()
