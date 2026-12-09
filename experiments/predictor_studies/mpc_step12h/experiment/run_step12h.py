"""Prespecified Step12H paired full-predictor learning experiment.

Stationary Gaussian input/output training, raw prefixes shared across every
history/budget, full unregularized OLS. The true plant is used only to generate
training and audit deployed stationary performance. No online data selector.
"""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,time,hashlib,argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.signal import lfilter
from scipy.linalg import solve_discrete_lyapunov
HERE=Path(__file__).resolve().parent
BASE=next(p for p in (HERE.parents[1]/'research_step12g/baseline/mpc_step11/experiment', HERE.parents[1]/'mpc_step11/experiment') if p.exists())
sys.path.insert(0,str(BASE))
import step11_core as core
H=10
BUDGETS=(8192,380000,1620000)
PS=tuple(range(1,9))
REPS=200
MASTER_SEED=20261028012
NAMES=('coupled_a0.85_v1','coupled_a0.85_v10')
CONFIGS=[next(c for c in core.plants() if c['name']==name) for name in NAMES]

def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
    if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [serial(v) for v in x]
    return x

def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(serial(obj),separators=(',',':'))+'\n');tmp.replace(path)

def trajectory(config,ci,rep,Bmax=BUDGETS[-1]):
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([MASTER_SEED,ci,rep])))
    A,B,C,W,V=core.matrices(config);T=Bmax+H+3
    Ptr=solve_discrete_lyapunov(A,W+B@B.T)
    x0=np.linalg.cholesky(Ptr)@rng.standard_normal(len(A))
    u=rng.standard_normal(T)
    process=rng.standard_normal((T,len(A)))@np.linalg.cholesky(W).T
    measurement=np.sqrt(V.item())*rng.standard_normal(T)
    vals,Q=np.linalg.eig(A)
    if np.max(abs(vals.imag))>1e-12 or np.max(abs(Q.imag))>1e-12:
        raise ValueError('Protocol plants require real eigendecomposition for fast recurrence.')
    vals,Q=vals.real,Q.real
    drive=(process+u[:,None]*B[:,0])@np.linalg.inv(Q).T
    z0=np.linalg.solve(Q,x0)
    states=np.column_stack([lfilter([0.,1.],[1.,-v],drive[:,j],zi=[z0[j]])[0] for j,v in enumerate(vals)])@Q.T
    y=states@C.ravel()+measurement
    # Direct recurrence independent of lfilter verifies first 256 states.
    x=x0.copy();err=0.
    for t in range(min(256,T)):
        err=max(err,float(np.max(abs(x-states[t]))))
        x=A@x+B[:,0]*u[t]+process[t]
    return y,u,dict(seed_entropy=[MASTER_SEED,ci,rep],raw_length=T,
        initial_state=x0,first_process=process[:256],first_measurement=measurement[:256],
        generation_recurrence_max_error=err,
        output_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
        input_sha256=hashlib.sha256(u.tobytes()).hexdigest())

# Full master row: y[t-7:t+1], u[t-7:t], u[t:t+10], y[t+1:t+11].
ITEMS=[('y',j) for j in range(-7,1)]+[('u',j) for j in range(-7,0)]+[('u',j) for j in range(10)]+[('y',j) for j in range(1,11)]

def master_scatters(y,u,budgets=BUDGETS):
    """Exact finite-window scatter via lag products plus boundary corrections.

    A key shares the same two series and time lag. Each matrix entry differs
    only by the short boundary shift; there is no stationary/Toeplitz shortcut.
    """
    groups={}
    for i,(vi,oi) in enumerate(ITEMS):
        for j in range(i,len(ITEMS)):
            vj,oj=ITEMS[j]
            if vi==vj:
                a,b=sorted((oi,oj));v,w=vi,vj
            elif vi=='y':a,b,v,w=oi,oj,vi,vj
            else:a,b,v,w=oj,oi,vj,vi
            key=(v,w,b-a)
            groups.setdefault(key,[]).append((i,j,a))
    data={'y':y,'u':u};result={B:np.zeros((35,35)) for B in budgets}
    for (v,w,lag),entries in groups.items():
        a0=min(e[2] for e in entries);start=7+a0
        x,z=data[v],data[w]
        for B in budgets:
            stop=B+3+a0
            base=float(np.dot(x[start:stop],z[start+lag:stop+lag]))
            for i,j,a in entries:
                shift=a-a0
                correction=float(np.dot(x[stop:stop+shift],z[stop+lag:stop+lag+shift])-np.dot(x[start:start+shift],z[start+lag:start+lag+shift])) if shift else 0.
                result[B][i,j]=result[B][j,i]=base+correction
    return result

def p_indices(p):
    return list(range(8-p,8))+list(range(15-(p-1),15))+list(range(15,35))

def first_rows(y,u,p):
    t=np.arange(p-1,7)
    return np.column_stack([y[t+j] for j in range(-p+1,1)]+[u[t+j] for j in range(-p+1,0)]+[u[t+j] for j in range(10)]+[y[t+j] for j in range(1,11)])

def scatter_for_p(master,y,u,p):
    idx=p_indices(p);extra=first_rows(y,u,p)
    return master[np.ix_(idx,idx)]+extra.T@extra

def run_one(task):
    ci,rep=task;name=NAMES[ci];start=time.time()
    dest=HERE/'replicates'/f'c{ci}_r{rep:03d}'
    jpath=dest.with_suffix('.json');npath=dest.with_suffix('.npz')
    if jpath.exists() and npath.exists():return dict(case_index=ci,rep=rep,cached=True)
    y,u,meta=trajectory(CONFIGS[ci],ci,rep)
    scatters=master_scatters(y,u)
    arrays={'prefix_outputs':y[:256],'prefix_inputs':u[:256],'initial_state':meta.pop('initial_state'),
            'first_process':meta.pop('first_process'),'first_measurement':meta.pop('first_measurement'),
            'master_scatter':np.array([scatters[B] for B in BUDGETS]),'budgets':np.array(BUDGETS)}
    rows=[];o=core.oracle(CONFIGS[ci]);maxnormal=0.;maxplanner=0.
    for B in BUDGETS:
        row=dict(plant=name,case_index=ci,rep=rep,B=B,raw_prefix_length=B+H+3,controllers={})
        for p in PS:
            S=scatter_for_p(scatters[B],y,u,p);d=2*p-1+H
            gram=S[:d,:d];cross=S[d:,:d]
            G=np.linalg.solve(gram,cross.T).T;F=core.planner(G,2*p-1)
            normal=float(np.linalg.norm(G@gram-cross)/max(1.,np.linalg.norm(cross)))
            maxnormal=max(maxnormal,normal)
            Z,U=G[:,:2*p-1],G[:,2*p-1:]
            planner=float(np.linalg.norm((np.eye(H)+U.T@U)@F+U.T@Z)/max(1.,np.linalg.norm(U.T@Z)))
            maxplanner=max(maxplanner,planner)
            key=f'p{p}'
            row['controllers'][key]=dict(p=p,n_windows=B+4-p,gram_condition=float(np.linalg.cond(gram)),
                gram_min_eigenvalue=float(np.linalg.eigvalsh(gram)[0]),normal_residual=normal,
                planner_residual=planner,h1=core.stationary(CONFIGS[ci],F,p,1,o=o))
            if p==1:
                for h in range(2,H+1):row['controllers'][key][f'h{h}']=core.stationary(CONFIGS[ci],F,p,h,o=o)
            for key2,value in [('scatter',S),('G',G),('F',F)]:arrays.setdefault(f'{key2}_p{p}',[]).append(value)
        rows.append(row)
    # Canonical same-raw-prefix hashes make matching auditable.
    meta['prefix_hashes']={str(B):dict(outputs=hashlib.sha256(y[:B+H+3].tobytes()).hexdigest(),inputs=hashlib.sha256(u[:B+H+3].tobytes()).hexdigest()) for B in BUDGETS}
    meta.update(max_normal_residual=maxnormal,max_planner_residual=maxplanner,elapsed_seconds=time.time()-start)
    obj=dict(plant=name,case_index=ci,rep=rep,metadata=meta,rows=rows)
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp=npath.with_suffix('.tmp.npz');np.savez_compressed(tmp,**{k:np.asarray(v) for k,v in arrays.items()});tmp.replace(npath)
    atomic_json(jpath,obj)
    return dict(case_index=ci,rep=rep,seconds=meta['elapsed_seconds'],generation_error=meta['generation_recurrence_max_error'])

def check_implementation():
    y,u,meta=trajectory(CONFIGS[0],0,999,Bmax=1000)
    budgets=(20,200,1000);sc=master_scatters(y,u,budgets)
    failures=[];worst=0.
    for B in budgets:
        for p in PS:
            t=np.arange(p-1,B+3)
            rows=np.column_stack([y[t+j] for j in range(-p+1,1)]+[u[t+j] for j in range(-p+1,0)]+[u[t+j] for j in range(10)]+[y[t+j] for j in range(1,11)])
            direct=rows.T@rows;calc=scatter_for_p(sc[B],y,u,p)
            err=float(np.max(abs(direct-calc))/max(1.,np.max(abs(direct))));worst=max(worst,err)
            if err>1e-12:failures.append(dict(B=B,p=p,relative_error=err))
    if meta['generation_recurrence_max_error']>1e-11:failures.append(dict(generation=meta['generation_recurrence_max_error']))
    out=dict(max_relative_scatter_error=worst,generation_recurrence_max_error=meta['generation_recurrence_max_error'],failures=failures)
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
    with (HERE/'learned_performance.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
    atomic_json(HERE/'trajectory_records.json',metas)
    checks=dict(completed_trajectories=len(metas),expected_trajectories=400,budget_rows=len(rows),controller_evaluations=sum(len([k for k in c if k.startswith('h') and k[1:].isdigit()]) for r in rows for c in r['controllers'].values()),missing=missing,
        unstable_count=sum(not v['stable'] for r in rows for c in r['controllers'].values() for k,v in c.items() if k.startswith('h') and k[1:].isdigit()),
        max_generation_error=max([m['metadata']['generation_recurrence_max_error'] for m in metas],default=0.),
        max_normal_residual=max([m['metadata']['max_normal_residual'] for m in metas],default=0.),
        max_planner_residual=max([m['metadata']['max_planner_residual'] for m in metas],default=0.))
    atomic_json(HERE/'run_checks.json',checks);return checks

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--workers',type=int,default=4);ap.add_argument('--combine',action='store_true');args=ap.parse_args()
    if args.combine:print(json.dumps(combine()),flush=True);return
    print('CHECK',json.dumps(check_implementation()),flush=True)
    if args.pilot:print('PILOT',json.dumps(run_one((0,0))),flush=True);return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run_one,(ci,rep)) for ci in range(2) for rep in range(REPS)]
        for i,future in enumerate(as_completed(jobs),1):
            print('DONE',i,json.dumps(future.result()),flush=True)
    print('FINAL',json.dumps(combine()),flush=True)
if __name__=='__main__':main()
